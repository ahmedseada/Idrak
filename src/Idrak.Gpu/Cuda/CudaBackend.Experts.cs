// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Gpu.Cuda;

// The mixture-of-experts products over experts kept as stored (Backend.Experts.cs): the gate/up pairs with their gated
// activation, and the down products, each expert's weights read through its description in registers by the described
// lane (PtxKernels.Experts.cs), never widened. Two ways, a measured choice per shape (Tune):
// - the experts' rows product: every expert of a launch at once (the grid's z), its rows from the routing's offsets read
//   where they are, its weights from the launch's slots, PtxKernels.ExpertsPerStoredLaunch experts a launch. Nothing is read
//   back, so a decoding step through it is recorded and replayed; by the few rows' counts (a block a chunk of an expert's
//   rows: the grid's y), staged or reading the weights where they lie, by split. Each expert's rows hold the bits the rows
//   product (StoredMatMul's lane of that split) gives over just those rows.
// - apart (many rows an expert: a prompt's, never while a graph is recorded): the offsets read back once, then each expert
//   with rows by the products of stored weights as a dense product runs (StoredMatMul's lanes and the gate/up pair's pass,
//   each measured at its shape), on the expert's rows where they lie.
// A mixture whose experts are of a type the described lane does not read takes the host fallback (the default body).
internal sealed unsafe partial class CudaBackend
{
    // The experts' module's kernels of a plan for rows of one alignment, by the few rows' counts (zero where it has none):
    // the plain product staged and reading the weights where they lie, and the gate/up pair.
    internal sealed class ExpertFunctions(CudaFunction?[] rows, CudaFunction?[] rowsDirect, CudaFunction?[] gated)
    {
        public CudaFunction?[] Rows { get; } = rows;

        public CudaFunction?[] RowsDirect { get; } = rowsDirect;

        public CudaFunction?[] Gated { get; } = gated;
    }

    // A lane of the experts' rows product: its rows count's index (DescribedRowCounts), staged or direct, its split.
    private static int ExpertLane(int variant, bool direct, int split) => 8 * variant + (direct ? 4 : 0) + split;

    private static (int Variant, bool Direct, int Split) ExpertLaneOf(int lane) => (lane / 8, lane % 8 >= 4, lane % 4);

    // The way that reads the offsets back and runs each expert's products apart (a prompt's).
    private const int ExpertsApart = 1000;

    // The experts' module of a plan for rows of `align` (DescribedFunctions.Experts), loaded once; null where it does not
    // load (KernelPaths says why).
    private ExpertFunctions? ExpertsOf(DescribedPlan plan, int align, bool pairs, DescribedFunctions functions)
    {
        if (functions.ExpertsTried)
        {
            return functions.Experts;
        }

        lock (_typedLock)
        {
            if (functions.ExpertsTried)
            {
                return functions.Experts;
            }

            string name = PtxKernels.ExpertRowsModuleName(plan, align, pairs);
            ExpertFunctions? loaded = null;
            string? reason = null;
            foreach (var tried in (ReadOnlySpan<CudaFeatures>)[_limits.Features, CudaFeatures.None])
            {
                var ((kernels, _), text) = Ptx(header => PtxKernels.ExpertRowsModule(header, plan, align, pairs, _limits.SharedPerBlockOptin, tried), made => made.Source);
                if (kernels.Length == 0)
                {
                    continue;
                }

                if (BelowTarget(text.Target) is { } below)
                {
                    reason = below;
                    continue;
                }

                if (LoadModuleText(name, text, out reason) is { } module)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        int few = 0;
                        foreach (int count in PtxKernels.DescribedRowCounts)
                        {
                            few += count <= PtxKernels.TypedGemvRows[^1] ? 1 : 0;
                        }

                        var (made, direct, gated) = (new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few]);
                        int carveout = Carveout(plan);
                        foreach (var kernel in kernels)
                        {
                            var slots = kernel.Role switch
                            {
                                PtxKernels.DescribedRole.Rows => made,
                                PtxKernels.DescribedRole.RowsDirect => direct,
                                _ => gated,
                            };
                            slots[kernel.Index] = module.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
                        }

                        loaded = new ExpertFunctions(made, direct, gated);
                    }
                    catch (CudaException e)
                    {
                        reason = $"{name}: {e.Message}";
                    }
                }

                if (loaded is not null)
                {
                    if (tried != _limits.Features)
                    {
                        KeepPath($"{name}: plain, no feature (its features' text did not load: {reason})");
                    }

                    break;
                }

                if (tried == _limits.Features)
                {
                    KeepFailure($"{name}: its features' text did not load: {reason}");
                }
            }

            functions.Experts = loaded;
            functions.ExpertsTried = true;
            return loaded;
        }
    }

    [ReadsStored(nameof(offsets))]
    public override void ExpertStoredGatedPairKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Gate, Storage Up)> experts, Storage hidden,
        int rows, int most, int k, int n, int activation)
    {
        if (rows <= 0 || n <= 0)
        {
            return;
        }

        var gates = new Storage[experts.Length];
        var ups = new Storage[experts.Length];
        for (int e = 0; e < experts.Length; e++)
        {
            (gates[e], ups[e]) = experts[e];
        }

        if (experts.Length == 0 || activation is < 0 or > 3 || !ExpertsRead(gates, k) || !ExpertsRead(ups, k) || !ExpertShapesFit(x, rows, most, k, n))
        {
            base.ExpertStoredGatedPairKernel(x, offsets, experts, hidden, rows, most, k, n, activation);
            return;
        }

        if (!Equals(gates[0].Description, ups[0].Description) || activation > 2)
        {
            // A gate and an up of two types (or an activation the fused pair has not: it computes SiLU, tanh GELU and ReLU):
            // their products apart (each its own lane), then the gated activation over them.
            var gate = Allocate(checked(rows * n), false);
            try
            {
                ExpertStoredMatMulKernel(x, offsets, gates, gate, rows, most, k, n);
                ExpertStoredMatMulKernel(x, offsets, ups, hidden, rows, most, k, n);
                GatedActivationKernel(gate, hidden, hidden, rows * n, activation);
            }
            finally
            {
                gate.Release();
            }

            return;
        }

        RunExperts(x, offsets, gates, ups, hidden, rows, most, k, n, activation);
    }

    [ReadsStored(nameof(offsets))]
    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<Storage> experts, Storage y, int rows, int most, int k, int n)
    {
        if (rows <= 0 || n <= 0)
        {
            return;
        }

        var weights = experts.ToArray();
        if (weights.Length == 0 || !ExpertsRead(weights, k) || !ExpertShapesFit(x, rows, most, k, n))
        {
            base.ExpertStoredMatMulKernel(x, offsets, experts, y, rows, most, k, n);
            return;
        }

        RunExperts(x, offsets, weights, null, y, rows, most, k, n, -1);
    }

    // Whether the described lane's rows product reads every expert's weight [n, k]: one description, a plan of it here.
    private bool ExpertsRead(Storage[] weights, int k)
    {
        if (weights[0].Description is not { } description || DescribedOf(description) is not { } plan || !RowsRow(plan, description, k, out _, out _))
        {
            return false;
        }

        foreach (var w in weights)
        {
            if (!Equals(w.Description, description))
            {
                return false;
            }
        }

        return true;
    }

    // Whether the kernels' 32-bit indices hold every buffer (x's values, the outputs) and the offsets are int32 words.
    private static bool ExpertShapesFit(Storage x, int rows, int most, int k, int n) =>
        most > 0 && most <= rows && (long)rows * k <= int.MaxValue / 2 && (long)rows * n <= int.MaxValue && x.Type.Native == NativeKind.Float32;

    // The experts' products by the way measured for the shape: `ups` null for the plain products into `y` (`activation`
    // unused), else the gate/up pairs' act(gate) · up into `y`.
    private void RunExperts(Storage x, Storage offsets, Storage[] weights, Storage[]? ups, Storage y, int rows, int most, int k, int n, int activation)
    {
        if (!IndexWords(offsets))
        {
            if (ups is null)
            {
                base.ExpertStoredMatMulKernel(x, offsets, weights, y, rows, most, k, n);
            }
            else
            {
                base.ExpertStoredGatedPairKernel(x, offsets, [.. weights.Zip(ups)], y, rows, most, k, n, activation);
            }

            return;
        }

        var description = weights[0].Description!;
        var plan = DescribedOf(description)!;
        int experts = weights.Length;
        bool recording = _captureFree is not null;
        Span<int> candidates = stackalloc int[4 * 8 + 1];
        int count = ExpertCandidates(plan, description, most, k, ups is not null, candidates);
        if (!recording && most > PtxKernels.TypedGemvRows[^1])
        {
            candidates[count++] = ExpertsApart;                             // a prompt's: each expert's products apart
        }

        if (count == 0)
        {
            if (ups is null)
            {
                base.ExpertStoredMatMulKernel(x, offsets, weights, y, rows, most, k, n);
            }
            else
            {
                base.ExpertStoredGatedPairKernel(x, offsets, [.. weights.Zip(ups)], y, rows, most, k, n, activation);
            }

            return;
        }

        bool few = most <= PtxKernels.TypedGemvRows[^1];
        int lane = candidates[0];
        TuneKey? wayKey = null;
        if (count > 1)
        {
            var key = new TuneKey(TuneOp.ProductRoute, ups is null ? 8000 : 8001, few ? most : TuneSizes.Class(most), n, k, count, experts, plan.Owner!.KeyNumber);
            wayKey = key;
            if (!TryTuned(key, candidates[..count], candidates[0], out lane))
            {
                using var from = MeasuredFrom();                           // the operation's neighbour, before anything is measured
                var list = candidates[..count].ToArray();
                Storage[] all = ups is null ? weights : [.. weights, .. ups];
                var spacer = Spacer(x, rows, k);
                lane = Tune(key, list, 0, c => ExpertWay(c, plan, x, offsets, weights, ups, y, rows, most, k, n, activation), cold: true, before: spacer,
                    replay: few ? ProductReplay(all, (c, w) => ExpertWay(c, plan, x, offsets, w[..experts], ups is null ? null : w[experts..], y, rows, most, k, n, activation),
                        spacer, most) : null);
            }
        }

        if (FirstSaid(weights[0], 4 + (ups is null ? 0 : 1), most, wayKey, out int[]? open))
        {
            string name = $"{ExpertWayName(lane)}{(count > 1 ? $" (of {count} ways)" : " (the only way)")}";
            SayStored(description, most, n, k, open is null ? name : OpenSaid(name, open),
                string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{experts} experts' {(ups is null ? "products" : "gate/up pairs, act(gate) · up")}, at most {most} rows an expert"));
        }

        if (!ExpertWay(lane, plan, x, offsets, weights, ups, y, rows, most, k, n, activation))
        {
            throw new CudaException($"The experts' products by {ExpertWayName(lane)} did not run.");
        }
    }

    // The experts' rows product's lanes at the shape: each few rows' count up to the one holding `most` rows (a block a
    // chunk of an expert's rows), staged and (the plain product, rows of whole pattern blocks) reading the weights where
    // they lie, by the splits the sizes hold; the gate/up pair staged.
    private int ExpertCandidates(DescribedPlan plan, TypeDescription description, int most, int k, bool gated, Span<int> into)
    {
        if (!RowsRow(plan, description, k, out _, out int align) || Described(plan, align, k % 2 == 0) is not { } functions
            || ExpertsOf(plan, align, k % 2 == 0, functions) is not { } expertFunctions)
        {
            return 0;
        }

        var sizes = PtxKernels.RowsSizes.First(plan);
        int count = 0;
        for (int v = 0; v < expertFunctions.Rows.Length; v++)
        {
            foreach (bool direct in (ReadOnlySpan<bool>)[false, true])
            {
                var kernels = gated ? (direct ? null : expertFunctions.Gated) : direct ? expertFunctions.RowsDirect : expertFunctions.Rows;
                if (kernels is null || kernels[v] == null || direct && k % plan.PatternValues != 0)
                {
                    continue;
                }

                for (int split = 3; split >= 0; split--)
                {
                    if (sizes.Holds(split))
                    {
                        into[count++] = ExpertLane(v, direct, split);
                    }
                }
            }

            if (PtxKernels.DescribedRowCounts[v] >= most)
            {
                break;                                                     // (a block holds every row an expert may have)
            }
        }

        return count;
    }

    // One way of the experts' products (RunExperts' candidates).
    private bool ExpertWay(int lane, DescribedPlan plan, Storage x, Storage offsets, Storage[] weights, Storage[]? ups, Storage y, int rows, int most, int k, int n,
        int activation) =>
        lane == ExpertsApart ? RunExpertsApart(x, offsets, weights, ups, y, rows, k, n, activation)
        : RunExpertRows(lane, plan, x, offsets, weights, ups, y, rows, most, k, n, activation);

    // The experts' rows product by `lane` over every expert, PtxKernels.ExpertsPerStoredLaunch a launch.
    private bool RunExpertRows(int lane, DescribedPlan plan, Storage x, Storage offsets, Storage[] weights, Storage[]? ups, Storage y, int rows, int most, int k, int n,
        int activation)
    {
        var (variant, direct, split) = ExpertLaneOf(lane);
        bool gated = ups is not null;
        if (!RowsRow(plan, weights[0].Description!, k, out int rowBytes, out int align) || Described(plan, align, k % 2 == 0) is not { } functions
            || ExpertsOf(plan, align, k % 2 == 0, functions) is not { } expertFunctions)
        {
            return false;
        }

        var kernels = gated ? expertFunctions.Gated : direct ? expertFunctions.RowsDirect : expertFunctions.Rows;
        int blockRows = PtxKernels.DescribedRowCounts[variant];
        var sizes = PtxKernels.RowsSizes.First(plan);
        if (variant >= kernels.Length || kernels[variant] == null || !sizes.Holds(split) || direct && (gated || k % plan.PatternValues != 0))
        {
            return false;
        }

        if (k == 0)
        {
            Fill(y, rows * n, 0f);
            return true;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * rows * k);
            Launch(functions.Widen, (uint)((rows * k + 255) / 256), 1, 256, 1, P(x), P(input), U(rows * k));
        }

        const int Slots = PtxKernels.ExpertsPerStoredLaunch;
        int shared = PtxKernels.DescribedRowsShared(plan, align, blockRows, gated ? PtxKernels.Epilogue.Gated : PtxKernels.Epilogue.None, direct);
        int perBlock = sizes.PerBlock(split);
        uint gridX = (uint)((n + perBlock - 1) / perBlock), gridY = (uint)((most + blockRows - 1) / blockRows);
        int head = gated ? 9 : 8;
        var values = new ulong[head + (gated ? 2 : 1) * Slots];
        for (int first = 0; first < weights.Length; first += Slots)
        {
            int count = Math.Min(Slots, weights.Length - first);
            Array.Clear(values);
            (values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]) =
                (P(input), P(offsets), P(y), U(n), U(k), U(rowBytes), U(split), U(first));
            if (gated)
            {
                values[8] = U(activation);
            }

            for (int j = 0; j < count; j++)
            {
                values[head + j] = P(weights[first + j]);
                if (gated)
                {
                    values[head + Slots + j] = P(ups![first + j]);
                }
            }

            Launch(new LaunchSettings(Shared: (uint)shared), kernels[variant], gridX, gridY, (uint)count, (uint)sizes.Threads, 1, values);
        }

        return true;
    }

    // The experts apart (a prompt's): the offsets read back, then each expert with rows by the products of stored weights
    // over its rows where they lie (x's and the outputs' rows from the expert's first: views of their storages), as a dense
    // product's: the plain product by StoredMatMul's measured lane; the gate/up pair by its fused pass where measured
    // faster, else the two products and the gated activation.
    private bool RunExpertsApart(Storage x, Storage offsets, Storage[] weights, Storage[]? ups, Storage y, int rows, int k, int n, int activation)
    {
        int experts = weights.Length;
        var words = new float[experts + 1];
        DownloadRange(offsets, 0, words);
        var bounds = MemoryMarshal.Cast<float, int>(words.AsSpan());
        for (int e = 0; e < experts; e++)
        {
            int first = bounds[e], count = bounds[e + 1] - first;
            if (first < 0 || count < 0 || first + count > rows)
            {
                throw new ArgumentException($"Expert {e}'s rows {first} to {first + count} are not within the {rows} rows given (offsets as RouteTopK writes them).");
            }

            if (count == 0)
            {
                continue;
            }

            var xs = View(x, (long)first * k, count * k);
            var ys = View(y, (long)first * n, count * n);
            if (ups is null)
            {
                StoredMatMulKernel(xs, weights[e], ys, count, n, k);
                continue;
            }

            var gate = Allocate(count * n, false);
            var up = Allocate(count * n, false);
            try
            {
                if (!StoredMatMulGatedPairKernel(activation, xs, count, k, [(weights[e], gate, n), (ups[e], up, n)], ys))
                {
                    StoredMatMulKernel(xs, weights[e], gate, count, n, k);
                    StoredMatMulKernel(xs, ups[e], up, count, n, k);
                    GatedActivationKernel(gate, up, ys, count * n, activation);
                }
            }
            finally
            {
                gate.Release();
                up.Release();
            }
        }

        return true;
    }

    // Floats [offset, offset + length) of a storage of the device's floats, read and written where they are: a storage of
    // its own over them, which never gives them back (its block stays the storage's).
    private CudaStorage View(Storage storage, long offset, int length) => new(this, P(storage) + (ulong)offset * sizeof(float), length);

    private static string ExpertWayName(int lane)
    {
        if (lane == ExpertsApart)
        {
            return "the experts apart (the offsets read back, each expert's rows by the products of stored weights, measured at their shapes)";
        }

        var (variant, direct, split) = ExpertLaneOf(lane);
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, the experts' rows product (values decoded in registers from the stored bytes{(direct ? ", read where they lie" : "")}; a block {PtxKernels.DescribedRowCounts[variant]} rows of an expert; {1 << split} warps a group of 8 rows)");
    }

    /// <summary>
    /// Tests: the experts' products apart (the offsets read back, each expert's rows by the products of stored weights as a
    /// dense product runs them), not measured against the experts' rows product. <paramref name="ups"/> null: the plain
    /// products; else the gate/up pairs with <paramref name="activation"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal bool ExpertsApartWay(Storage x, Storage offsets, Storage[] weights, Storage[]? ups, Storage y, int rows, int k, int n, int activation = 0)
    {
        using var operation = EnterOperation();
        return RunExpertsApart(x, offsets, weights, ups, y, rows, k, n, activation);
    }

    /// <summary>Tests: the rows product of a stored weight at <paramref name="split"/>, staged or <paramref name="direct"/>, in the module's sizes, not measured: false where it does not run.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal bool StoredRowsLane(int split, bool direct, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        using var operation = EnterOperation();
        return weight.Description is { } description && DescribedOf(description) is { } plan && RunDescribedRows(plan, x, weight, y, m, n, k, split, direct);
    }

    /// <summary>
    /// Tests: the experts' products run directly by the experts' rows product's lane (<paramref name="variant"/> of the few
    /// rows' counts, staged or <paramref name="direct"/>, <paramref name="split"/>), not measured: false where it does not
    /// run them. <paramref name="ups"/> null: the plain products; else the gate/up pairs with <paramref name="activation"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal bool ExpertRowsLane(int variant, bool direct, int split, Storage x, Storage offsets, Storage[] weights, Storage[]? ups, Storage y, int rows, int most, int k,
        int n, int activation = 0)
    {
        using var operation = EnterOperation();
        return weights.Length > 0 && weights[0].Description is { } description && DescribedOf(description) is { } plan
            && RunExpertRows(ExpertLane(variant, direct, split), plan, x, offsets, weights, ups, y, rows, most, k, n, activation);
    }
}
