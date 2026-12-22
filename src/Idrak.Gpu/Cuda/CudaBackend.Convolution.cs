// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// Convolutions, average pooling and image resampling (PtxKernels.Convolution.cs).
//
// A convolution or one of its gradients runs one of: the composed path (patches unfolded by im2col and the measured
// products: Backend.Convolution.cs), an
// implicit product reading the operands where they lie (64 × 64 tiles with 4 × 4 outputs a thread, or 16 × 16 tiles;
// the weight gradient also at 1, 4, 16, 64, 256 or 1,024 splits of its sum over positions: ConvWeightSplits), or the
// depthwise kernels (one input channel per group). Which is fastest is measured per shape on first use
// (TuneOp.Convolution, keyed by the shape, the pass, the activation and the groups; CudaBackend.Tuning.cs)
// and kept in the tuning cache. While nothing can be measured (a graph being recorded, the profiler, IDRAK_AUTOTUNE=0)
// the formula's choice runs: the depthwise kernels where they apply, else the implicit product, on 64 × 64 tiles when
// they would be at least half full (the composed path for products of fewer rows than a quarter of a small tile), with the
// most splits of ConvWeightSplits that leave each at least 4,096 positions.
// The implicit products and the depthwise kernels keep nothing beyond their output (and the weight gradient's partial
// sums).
internal sealed unsafe partial class CudaBackend
{
    private const int ConvComposed = 0, ConvTile = 1, ConvBlocked = 2, ConvDepthwise = 3;

    // Tests and benchmarks: forces one path (ConvComposed, ConvTile, ConvBlocked or ConvDepthwise; the formula's splits)
    // where it can run.
    internal static int? ConvolutionPath { get; set; }

    // Tests: with ConvolutionPath, the weight gradient's split count where it is a candidate (else the path's first).
    internal static int? ConvolutionSplits { get; set; }

    // The split counts past ConvolutionShapes.SplitChoices tried on CUDA, for sums over many positions with few tiles.
    private static ReadOnlySpan<int> WideSplits => [256, 1024];

    [ReadsStored(nameof(weight), nameof(bias))]
    public override void ConvolutionKernel(Storage x, Storage weight, Storage? bias, Storage y, in ConvGeometry g, int filters, int groups, ConvActivation activation)
    {
        if (StoredOperands(weight) is not null || bias is not null && StoredOperands(bias) is not null)
        {
            StoredConvolution(x, weight, bias, y, in g, filters, groups, activation);
            return;
        }

        if (!ConvFits(in g, filters, groups))
        {
            base.ConvolutionKernel(x, weight, bias, y, in g, filters, groups, activation);
            return;
        }

        var geometry = g;
        int flags = (bias is null ? 0 : 1) | (int)activation << 1;
        int choice = ConvChoice(ConvolutionShapes.Forward, in g, filters, groups, activation, y.Length,
            (c, output) => RunConvolution(c, x, weight, bias, output, geometry, filters, groups, flags, activation), writesOutput: true, y);
        RunConvolution(choice, x, weight, bias, y, g, filters, groups, flags, activation);
    }

    [ReadsStored(nameof(weight))]
    public override void ConvolutionBackwardInputKernel(Storage dy, Storage weight, Storage dx, in ConvGeometry g, int filters, int groups)
    {
        if (StoredOperands(weight) is { } stored)
        {
            // Filters kept as stored (a transposed convolution's): the stored operands' kernels of their type, else the host's.
            if (!stored.Loaded || !stored.Filters || !ConvFits(in g, filters, groups))
            {
                using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.ConvolutionBackwardInput);
                Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.ConvolutionBackwardInput(h[dy], h[weight], h[dx], g, filters, groups);
                return;
            }

            var kept = g;
            int pick = ConvChoice(ConvolutionShapes.Input, in g, filters, groups, ConvActivation.None, dx.Length,
                (c, output) => RunConvolutionInput(c, dy, weight, output, kept, filters, groups, stored), writesOutput: false, dx, stored: true);
            RunConvolutionInput(pick, dy, weight, dx, g, filters, groups, stored);
            return;
        }

        if (!ConvFits(in g, filters, groups))
        {
            base.ConvolutionBackwardInputKernel(dy, weight, dx, in g, filters, groups);
            return;
        }

        var geometry = g;
        int choice = ConvChoice(ConvolutionShapes.Input, in g, filters, groups, ConvActivation.None, dx.Length,
            (c, output) => RunConvolutionInput(c, dy, weight, output, geometry, filters, groups), writesOutput: false, dx);
        RunConvolutionInput(choice, dy, weight, dx, g, filters, groups);
    }

    public override void ConvolutionBackwardWeightKernel(Storage x, Storage dy, Storage dweight, in ConvGeometry g, int filters, int groups)
    {
        if (!ConvFits(in g, filters, groups))
        {
            base.ConvolutionBackwardWeightKernel(x, dy, dweight, in g, filters, groups);
            return;
        }

        var geometry = g;
        int choice = ConvChoice(ConvolutionShapes.Weight, in g, filters, groups, ConvActivation.None, dweight.Length,
            (c, output) => RunConvolutionWeight(c, x, dy, output, geometry, filters, groups), writesOutput: false, dweight);
        RunConvolutionWeight(choice, x, dy, dweight, g, filters, groups);
    }

    // Whether the kernels index every operand within 32 bits (the storages' lengths are ints; the sums of positions too).
    private static bool ConvFits(in ConvGeometry g, int filters, int groups) =>
        groups > 0 && filters > 0 && g.C % groups == 0 && filters % groups == 0 && g.OH > 0 && g.OW > 0
        && (long)g.N * g.C * g.H * g.W <= int.MaxValue && (long)g.N * filters * g.OH * g.OW <= int.MaxValue && (long)g.N * g.OH * g.OW <= int.MaxValue / 2
        && (long)filters * (g.PatchSize / groups) * 64 <= int.MaxValue;

    // The rows, columns and batch entries of a pass's product.
    private static (int Rows, int Columns, int Batch) ConvProduct(int pass, in ConvGeometry g, int filters, int groups) => pass switch
    {
        ConvolutionShapes.Forward => (filters / groups, g.OH * g.OW, g.N * groups),
        ConvolutionShapes.Input => (g.C / groups, g.H * g.W, g.N * groups),
        _ => (filters / groups, g.PatchSize / groups, groups),
    };

    // The path of one pass for this shape: measured (the candidates write `output`, or scratch where the pass adds to its
    // output), stored, forced, or the formula's (see the file's comment). `stored`: filters kept as stored, read by the
    // implicit products and the depthwise kernels alone (the composed path's products read float32 words), measured under
    // a key of their own.
    private int ConvChoice(int pass, in ConvGeometry g, int filters, int groups, ConvActivation activation, int outputLength, Action<int, Storage> run, bool writesOutput,
        Storage output, bool stored = false)
    {
        var candidates = ConvCandidates(pass, in g, filters, groups, composed: !stored, out var at);
        int fallback = candidates.Length > 0 ? candidates[at.Formula] : ConvComposed;
        if (ConvolutionPath is not null)
        {
            int forced = at.Forced >= 0 ? at.Forced : at.ForcedKind;
            return forced >= 0 ? candidates[forced] : fallback;
        }

        if (!ConvolutionShapes.Key(in g, filters, groups, out var shape) || candidates.Length <= 1)
        {
            return fallback;
        }

        var key = new TuneKey(TuneOp.Convolution, ConvolutionShapes.Variant(pass, activation, groups) | (stored ? StoredConvolutionKey : 0), shape.A, shape.B, shape.C,
            shape.D, shape.E, shape.F);
        if (TunedKnown(key) || !CanMeasure)
        {
            return Tune(key, candidates, at.Formula, _ => { });               // the known (or stored) choice, else the formula
        }

        if (writesOutput)
        {
            return Tune(key, candidates, at.Formula, c => run(c, output));
        }

        var scratch = Allocate(outputLength, zeroed: true);
        try
        {
            return Tune(key, candidates, at.Formula, c => run(c, scratch));
        }
        finally
        {
            scratch.Release();
        }
    }

    // Positions among a pass's candidates (ConvCandidates), noted as each is placed: the formula's choice (see the file's
    // comment), and the forced path's (ConvolutionPath, at ConvolutionSplits where given; else its kind's first), −1 none.
    private readonly record struct ConvPlaces(int Formula, int Forced, int ForcedKind);

    // The candidates of a pass: the composed path where its patches fit (half the memory the device reports free; never
    // for filters kept as stored: `composed` false), the implicit product on both tiles (the weight gradient at each split
    // count whose partial sums fit), the depthwise kernels where every group reads one channel. The formula's choice: the
    // depthwise kernels where offered; the composed path for a product of fewer rows than a quarter of the small tile
    // (most of every tile's threads idle: a spectrogram's input gradient, one channel, 1,026 filters of 1,024 samples, slow
    // on the tile; the patches and the measured products fill the device where they fit); else the blocked tile where
    // rows and columns both reach half its edge, the small tile otherwise, at the formula's splits, then at one split,
    // then the small tile so, then the composed path; else the first.
    private int[] ConvCandidates(int pass, in ConvGeometry g, int filters, int groups, bool composed, out ConvPlaces at)
    {
        var candidates = new List<int>();
        int composedAt = -1, forced = -1, forcedKind = -1;
        long patches = (long)g.Positions * g.PatchSize;
        if (composed && patches <= int.MaxValue && 4 * patches <= (AvailableMemory() ?? long.MaxValue) / 2)
        {
            composedAt = Place(ConvComposed, 1);
        }

        int formulaSplits = 1;
        int[] splits = pass == ConvolutionShapes.Weight ? ConvWeightSplits(in g, filters, groups, out formulaSplits) : [1];
        var (rows, columns, _) = ConvProduct(pass, in g, filters, groups);
        int preferred = rows >= PtxKernels.ConvBlockedEdge / 2 && columns >= PtxKernels.ConvBlockedEdge / 2 ? ConvBlocked : ConvTile;
        Span<int> tileAt = [-1, -1, -1, -1];                                    // [variant at the formula's splits, at one; the small tile so]
        foreach (int variant in (ReadOnlySpan<int>)[ConvTile, ConvBlocked])
        {
            int edge = variant == ConvBlocked ? PtxKernels.ConvBlockedEdge : PtxKernels.ConvTileEdge;
            if ((rows + edge - 1) / edge > _limits.MaxGridY)
            {
                continue;
            }

            foreach (int s in splits)
            {
                int placed = Place(variant | System.Numerics.BitOperations.Log2((uint)s) << 4, s);
                int slot = variant == preferred ? 0 : variant == ConvTile ? 2 : -1;
                if (slot >= 0)
                {
                    tileAt[slot] = s == formulaSplits && tileAt[slot] < 0 ? placed : tileAt[slot];
                    tileAt[slot + 1] = s == 1 && tileAt[slot + 1] < 0 ? placed : tileAt[slot + 1];
                }
            }
        }

        int depthwiseAt = ConvolutionShapes.Depthwise(in g, groups) ? Place(ConvDepthwise, 1) : -1;
        int formula = depthwiseAt >= 0 ? depthwiseAt
            : rows * 4 < PtxKernels.ConvTileEdge && composedAt >= 0 ? composedAt
            : tileAt[0] >= 0 ? tileAt[0] : tileAt[1] >= 0 ? tileAt[1] : tileAt[2] >= 0 ? tileAt[2] : tileAt[3] >= 0 ? tileAt[3]
            : composedAt >= 0 ? composedAt : 0;
        at = new ConvPlaces(formula, forced, forcedKind);
        return [.. candidates];

        // A candidate placed, its position noted where it is the forced path's (its kind, and its splits where given).
        int Place(int candidate, int splitCount)
        {
            int position = candidates.Count;
            candidates.Add(candidate);
            if (ConvolutionPath is int kind && (candidate & 15) == kind)
            {
                forcedKind = forcedKind < 0 ? position : forcedKind;
                forced = forced < 0 && (ConvolutionSplits is not int wanted || wanted == splitCount) ? position : forced;
            }

            return position;
        }
    }

    // The weight gradient's split counts: ConvolutionShapes.SplitCounts, and WideSplits where each split keeps at least 256
    // positions and the partial sums take no more memory than the input (sizes alone decide: rules 77, 81). A sum over a
    // million positions into a few tiles (a first layer: one input channel, 32 filters) otherwise runs on 64 blocks.
    // `formula`: the splits while nothing is measured, the most of them that leave each split at least 4,096 positions
    // (ConvolutionShapes.FormulaSplits over the wider counts).
    private static int[] ConvWeightSplits(in ConvGeometry g, int filters, int groups, out int formula)
    {
        long positions = (long)g.N * g.OH * g.OW, count = (long)filters * (g.PatchSize / groups), input = (long)g.N * g.C * g.H * g.W;
        var splits = new List<int>(ConvolutionShapes.SplitCounts(positions));
        foreach (int s in WideSplits)
        {
            if (positions / s >= 256 && s * count <= input)
            {
                splits.Add(s);
            }
        }

        formula = 1;
        foreach (int s in splits)
        {
            if (s == 1 || positions / s >= 4096)
            {
                formula = Math.Max(formula, s);
            }
        }

        return [.. splits];
    }

    // The 18 geometry arguments every convolution kernel takes after its pointers.
    private static void ConvArguments(Span<ulong> args, in ConvGeometry g, int filters, int groups, int flags, int splits)
    {
        int[] values = [g.N, g.C, g.H, g.W, g.KH, g.KW, g.SH, g.SW, g.PH, g.PW, g.OH, g.OW, g.DH, g.DW, filters, groups, flags, splits];
        for (int i = 0; i < values.Length; i++)
        {
            args[i] = (uint)values[i];
        }
    }

    // Launches an implicit product: blocks of its tile along x (columns) and y (rows), the batch entries along z (the
    // kernels loop over those past the grid's z limit). `blockedKernel` and `tileKernel`: the pass's two kernels of the
    // main module, the choice's of them launched.
    // `stored`: the filters kept as stored, the stored operands' kernel of their type for the pass `pass`.
    private void LaunchConvProduct(CudaFunction blockedKernel, CudaFunction tileKernel, int choice, int rows, int columns, int batch, ReadOnlySpan<ulong> args,
        in ConvGeometry g, int filters, int groups, StoredOperandFunctions? stored = null, int pass = ConvolutionShapes.Forward)
    {
        bool blocked = (choice & 15) == ConvBlocked;
        int edge = blocked ? PtxKernels.ConvBlockedEdge : PtxKernels.ConvTileEdge;
        var function = stored is null ? blocked ? blockedKernel : tileKernel : stored.Product(pass, blocked);
        LaunchGrid(function, (uint)((columns + edge - 1) / edge), (uint)((rows + edge - 1) / edge),
            (uint)Math.Clamp(batch, 1, _limits.MaxGridZ), PtxKernels.ConvThreads, 1, 1, args);
    }

    private void RunConvolution(int choice, Storage x, Storage weight, Storage? bias, Storage y, ConvGeometry g, int filters, int groups, int flags, ConvActivation activation,
        StoredOperandFunctions? stored = null)
    {
        if ((choice & 15) == ConvComposed)
        {
            if (stored is not null)
            {
                HostConvolution(x, weight, bias, y, in g, filters, groups, activation);   // no implicit kernel for the shape
                return;
            }

            base.ConvolutionKernel(x, weight, bias, y, in g, filters, groups, activation);
            return;
        }

        // x, weight, bias (the weight when there is none), y, the geometry, and the element count of the depthwise kernel.
        Span<ulong> args = stackalloc ulong[23];
        args[0] = P(x);
        args[1] = P(weight);
        args[2] = bias is null ? P(weight) : P(bias);
        args[3] = P(y);
        ConvArguments(args[4..], g, filters, groups, flags, 1);
        if ((choice & 15) == ConvDepthwise)
        {
            int n = g.N * filters * g.OH * g.OW;
            args[22] = (uint)n;
            Launch1D(stored is null ? _k.ConvDwF32 : stored.Depthwise, n, args);
            return;
        }

        var (rows, columns, batch) = ConvProduct(ConvolutionShapes.Forward, in g, filters, groups);
        LaunchConvProduct(_k.ConvFwdF32, _k.ConvFwdTileF32, choice, rows, columns, batch, args[..22], in g, filters, groups, stored);
    }

    private void RunConvolutionInput(int choice, Storage dy, Storage weight, Storage dx, ConvGeometry g, int filters, int groups, StoredOperandFunctions? stored = null)
    {
        if ((choice & 15) == ConvComposed)
        {
            if (stored is not null)
            {
                using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.ConvolutionBackwardInput);
                Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.ConvolutionBackwardInput(h[dy], h[weight], h[dx], g, filters, groups);
                return;
            }

            base.ConvolutionBackwardInputKernel(dy, weight, dx, in g, filters, groups);
            return;
        }

        Span<ulong> args = stackalloc ulong[22];
        args[0] = P(dy);
        args[1] = P(weight);
        args[2] = P(dx);
        ConvArguments(args[3..], g, filters, groups, 0, 1);
        if ((choice & 15) == ConvDepthwise)
        {
            int n = g.N * g.C * g.H * g.W;
            args[21] = (uint)n;
            Launch1D(stored is null ? _k.ConvDwBwdInputF32 : stored.DepthwiseInput, n, args);
            return;
        }

        var (rows, columns, batch) = ConvProduct(ConvolutionShapes.Input, in g, filters, groups);
        LaunchConvProduct(_k.ConvBwdInputF32, _k.ConvBwdInputTileF32, choice, rows, columns, batch, args[..21], in g, filters, groups, stored, ConvolutionShapes.Input);
    }

    // Several splits write their partial sums to a temporary [splits, filters, patch] that conv_split_reduce_f32 adds to
    // dweight in split order.
    private void RunConvolutionWeight(int choice, Storage x, Storage dy, Storage dweight, ConvGeometry g, int filters, int groups)
    {
        int variant = choice & 15;
        if (variant == ConvComposed)
        {
            base.ConvolutionBackwardWeightKernel(x, dy, dweight, in g, filters, groups);
            return;
        }

        Span<ulong> args = stackalloc ulong[22];
        args[0] = P(x);
        args[1] = P(dy);
        args[2] = P(dweight);
        if (variant == ConvDepthwise)
        {
            ConvArguments(args[3..], g, filters, groups, 0, 1);
            int weights = filters * g.KH * g.KW;
            if (weights > 0)
            {
                LaunchGrid(_k.ConvDwBwdWeightF32, (uint)weights, 1, 1, (uint)_shapes.BlockSize, 1, 1, args[..21]);
            }

            return;
        }

        int splits = 1 << ((choice >> 4) & 15);
        var (rows, columns, _) = ConvProduct(ConvolutionShapes.Weight, in g, filters, groups);
        int count = filters * (g.PatchSize / groups);
        if (splits == 1)
        {
            args[3] = P(dweight);
            ConvArguments(args[4..], g, filters, groups, 0, 1);
            LaunchConvProduct(_k.ConvBwdWeightF32, _k.ConvBwdWeightTileF32, choice, rows, columns, groups, args, in g, filters, groups);
            return;
        }

        var part = Allocate(splits * count, zeroed: false);
        try
        {
            args[3] = P(part);
            ConvArguments(args[4..], g, filters, groups, 0, splits);
            LaunchConvProduct(_k.ConvBwdWeightF32, _k.ConvBwdWeightTileF32, choice, rows, columns, groups * splits, args, in g, filters, groups);
            Launch1D(_k.ConvSplitReduceF32, count, P(part), P(dweight), U(count), U(splits), U(count));
        }
        finally
        {
            part.Release();                                                    // reused in stream order
        }
    }

    // The tuning key's mark of a pass over filters kept as stored (its candidates are its own: no composed path).
    private const int StoredConvolutionKey = 1 << 30;

    // A convolution over filters or a bias kept as stored (CudaBackend.StoredOperands.cs): the filters of a per-element
    // type by the stored operands' kernels of their type (the bias, where it is stored, by them too where its description
    // is the filters', else added after by the group kernel of its own type, then the activation); float32 filters with a
    // bias kept as stored by the module's kernels, the bias added after the same way; else the host's, the operands moved
    // as stored.
    private void StoredConvolution(Storage x, Storage weight, Storage? bias, Storage y, in ConvGeometry g, int filters, int groups, ConvActivation activation)
    {
        var kept = StoredOperands(weight);
        bool biasStored = bias is not null && StoredOperands(bias) is not null;
        if (kept is { } f && (!f.Loaded || !f.Filters || !ConvFits(in g, filters, groups)))
        {
            HostConvolution(x, weight, bias, y, in g, filters, groups, activation);
            return;
        }

        if (biasStored && (kept is null || !Equals(bias!.Description, weight.Description)))
        {
            // The bias of a type of its own: the products first, then the bias read through its type, then the activation.
            ConvolutionKernel(x, weight, null, y, in g, filters, groups, ConvActivation.None);
            int n = g.N * filters * g.OH * g.OW;
            GroupScaleShiftKernel(y, null, bias, y, n, filters, g.OH * g.OW, accumulate: false);
            if (ActivationOp(activation) is { } op)
            {
                Unary(op, y, y, n);
            }

            return;
        }

        var stored = kept!;
        var geometry = g;
        int flags = (bias is null ? 0 : 1) | (int)activation << 1 | (biasStored ? PtxKernels.StoredBias : 0);
        int choice = ConvChoice(ConvolutionShapes.Forward, in g, filters, groups, activation, y.Length,
            (c, output) => RunConvolution(c, x, weight, bias, output, geometry, filters, groups, flags, activation, stored), writesOutput: true, y, stored: true);
        RunConvolution(choice, x, weight, bias, y, g, filters, groups, flags, activation, stored);
    }

    // The convolution on the host, its operands moved as stored (the CPU reads stored filters in registers).
    private void HostConvolution(Storage x, Storage weight, Storage? bias, Storage y, in ConvGeometry g, int filters, int groups, ConvActivation activation)
    {
        using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.Convolution);
        Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.Convolution(h[x], h[weight], h.Maybe(bias), h[y], g, filters, groups, activation);
    }

    // ------------------------------------------------------------------ average pooling and resampling

    public override void AvgPoolKernel(Storage x, Storage y, in ConvGeometry g, bool countIncludePad, int padBottom, int padRight)
    {
        int n = g.N * g.C * g.OH * g.OW;
        Launch1D(_k.AvgpoolF32, n, P(x), P(y), U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OH), U(g.OW),
            U(countIncludePad ? 1 : 0), U(padBottom), U(padRight), U(n));
    }

    public override void AvgPoolBackwardKernel(Storage dy, Storage dx, in ConvGeometry g, bool countIncludePad, int padBottom, int padRight)
    {
        int n = g.N * g.C * g.H * g.W;
        Launch1D(_k.AvgpoolBwdF32, n, P(dy), P(dx), U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OH), U(g.OW),
            U(countIncludePad ? 1 : 0), U(padBottom), U(padRight), U(n));
    }

    public override void ResizeNormalizeKernel(Storage x, Storage coefficients, Storage values, Storage y, int planes, int channels, int height, int width,
        int outHeight, int outWidth, int xTaps, int yTaps, bool bytes)
    {
        if ((long)planes * height * width > int.MaxValue || (long)planes * outHeight * outWidth > int.MaxValue)
        {
            base.ResizeNormalizeKernel(x, coefficients, values, y, planes, channels, height, width, outHeight, outWidth, xTaps, yTaps, bytes);
            return;
        }

        int n = planes * outHeight * outWidth;
        Launch1D(_k.ResizeNormalizeF32, n, P(x), P(coefficients), P(values), P(y), U(planes), U(Math.Max(channels, 1)), U(height), U(width), U(outHeight),
            U(outWidth), U(xTaps), U(yTaps), U(bytes ? 1 : 0), U(n));
    }

    // ------------------------------------------------------------------ interpolation and adaptive pooling (PtxKernels.Resampling.cs)

    public override void Interpolate2dKernel(Storage x, Storage y, int planes, int height, int width, int outHeight, int outWidth, InterpolationMode mode,
        bool alignCorners, float scaleHeight, float scaleWidth)
    {
        int n = planes * outHeight * outWidth;
        Launch1D(_k.InterpolateF32, n, P(x), P(y), U(planes), U(height), U(width), U(outHeight), U(outWidth), U(mode == InterpolationMode.Nearest ? 0 : 1),
            U(alignCorners ? 1 : 0), F(scaleHeight), F(scaleWidth), U(n));
    }

    public override void Interpolate2dBackwardKernel(Storage dy, Storage dx, int planes, int height, int width, int outHeight, int outWidth, InterpolationMode mode,
        bool alignCorners, float scaleHeight, float scaleWidth)
    {
        int n = planes * height * width;
        Launch1D(_k.InterpolateBwdF32, n, P(dy), P(dx), U(planes), U(height), U(width), U(outHeight), U(outWidth), U(mode == InterpolationMode.Nearest ? 0 : 1),
            U(alignCorners ? 1 : 0), F(scaleHeight), F(scaleWidth), U(n));
    }

    // The adaptive windows' index arithmetic ((o + 1) · size, (i + 1) · outSize) stays within 32 bits.
    private static bool AdaptiveFits(int height, int width, int outHeight, int outWidth) =>
        (long)(outHeight + 1) * (height + 1) <= int.MaxValue && (long)(outWidth + 1) * (width + 1) <= int.MaxValue;

    public override void AdaptiveAvgPoolKernel(Storage x, Storage y, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(height, width, outHeight, outWidth))
        {
            base.AdaptiveAvgPoolKernel(x, y, planes, height, width, outHeight, outWidth);
            return;
        }

        int n = planes * outHeight * outWidth;
        Launch1D(_k.AdaptiveAvgpoolF32, n, P(x), P(y), U(planes), U(height), U(width), U(outHeight), U(outWidth), U(n));
    }

    public override void AdaptiveAvgPoolBackwardKernel(Storage dy, Storage dx, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(height, width, outHeight, outWidth))
        {
            base.AdaptiveAvgPoolBackwardKernel(dy, dx, planes, height, width, outHeight, outWidth);
            return;
        }

        int n = planes * height * width;
        Launch1D(_k.AdaptiveAvgpoolBwdF32, n, P(dy), P(dx), U(planes), U(height), U(width), U(outHeight), U(outWidth), U(n));
    }

    public override void AdaptiveMaxPoolKernel(Storage x, Storage y, Storage argmax, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(height, width, outHeight, outWidth))
        {
            base.AdaptiveMaxPoolKernel(x, y, argmax, planes, height, width, outHeight, outWidth);
            return;
        }

        int n = planes * outHeight * outWidth;
        Launch1D(_k.AdaptiveMaxpoolF32, n, P(x), P(y), P(argmax), U(planes), U(height), U(width), U(outHeight), U(outWidth), U(n));
    }

    public override void AdaptiveMaxPoolBackwardKernel(Storage dy, Storage argmax, Storage dx, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(height, width, outHeight, outWidth))
        {
            base.AdaptiveMaxPoolBackwardKernel(dy, argmax, dx, planes, height, width, outHeight, outWidth);
            return;
        }

        int n = planes * height * width;
        Launch1D(_k.AdaptiveMaxpoolBwdF32, n, P(dy), P(argmax), P(dx), U(planes), U(height), U(width), U(outHeight), U(outWidth), U(n));
    }
}
