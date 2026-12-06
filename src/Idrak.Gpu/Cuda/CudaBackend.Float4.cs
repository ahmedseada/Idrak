// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Gpu.Cuda;

// The block-scaled float4 lane of the stored products (prompts): a plan whose codes are E2M1 with one power-of-two scale a
// block (DescribedPlan.Float4Digits, from the description alone) multiplied by mma.sync kind::mxf4nvf4 (PtxKernels.Float4.cs),
// x carried in E2M1 digits a block of 16 (XForm.E2M1Blocks16, the digits the type's gate asks for). Offered beside the
// integer lane over narrow codes, each tile shape with and without the pragma and by its k splits, the measured choice
// picking per shape (the integer lane stays the first candidate: the formulas' choice). Only where the device has the
// float4 kinds, their architecture-specific target and ldmatrix (CudaFeatures.MmaFloat4, CudaDeviceLimits.SpecificTarget,
// CudaFeatures.LoadMatrix; hidden by IDRAK_CUDA_HIDE=mma.fp4, target.a and target.f, ldmatrix, and plain) and only for weights whose scales' span fits the kind's UE4M3
// (checked when they are uploaded: CudaStorage.Float4Base); everywhere else the other lanes take the product.
internal sealed unsafe partial class CudaBackend
{
    // The float4 lanes: 400 + 16 · tile shape (PtxKernels.Float4Tiles) + 8 with the pragma + the k split's place in
    // Float4Splits.
    private const int Float4Lane = 400;

    private static readonly int[] Float4Splits = [1, 2];

    private static readonly int Float4LaneEnd = Float4Lane + 16 * PtxKernels.Float4Tiles.Length;

    private static int Float4LaneOf(int shape, bool throughput, int split) => Float4Lane + 16 * shape + (throughput ? 8 : 0) + split;

    private static bool IsFloat4Lane(int lane) => lane >= Float4Lane && lane < Float4LaneEnd;

    // A float4 lane's tile shape, whether its kernel carries the pragma, and its k split.
    private static (int Shape, bool Throughput, int Splits) Float4Of(int lane)
    {
        int r = lane - Float4Lane;
        return (r / 16, r % 16 >= 8, Float4Splits[r % 8]);
    }

    private static string Float4Name(int lane)
    {
        var (shape, throughput, splits) = Float4Of(lane);
        var tile = PtxKernels.Float4Tiles[shape];
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, block-scaled float4 tensor cores (kind::mxf4nvf4: the codes E2M1 as stored, each block's scale a UE4M3 under the weight's base; x as E2M1 digits a block of 16; {tile.RowsW} x {tile.RowsX} tiles in stages of {tile.StageValues} values){(splits > 1 ? $", k split in {splits}" : "")}{(throughput ? ", the mma_throughput pragma" : "")}");
    }

    /// <summary>How the float4 lane takes x: E2M1 digits a block of 16, as many as the type's gate asks for.</summary>
    private static XRounding Float4Rounding(DescribedPlan plan) => new(XForm.E2M1Blocks16, plan.Float4Digits);

    // The float4 lane's kernels of a type on this device: x's digits, the product in each tile shape and pragma
    // ([2 · shape + pragma]; zero where its shared memory passes the device's), and the writers of x that round it to the
    // digits as they write it (the residual and norm, the gated activation; zero where the module has none).
    private sealed class Float4Functions(IntPtr quant, IntPtr[] mma, IntPtr norm, IntPtr gated)
    {
        public IntPtr Quant { get; } = quant;

        public IntPtr[] Mma { get; } = mma;

        public IntPtr Norm { get; } = norm;

        public IntPtr Gated { get; } = gated;
    }

    // The type's float4 kernels, loaded the first time (null where the device has no float4 kinds or the module does not
    // load: the lane is not offered); kept in the type's CUDA plan for this device.
    private Float4Functions? Float4Module(DescribedPlan plan)
    {
        var kept = Kept(plan.Owner!);
        return kept.Float4Loaded ? (Float4Functions?)kept.Float4 : LoadFloat4(plan, kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private Float4Functions? LoadFloat4(DescribedPlan plan, CudaTypePlan.OnDevice kept)
    {
        lock (_typedLock)
        {
            if (kept.Float4Loaded)
            {
                return (Float4Functions?)kept.Float4;
            }

            Float4Functions? functions = null;
            if (plan.Float4Digits > 0 && (_limits.Features & (CudaFeatures.MmaFloat4 | CudaFeatures.LoadMatrix)) == (CudaFeatures.MmaFloat4 | CudaFeatures.LoadMatrix)
                && _limits.SpecificTarget is { } target)
            {
                string moduleName = PtxKernels.Float4ModuleName(plan);
                var (kernels, source) = PtxKernels.Float4Module(plan, target, _limits.Features, _limits.SharedPerBlockOptin);
                if (LoadModuleText(moduleName, source, out string? reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        IntPtr quant = IntPtr.Zero, norm = IntPtr.Zero, gated = IntPtr.Zero;
                        var mma = new IntPtr[2 * PtxKernels.Float4Tiles.Length];
                        int carveout = Carveout(plan);
                        foreach (var kernel in kernels)
                        {
                            IntPtr function = loaded.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
                            switch (kernel.Role)
                            {
                                case PtxKernels.DescribedRole.Float4Quant:
                                    quant = function;
                                    break;
                                case PtxKernels.DescribedRole.Float4Norm:
                                    norm = function;
                                    break;
                                case PtxKernels.DescribedRole.Float4Gated:
                                    gated = function;
                                    break;
                                default:
                                    mma[kernel.Index] = function;
                                    break;
                            }
                        }

                        loaded.Publish();
                        functions = new Float4Functions(quant, mma, norm, gated);
                    }
                    catch (CudaException e)
                    {
                        reason = $"{moduleName}: {e.Message}";
                    }
                }

                if (functions is null)
                {
                    // The text of the device's own features, refused by its driver: the generator's fault (a proof fails on it).
                    KeepFailure($"{moduleName}: the float4 lane's text did not load: {reason}");
                }
            }

            kept.KeepFloat4(functions);
            return functions;
        }
    }

    // Whether the float4 lane in tile shape `shape` (with the pragma: `throughput`) takes the product: prompts, the plan
    // read by the lane (DescribedPlan.Float4Digits), k whole stages of the shape's, rows of a multiple of 4 bytes (each
    // staged row's offset in its 16-byte window a multiple of 4: the codes' words at places known when generated), x's
    // digits within what a storage holds, and the shape's kernel loaded here. Whether a weight's scales fit the kind's
    // UE4M3 is the weight's (Float4Reads).
    private bool Float4Takes(DescribedPlan plan, TypeDescription description, int m, int k, int shape, bool throughput) =>
        plan.Float4Digits > 0 && m > PtxKernels.TypedGemvRows[^1] && k > 0 && k % PtxKernels.Float4Tiles[shape].StageValues == 0
        && DescribedRow(plan, description, k, out int rowBytes, out _) && rowBytes % 4 == 0
        && ((long)plan.Float4Digits * m * k * 9 / 16 + 4L * m) / sizeof(float) < int.MaxValue
        && (_limits.Features & (CudaFeatures.MmaFloat4 | CudaFeatures.LoadMatrix)) == (CudaFeatures.MmaFloat4 | CudaFeatures.LoadMatrix) && _limits.SpecificTarget is not null
        && Float4Module(plan) is { } functions && functions.Quant != 0 && functions.Mma[2 * shape + (throughput ? 1 : 0)] != 0;

    // Whether the float4 lane reads the stored weight: its scales' span checked within the kind's UE4M3 when it was uploaded.
    private static bool Float4Reads(Storage weight) => weight is CudaStorage { Float4Base: >= 0 };

    // The float4 lanes taking the shape, added after `count` candidates: each tile shape without and with the pragma, by
    // its k splits (a split whole stages of the shape's, at least two a part). Its rounding of x within the type's gate (the plan's digits
    // are the fewest that pass it).
    private int AddFloat4(DescribedPlan plan, TypeDescription description, int m, int k, Span<int> into, int count)
    {
        if (plan.Float4Digits == 0 || !plan.Admits(Float4Rounding(plan)))
        {
            return count;
        }

        for (int shape = 0; shape < PtxKernels.Float4Tiles.Length; shape++)
        {
            int stages = k / PtxKernels.Float4Tiles[shape].StageValues;
            foreach (bool throughput in (ReadOnlySpan<bool>)[false, true])
            {
                if (!Float4Takes(plan, description, m, k, shape, throughput))
                {
                    continue;
                }

                for (int s = 0; s < Float4Splits.Length; s++)
                {
                    if (Float4Splits[s] == 1 || stages >= 2 * Float4Splits[s])
                    {
                        into[count++] = Float4LaneOf(shape, throughput, s);
                    }
                }
            }
        }

        return count;
    }

    // The candidates less the float4 lanes (a weight whose scales the kind's UE4M3 does not hold), in their order.
    private static int WithoutFloat4(Span<int> candidates, int count)
    {
        int kept = 0;
        for (int i = 0; i < count; i++)
        {
            if (!IsFloat4Lane(candidates[i]))
            {
                candidates[kept++] = candidates[i];
            }
        }

        return kept;
    }

    // x's E2M1 digits for the float4 products (a call's, in queue order): the digits' codes, their scales, the rows' powers of two.
    private readonly KeptScratch _float4X = new();

    // x rounded to the plan's E2M1 digits (PtxKernels.DescribedFloat4Quant): codes [digits][m][k / 2] bytes, scales
    // [digits][m][k / 16] bytes, the rows' powers of two [m] floats, one after another; their addresses. Where the kernel that
    // wrote x rounded it so as it wrote it (a norm, the gated activation: Float4Rounded), its digits, nothing launched.
    // The layout is kept for the writers of the next x of k values a row (RoundingAhead, RoundingFor), as an integer
    // lane's (DescribedQuantize).
    private (ulong Codes, ulong Scales, ulong Rows) Float4Quantize(DescribedPlan plan, Float4Functions functions, Storage x, int m, int k)
    {
        var layout = Float4Layout(plan, functions, k);
        if (_rounded is { } kept && ReferenceEquals(kept.X, x) && kept.M == m && kept.Layout == layout && kept.Launch == Volatile.Read(ref _launches))
        {
            _rounded = null;
            return (kept.Codes, kept.Scales, kept.Sums);                     // the writer of x rounded it so
        }

        _rounded = null;
        KeepLayout(layout, few: false);
        var (q, s, g) = Float4Scratch(plan.Float4Digits, m, k);
        Launch(functions.Quant, (uint)m, 1, 256, 1, P(x), q, s, g, U(m), U(k));
        return (q, s, g);
    }

    // The float4 lane's layout of x's rounding (its digits a row of k values; Float4Quantize), as the writers of x know it.
    private static Rounding Float4Layout(DescribedPlan plan, Float4Functions functions, int k) => new(k, k, 0, false, plan.Float4Digits, functions);

    // The scratch x's E2M1 digits of m rows of k values go into (Float4Quantize's layout): the codes', scales' and rows' addresses.
    private (ulong Codes, ulong Scales, ulong Rows) Float4Scratch(int digits, int m, int k)
    {
        long codes = (long)digits * m * k / 2, scales = (long)digits * m * k / 16;
        var scratch = _float4X.Get(this, (int)((codes + scales + 4L * m + sizeof(float) - 1) / sizeof(float)));
        ulong q = P(scratch), s = q + (ulong)codes, g = s + (ulong)scales;
        return (q, s, g);
    }

    // The float4 product by lane `lane` (`rounded`: x as Float4Quantize rounded it already for this plan, a group sharing
    // x), k split in the lane's parts (whole stages; their sums added in order): y = the kind's sums · the x row's power of
    // two · 2^(base − one − 8), base the weight's checked scale code (CudaStorage.Float4Base).
    private bool RunFloat4(int lane, DescribedPlan plan, Storage x, Storage w, Storage y, int m, int n, int k, (ulong Codes, ulong Scales, ulong Rows)? rounded = null)
    {
        var (shape, throughput, splits) = Float4Of(lane);
        if (!Float4Reads(w) || !Float4Takes(plan, w.Description!, m, k, shape, throughput) || !DescribedRow(plan, w.Description!, k, out int rowBytes, out _)
            || Float4Module(plan) is not { } functions)
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        var (q, s, g) = rounded ?? Float4Quantize(plan, functions, x, m, k);
        var tile = PtxKernels.Float4Tiles[shape];
        int stages = k / tile.StageValues, per = (stages + splits - 1) / splits, used = (stages + per - 1) / per;
        var target = used == 1 ? y : _splitPartials.Get(this, used * m * n);
        int baseCode = ((CudaStorage)w).Float4Base;
        t_sharedBytes = (uint)PtxKernels.Float4Shared(plan, shape);
        Launch(functions.Mma[2 * shape + (throughput ? 1 : 0)], (uint)((n + tile.RowsW - 1) / tile.RowsW), (uint)((m + tile.RowsX - 1) / tile.RowsX), (uint)used,
            (uint)tile.Threads, 1, q, s, g, P(w), P(target), U(m), U(n), U(k), U(rowBytes), U(per), U(baseCode), F(MathF.ScaleB(1f, baseCode - plan.Float4One - 8)));
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    // ------------------------------------------------------------------ the weights' check when they are uploaded

    // The span the kind's UE4M3 holds a weight's scales in: 2^-9 (its least subnormal) to 2^8 below and at the base.
    private const int Float4Span = 17;

    // Notes on `destination` whether the float4 lane reads the stored values `words` uploaded into it whole: the base scale
    // code (Float4BaseOf), else −1; any other write into it (a part uploaded, a copy of other values) leaves −1.
    private static void NoteFloat4(ReadOnlySpan<float> words, Storage destination)
    {
        if (destination is not CudaStorage storage)
        {
            return;
        }

        storage.Float4Base = -1;
        if (destination.Description is not { Code.Bits: 4, Scales.Count: 1 } description || words.Length != destination.Length
            || CudaTypePlan.Of(description).Plan is not { Float4Digits: > 0 } plan)
        {
            return;
        }

        long bytes = destination.Type.ByteCount(destination.ElementCount);
        storage.Float4Base = bytes <= (long)words.Length * sizeof(float) ? Float4BaseOf(plan, MemoryMarshal.AsBytes(words)[..(int)bytes]) : -1;
    }

    // A copy of the words of one storage into another: the copy's check is the source's where it takes all of the source's
    // values of the same description, else none.
    private static void CopiedFloat4(Storage x, Storage y, int n)
    {
        if (y is CudaStorage target)
        {
            target.Float4Base = x is CudaStorage { Float4Base: >= 0 } source && y.Typed && x.Typed && Equals(x.Description, y.Description)
                && n == x.ElementCount && n == y.ElementCount ? source.Float4Base : -1;
        }
    }

    /// <summary>
    /// The base scale code of stored values <paramref name="bytes"/> the float4 lane reads them with, or −1 where it does
    /// not: every block's scale code finite, and the blocks' codes within <see cref="Float4Span"/> below the base, the
    /// largest code (the kind's UE4M3 of 2^(code − base + 8): 2^-9 to 2^8, exact); where the codes span more, the base and
    /// the span of only the blocks holding a value that is not zero (a block of zeros gives zeros at any scale: the kernel
    /// gives a code below the span 0 and one above the base 2^8).
    /// </summary>
    internal static int Float4BaseOf(DescribedPlan plan, ReadOnlySpan<byte> bytes)
    {
        int steps = plan.PatternValues / 32, mask = (1 << plan.Float4ScaleBits) - 1, most = -1, least = int.MaxValue;
        var finite = plan.Float4Finite;
        for (int at = 0; at + plan.PatternBytes <= bytes.Length; at += plan.PatternBytes)
        {
            for (int s = 0; s < steps; s++)
            {
                int code = bytes[at + plan.Float4Scales[s]] & mask;
                if (!finite[code])
                {
                    return -1;
                }

                (most, least) = (Math.Max(most, code), Math.Min(least, code));
            }
        }

        if (most < 0 || most - least <= Float4Span)
        {
            return Math.Max(most, 0);
        }

        // The blocks holding a value that is not zero (an E2M1 code's magnitude bits not all zero).
        (most, least) = (-1, int.MaxValue);
        for (int at = 0; at + plan.PatternBytes <= bytes.Length; at += plan.PatternBytes)
        {
            for (int s = 0; s < steps; s++)
            {
                var codes = bytes.Slice(at + plan.Float4Codes[s], 16);
                bool any = false;
                foreach (byte b in codes)
                {
                    any |= (b & 0x77) != 0;
                }

                if (any)
                {
                    int code = bytes[at + plan.Float4Scales[s]] & mask;
                    (most, least) = (Math.Max(most, code), Math.Min(least, code));
                }
            }
        }

        return most < 0 ? 0 : most - least <= Float4Span ? most : -1;
    }
}
