// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using Idrak.Abstraction;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Cuda;

// Attention over a key/value cache for heads wider than the main module's kernels hold (PtxKernels.WideAttention.cs), over a
// cache of any type that says how a block decodes: float32, int8 with a scale a row, bfloat16, an app's own.
internal sealed unsafe partial class CudaBackend
{
    /// <summary>
    /// The head size from which attention over any cache takes the kernel of wide heads, at most one past the last the other
    /// kernels take; null: each cache's own (<see cref="StoredWideAttentionFrom"/> over a cache kept as an element type, else
    /// one past that last, since the sums run in another order there and the last bits differ). IDRAK_CUDA_WIDE_ATTENTION
    /// sets it at start.
    /// </summary>
    internal static int? WideAttentionFrom
    {
        get;
        set => field = value is int from ? Math.Clamp(from, 1, PtxKernels.DecodeMaxDim + 1) : null;
    } = int.TryParse(Environment.GetEnvironmentVariable("IDRAK_CUDA_WIDE_ATTENTION"), NumberStyles.Integer, CultureInfo.InvariantCulture, out int from)
        ? Math.Clamp(from, 1, PtxKernels.DecodeMaxDim + 1) : null;

    // A cache kept as an element type: from the size where decoding a value once for several rows, by a warp for every 32
    // dimensions, was faster for every prompt timed and for a step over a long cache (over a short one a step takes as long).
    private const int StoredWideAttentionFrom = 65;

    private static bool TakesWideAttention(int dim) => dim >= (WideAttentionFrom ?? PtxKernels.DecodeMaxDim + 1);

    /// <summary>
    /// Whether a long prompt's attention measures its split count too. Its rows alone fill the device many times over, so one
    /// split (or the wide kernel's formula) is taken at once: a measurement there takes seconds. IDRAK_CUDA_MEASURE_PROMPTS
    /// sets it at start.
    /// </summary>
    internal static bool MeasuresPrompts { get; set; } = Environment.GetEnvironmentVariable("IDRAK_CUDA_MEASURE_PROMPTS") is "1" or "true";

    /// <summary>Tests and benchmarks: the rows a block of the wide kernel serves together, its warps, and whether its sums stay in shared memory, instead of what the device's limits give.</summary>
    internal static (int Rows, int Warps, bool Shared)? WideAttentionCut { get; set; }

    // The rows a block serves together at most: each keeps about eight registers through the loop (its range, maximum, sum,
    // decay and score) beside a tile's values (32) and some 80 more, within those a thread can name.
    private static readonly int WideRows = PtxKernels.RowsWithin(each: 8, besides: 32 + 80);

    // The shape for heads of `dim`. Several rows (a prompt): as many together as a thread's registers hold, each key and value
    // decoded once for them, their sums in the block's part of the partial results, so nothing of the head's width is in
    // shared memory; blocks of two warps, several of which fit a multiprocessor's registers. One row (a step): a warp for
    // every 32 dimensions, as many as fit the registers, and its sums in shared memory where the device holds them there.
    private PtxKernels.WideAttentionShape WideShape(int dim, int rowsPerHead, bool together, bool starts, ulong query)
    {
        int units = (dim + 31) / 32, registers = _limits.RegistersPerBlock > 0 ? _limits.RegistersPerBlock : 65536;
        int most = Math.Clamp(registers / (32 * PtxKernels.ThreadRegisters), 1, units);
        int width = query % 16 == 0 && dim % 4 == 0 ? 4 : query % 8 == 0 && dim % 2 == 0 ? 2 : 1;
        bool tail = dim % 32 != 0;
        if (WideAttentionCut is { } cut)
        {
            return new PtxKernels.WideAttentionShape(together ? cut.Rows : 1, cut.Warps, cut.Shared ? units * 32 : 0, starts, tail, width);
        }

        int rows = together ? Math.Min(WideRows, (int)BitOperations.RoundUpToPowerOf2((uint)rowsPerHead)) : 1;
        var shape = new PtxKernels.WideAttentionShape(rows, together ? Math.Min(2, most)
            : (int)BitOperations.RoundUpToPowerOf2((uint)(most / 2 + 1)), together ? 0 : units * 32, starts, tail, width);
        if (shape.SharedBytes > _limits.SharedPerBlock)
        {
            shape = shape with { SharedDim = 0 };
        }

        while (shape.SharedBytes > _limits.SharedPerBlock && (shape.Warps > 1 || shape.Rows > 1))
        {
            shape = shape.Warps > 1 ? shape with { Warps = shape.Warps / 2 } : shape with { Rows = shape.Rows / 2 };
        }

        return shape;
    }

    // Rows of `words` words a cached position. `together`: the rows of a head are many (a prompt) and share each value decoded.
    private void WideAttention(ElementType type, Storage q, Storage keys, Storage values, Storage? keyScales, Storage? valueScales, Storage position, Storage y, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, int words, bool together, AttentionVariant variant, Storage? starts = null, int headsPerRow = 1)
    {
        if (heads == 0 || rowsPerHead == 0 || dim == 0)
        {
            return;
        }

        var format = StoredFormat.Of(type)!;
        var shape = WideShape(dim, rowsPerHead, together, starts is not null, P(q));
        int whole = format.WholeStretchFor(dim), rowBytes = words * sizeof(float);
        int width = whole == 0 ? 1 : rowBytes % 16 == 0 && P(keys) % 16 == 0 && P(values) % 16 == 0 ? 4 : rowBytes % 8 == 0 && P(keys) % 8 == 0 && P(values) % 8 == 0 ? 2 : 1;
        IntPtr kernel = StoredFunction(new StoredKernel(StoredKernelKind.AttentionWide, format.Program.Signature, new StoredScaleShape(keyScales is not null, false, 0), false,
            Whole: whole, Width: width, Wide: shape), format);

        int groups = heads * ((rowsPerHead + shape.Rows - 1) / shape.Rows);
        var attention = new DecodeAttention(5, q, keys, values, keyScales, valueScales, y, rowsPerHead, steps, capacity, dim, scale, words, variant, groups, starts, headsPerRow, kernel, shape);
        if (shape.Rows > 1 && DecodeSplits is null && !MeasuresPrompts)
        {
            // A prompt's groups fill the device by themselves, or are shared out until they do: nothing to measure, and a
            // prompt's launches are long ones to time.
            int resident = Math.Max(1, _multiprocessors) * Math.Max(1, (_limits.RegistersPerBlock > 0 ? _limits.RegistersPerBlock : 65536) / (32 * shape.Warps * PtxKernels.ThreadRegisters));
            RunDecode(attention, SplitCounters(groups), Math.Clamp((resident + groups - 1) / groups, 1, Math.Clamp(capacity / 64, 1, 64)), 1, P(position));
            return;
        }

        // A step's blocks a row and their least share are measured as the other caches' are, under the program's own key.
        int tuning = format.Identity & ~127 | 64 | (shape.Rows > 1 ? 32 : 0) | (starts is not null ? 16 : 0);
        DecodeSplit(WindowedTuning(tuning, variant, capacity), attention, position);
    }

    private void LaunchWide(in DecodeAttention a, int splits, int minChunk, Storage part, Storage counters, ulong at) =>
        Launch(a.Kernel, (uint)a.Rows, (uint)splits, 1, (uint)(32 * a.Wide!.Value.Warps), 1,
            P(a.Q), P(a.Keys), P(a.Values), a.KeyScales is null ? 0UL : P(a.KeyScales), a.ValueScales is null ? 0UL : P(a.ValueScales), at, P(a.Y), P(part), P(counters),
            a.Starts is null ? 0UL : P(a.Starts), (ulong)a.Words * sizeof(float), U(1), U(1), U(a.RowsPerHead), U(a.Steps), U(a.Capacity), U(a.Dim), F(a.Scale),
            U(minChunk), U(a.Variant.Window), F(a.Variant.Softcap), U(a.HeadsPerRow));
}
