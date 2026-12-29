// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Causal attention over packed sequences (ISegmentedAttentionBackend) on the span kernels (VulkanBackend.Spans.cs): the
// range each query row sees, from its sequence's start (raised to the window's first position) to itself, is written on
// the device by segment_spans, so nothing is read back and nothing runs on the host (a training step with packed
// sequences records as a graph), with each row's sequence start, on whose grid the forward pass tiles the row's keys. The
// head sizes answered are those the span kernels take, forward and backward: past them a call is refused, and the callers
// pad their batches and compose the attention, on the device. What cannot be told from the head size (a storage past a binding, heads that do not divide
// into packed rows) goes to the host fallback.
internal sealed partial class VulkanBackend : ISegmentedAttentionBackend
{
    bool ISegmentedAttentionBackend.SupportsSegmented(int dim, AttentionVariant variant) => SegmentsHeads(dim);

    private bool SegmentsHeads(int dim) => !KernelsOff && dim > 0 && dim <= SpanHeadDim;

    bool ISegmentedAttentionBackend.AttentionSegmented(Storage q, Storage keys, Storage values, Storage y, Storage? logSumExp, Storage starts, Storage ends,
        int heads, int headsPerRow, int rowsPerHead, int steps, int dim, float scale, AttentionVariant variant)
    {
        if (!SegmentsHeads(dim))
        {
            return false;
        }

        if (!SegmentsOnDevice(heads, headsPerRow, rowsPerHead, steps) || !Fit(starts))
        {
            return AttentionSegmentedOnHost(q, keys, values, y, logSumExp, starts, ends, heads, headsPerRow, rowsPerHead, steps, dim, scale, variant);
        }

        var (spanStarts, spanEnds, origins) = SegmentSpans(starts, heads / headsPerRow, rowsPerHead, steps, variant.Window);
        try
        {
            // Tiled on each sequence's own grid: a sequence's values do not depend on where it is packed or what is packed
            // beside it (a behaviour pass and a training step that pack the same sequence apart agree to the bit).
            Spans(q, keys, values, spanStarts, spanEnds, origins, y, logSumExp, heads, heads, headsPerRow, rowsPerHead, steps, dim, scale, variant);
        }
        finally
        {
            spanStarts.Release();                                              // reused in queue order
            spanEnds.Release();
            origins.Release();
        }

        return true;
    }

    bool ISegmentedAttentionBackend.AttentionSegmentedBackward(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput,
        Storage dq, Storage dkeys, Storage dvalues, Storage starts, Storage ends, int heads, int headsPerRow, int rowsPerHead, int steps, int dim, float scale,
        AttentionVariant variant)
    {
        if (!SegmentsHeads(dim))
        {
            return false;
        }

        if (!SegmentsOnDevice(heads, headsPerRow, rowsPerHead, steps) || !Fit(starts))
        {
            return AttentionSegmentedBackwardOnHost(q, keys, values, output, logSumExp, dOutput, dq, dkeys, dvalues, starts, ends, heads, headsPerRow,
                rowsPerHead, steps, dim, scale, variant);
        }

        var (spanStarts, spanEnds, origins) = SegmentSpans(starts, heads / headsPerRow, rowsPerHead, steps, variant.Window);
        try
        {
            AttentionSpansBackwardKernel(q, keys, values, spanStarts, spanEnds, output, logSumExp, dOutput, dq, dkeys, dvalues, heads, heads, headsPerRow,
                rowsPerHead, steps, dim, scale, variant);
        }
        finally
        {
            spanStarts.Release();
            spanEnds.Release();
            origins.Release();
        }

        return true;
    }

    // Whether the span kernels take this attention's rows: whole packed rows of heads, and a table that fits
    // one storage (the kernels themselves fall back for storages they cannot bind).
    private static bool SegmentsOnDevice(int heads, int headsPerRow, int rowsPerHead, int steps) =>
        heads > 0 && headsPerRow > 0 && heads % headsPerRow == 0 && rowsPerHead > 0
        && steps > 0 && (long)heads / headsPerRow * rowsPerHead <= int.MaxValue;

    // Each query row's range of keys and its sequence's start ([tables, rows] starts, ends and origins), written on the
    // device from the packed rows' starts.
    private (Storage Starts, Storage Ends, Storage Origins) SegmentSpans(Storage starts, int tables, int rows, int steps, int window)
    {
        int count = tables * rows;
        var spanStarts = Allocate(count, zeroed: false);
        var spanEnds = Allocate(count, zeroed: false);
        var origins = Allocate(count, zeroed: false);
        Span<byte> b = stackalloc byte[16];
        Grid("segment_spans", count, [starts, spanStarts, spanEnds, origins], new Push(b).I(tables).I(rows).I(steps).I(Math.Max(window, 0)).Bytes);
        return (spanStarts, spanEnds, origins);
    }
}
