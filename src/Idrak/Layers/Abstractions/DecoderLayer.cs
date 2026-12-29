// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models.Abstractions;

namespace Idrak.Layers.Abstractions;

/// <summary>
/// A layer of a decoder as its model holds it, whatever its parts: it computes where the model places it
/// (<see cref="PlacedOn"/>), its input crossing to that device and its caches and states kept there. The library builds
/// <see cref="DecoderBlock"/>, and <see cref="ComposedDecoderBlock"/> for the parts of registered kinds.
/// </summary>
public abstract class DecoderLayer : Module, ICachedModule, IDecoderBlock
{
    private protected DecoderLayer()
    {
    }

    /// <inheritdoc />
    public abstract int Width { get; }

    /// <summary>
    /// The device this block computes on when its model is split between devices (<see cref="WeightPlacements"/>: its
    /// weights were made there, its input is moved there first and its key/value cache is the context's counterpart there,
    /// <see cref="DecodingContext.On"/>), or null (the default): it computes where its input is.
    /// </summary>
    public Device? PlacedOn { get; internal set; }

    // Where the block's output goes when the next part of the model is on another device (the last block of a part), or null.
    internal Device? OutputTo { get; set; }

    /// <summary>
    /// The RMS normalization that follows this block (the next block's attention norm, or the final norm), set by
    /// <see cref="DecoderSpec"/>: when nothing records gradients, the block's last residual addition and that
    /// normalization run as one kernel and the norm reuses the result.
    /// </summary>
    internal RMSNorm? NextNorm { get; set; }

    // The norm this block starts with, which the block before may compute with its last addition (NextNorm), or null.
    internal virtual Module? FirstNorm => null;

    // The decoder's layers this block belongs to when they are placed, built lazily or moved (DecoderLayers), or null.
    internal DecoderLayers? Layers { get; set; }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => PlacedOn is null ? Run(input, null) : Placed(input, null);

    /// <inheritdoc />
    public Tensor ForwardCached(Tensor input, DecodingContext context)
    {
        Layers?.Watch(context);                                          // a placement that follows the memory moves layers at its step boundaries
        return PlacedOn is null ? Run(input, context) : Placed(input, context);
    }

    // The block's pass where its input is: whole (no context) or the new positions of a cached one.
    private protected abstract Tensor Run(Tensor input, DecodingContext? context);

    // A block of a split model: the activation crosses to its device (and on to the next part's), counted as bus traffic
    // (OffloadTraffic); the cache is the context's counterpart on its device. Inference only: a crossing is a copy that
    // records no gradient, and a recorded graph cannot read the activation back.
    private Tensor Placed(Tensor input, DecodingContext? context)
    {
        var device = PlacedOn!;
        bool crosses = input.Device != device || OutputTo is not null;
        if (crosses && ComputeGraph.IsCapturing)
        {
            throw new NotSupportedException("A decoder split between devices moves its activations between them (through the host), which a recorded graph cannot; the step runs as it is.");
        }

        if (crosses && Autograd.IsEnabled && input.RequiresGrad)
        {
            throw new NotSupportedException($"{Name} computes on {device} apart from the rest of its model (a weight placement split): a split model runs inference; train it on one device.");
        }

        var output = Run(CrossTo(input, device), context?.On(device));
        return OutputTo is { } next ? CrossTo(output, next) : output;
    }

    private static Tensor CrossTo(Tensor x, Device to)
    {
        if (x.Device == to)
        {
            return x;
        }

        OffloadTraffic.CountBoundary((long)x.Size * sizeof(float));
        return x.To(to);
    }
}
