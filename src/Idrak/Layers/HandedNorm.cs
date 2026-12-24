// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Layers;

/// <summary>
/// A layer's input normalized by the layer's first norm, computed ahead by the layer before (a decoder block's last
/// residual addition fused with the next norm), and the digits written with it for the products that read it first (null:
/// none). The layers' runner (<see cref="Sequential"/>) passes it from one layer to the next as an argument and disposes of
/// it after the layer that takes it.
/// </summary>
internal readonly record struct HandedNorm(Tensor Normalized, XDigits? Digits);

/// <summary>
/// A layer's result under the runner: its output, the next layer's normalization it computed ahead (null: none), and
/// whether its output is the normalization it was handed (a norm that took it: the output owns it now).
/// </summary>
internal readonly record struct HandedRun(Tensor Output, HandedNorm? Next, bool Took = false);

/// <summary>
/// A layer the runner hands the normalization the layer before computed ahead for it, and that may compute the next
/// layer's the same way (<see cref="HandedNorm"/>): a decoder block, a lazy layer standing for one, the final norm.
/// </summary>
internal interface IHandingLayer
{
    /// <summary>
    /// The layer over <paramref name="input"/> (cached where <paramref name="context"/> is given). <paramref name="handed"/>:
    /// the input's normalization by the layer's first norm, computed by the layer before (null: the layer normalizes
    /// itself); the caller's, disposed of by it. <paramref name="handOn"/>: the caller takes the next layer's normalization
    /// computed ahead (else the layer computes none). <paramref name="lastRow"/>: only the input's last position's output is
    /// read (the last cached layer of a step whose context reads the last position only, DecodingContext.LastPositionOnly):
    /// a layer may run its work after attention on that row alone, its keys and values still written for every position,
    /// and give [batch, 1, width]; a layer that does not gives every position (the runner narrows it).
    /// </summary>
    HandedRun Run(Tensor input, HandedNorm? handed, bool handOn, DecodingContext? context, bool lastRow = false);
}
