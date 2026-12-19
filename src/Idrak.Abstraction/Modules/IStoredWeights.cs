// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

/// <summary>
/// A layer holding weights kept as their checkpoint stores them (their own element type, never widened), which take no
/// gradient: a trainer that trains the layer first makes their float32 masters from the stored values
/// (<see cref="TrainStored"/>); a layer it leaves frozen keeps them as stored.
/// </summary>
public interface IStoredWeights
{
    /// <summary>Whether the layer holds weights kept as stored (a type other than float32's own words, or float32 rows kept as stored).</summary>
    bool HoldsStored { get; }

    /// <summary>
    /// Replaces the weights kept as stored with float32 parameters made from their stored values (read through their type,
    /// in the layer's own layout), which take gradients; the stored copies are released. Nothing where it holds none.
    /// </summary>
    void TrainStored();
}
