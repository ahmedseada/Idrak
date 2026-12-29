// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models;

/// <summary>
/// A weight a save wrote in a wider type than the one asked for, which has no encoder (<see cref="PretrainedModel.Widened"/>):
/// its values are kept exactly, its size is not.
/// </summary>
/// <param name="Name">The weight's name in the file ("model.layers.0.self_attn.q_proj.weight").</param>
/// <param name="Type">The name of the element type asked for.</param>
/// <param name="Written">The dtype it was written in ("F32").</param>
/// <param name="Merged">Whether an adapter was merged into it; else it was stored in another type than <paramref name="Type"/>.</param>
public readonly record struct WidenedWeight(string Name, string Type, string Written, bool Merged)
{
    /// <summary>The weight, what it was written in and why.</summary>
    public override string ToString() => $"{Name} is written as {Written}, not {Type}: the type has no encoder (ElementType.FromFloat32), and "
        + (Merged ? "an adapter was merged into the weight." : "the weight is not stored in it.");
}
