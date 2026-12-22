// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Networking.Training;

/// <summary>
/// Where a tensor is among a run's parameters, found by reference without a table. The search starts at the place after
/// the one found last and goes outward, a place on each side in turn. A pass asks for the parameters in about their order
/// (a module's, in Parameters() order) or its reverse (a backward pass finishing them), so most take a look or two. A
/// tensor that is not a parameter costs a walk of them all. One thread asks at a time.
/// </summary>
internal sealed class ParameterPlaces(IReadOnlyList<Tensor> parameters)
{
    private readonly Tensor[] _parameters = [.. parameters];
    private int _next;

    /// <summary>The place of <paramref name="tensor"/> among the parameters, or -1.</summary>
    public int Of(Tensor tensor)
    {
        var parameters = _parameters;
        int hint = _next;
        for (int d = 0; ; d++)
        {
            int up = hint + d, down = hint - 1 - d;
            if (up >= parameters.Length && down < 0)
            {
                return -1;
            }

            if (up < parameters.Length && ReferenceEquals(parameters[up], tensor))
            {
                _next = up + 1;
                return up;
            }

            if (down >= 0 && ReferenceEquals(parameters[down], tensor))
            {
                _next = down + 1;
                return down;
            }
        }
    }
}
