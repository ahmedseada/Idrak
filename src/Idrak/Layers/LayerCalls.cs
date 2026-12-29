// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;

namespace Idrak.Layers;

// Layers that read the same input: linear ones in one pass over it where the device can (Linear.ForwardMany).
internal sealed class SharedInput
{
    private readonly Module[] _layers;
    private readonly Linear[]? _linear;

    public SharedInput(params Module[] layers)
    {
        _layers = layers;
        var linear = layers.OfType<Linear>().ToArray();
        _linear = linear.Length == layers.Length ? linear : null;
    }

    /// <summary>Each layer's output for <paramref name="input"/>, in the layers' order.</summary>
    public Tensor[] Forward(Tensor input)
    {
        if (_linear is not null)
        {
            return Linear.ForwardMany(input, _linear);
        }

        var outputs = new Tensor[_layers.Length];
        for (int i = 0; i < outputs.Length; i++)
        {
            outputs[i] = _layers[i].Forward(input);
        }

        return outputs;
    }
}

// Several streams side by side in a tensor's last dimension.
internal static class Streams
{
    /// <summary>
    /// <paramref name="x"/> [.., streams · size] normalized a stream at a time (x / sqrt(mean(x²) + epsilon) over its size values),
    /// then scaled by <paramref name="gain"/> + <paramref name="offset"/> [streams · size].
    /// </summary>
    public static Tensor Normalize(Tensor x, Tensor gain, int streams, float epsilon, float offset)
    {
        int width = x.Shape[^1];
        var normed = x.Reshape(-1, width / streams).RmsNormalize(epsilon).Reshape(x.Shape);
        return normed.GroupAffine(offset == 0f ? gain : gain + offset, null, width, 1);
    }

    /// <summary><paramref name="x"/> [batch, steps, size] scaled for each stream by <paramref name="shares"/> [batch, steps, streams]: [batch, steps, streams · size].</summary>
    public static Tensor Spread(Tensor x, Tensor shares)
    {
        int n = x.Shape[0], t = x.Shape[1], size = x.Shape[2], streams = shares.Shape[^1];
        return x.Reshape(n, t, 1, size).Expand(n, t, streams, size).GroupAffine(shares.Reshape(n * t * streams), null, n * t * streams, size).Reshape(n, t, streams * size);
    }
}

// The padding on the left of rows of different lengths (DecodingContext.RowStarts), for layers that carry a state along a row.
internal static class RowPadding
{
    /// <summary>Whether the step opened in <paramref name="context"/> holds positions before a row's start.</summary>
    public static bool Any(DecodingContext? context)
    {
        if (context?.RowStarts is not { } starts)
        {
            return false;
        }

        int from = context.Length;
        foreach (int start in starts)
        {
            if (start > from)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary><paramref name="x"/> [batch, steps, size] with the positions before each row's start zero; x itself when there are none.</summary>
    public static Tensor Zeroed(Tensor x, DecodingContext? context)
    {
        if (!Any(context))
        {
            return x;
        }

        int n = x.Shape[0], t = x.Shape[1], from = context!.Length;
        var kept = new float[n * t];
        for (int b = 0; b < n; b++)
        {
            int padding = Math.Clamp(context.RowStarts![b] - from, 0, t);
            kept.AsSpan(b * t + padding, t - padding).Fill(1f);
        }

        return x.GroupAffine(Tensor.From(kept, [n, t], x.Device), null, n * t, x.Shape[2]);
    }
}
