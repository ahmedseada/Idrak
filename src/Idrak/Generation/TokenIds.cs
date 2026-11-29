// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Generation;

/// <summary>
/// Token ids as a model's input: the generators' prompt, window and step tensors and the training batches' inputs, as
/// int32 indices (<see cref="Tensor.Indices(ReadOnlySpan{int}, ReadOnlySpan{int}, Device)"/>): every device's kernels read
/// them as they are, no float32 values between.
/// </summary>
internal static class TokenIds
{
    /// <summary><paramref name="ids"/> (whole numbers) as an int32 tensor of <paramref name="shape"/> on <paramref name="device"/>.</summary>
    /// <exception cref="ArgumentException">An id is not a whole number an int32 holds.</exception>
    public static Tensor Of(ReadOnlySpan<float> ids, ReadOnlySpan<int> shape, Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        int[] values = ArrayPool<int>.Shared.Rent(Math.Max(1, ids.Length));
        try
        {
            for (int i = 0; i < ids.Length; i++)
            {
                float id = ids[i];
                values[i] = id == MathF.Floor(id) && id >= int.MinValue && id <= int.MaxValue ? (int)id
                    : throw new ArgumentException($"Id {id} (element {i}) is not a whole number.", nameof(ids));
            }

            return Tensor.Indices(values.AsSpan(0, ids.Length), shape, device);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(values);
        }
    }

    /// <summary><paramref name="ids"/> as an int32 tensor of <paramref name="shape"/> on <paramref name="device"/>.</summary>
    public static Tensor Of(ReadOnlySpan<int> ids, ReadOnlySpan<int> shape, Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return Tensor.Indices(ids, shape, device);
    }
}
