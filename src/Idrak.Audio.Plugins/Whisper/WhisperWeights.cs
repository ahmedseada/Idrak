// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;
using Idrak.Models;

namespace Idrak.Audio.Plugins.Whisper;

/// <summary>
/// The layers of a Whisper-style checkpoint read from its tensors (transformers' names), one tensor at a time: a tensor of a
/// type of its own (a bfloat16 or float16 checkpoint's) kept as stored, never widened (StoredWeights: projections by
/// Linear.FromStored, vectors and tables as stored tensors, which take no gradient); float32 ones (a store read for
/// training, StoredWeights.ForTraining) as values that train.
/// </summary>
internal static class WhisperWeights
{
    /// <summary>A 1-D tensor on <paramref name="device"/>: kept as stored, or float32 values that train.</summary>
    public static Tensor Vector(ITensorStore store, string name, int length, Device device)
    {
        var shape = Shape(store, name);
        if (shape.Length != 1 || shape[0] != length)
        {
            throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(shape)}; [{length}] was expected.");
        }

        return StoredWeights.Parameter(store, name, [length], device);
    }

    /// <summary>
    /// A 2-D tensor [rows, columns] (an embedding table, a position table): kept as stored, or float32 values that train
    /// (a fixed table, <paramref name="trained"/> false, without gradient).
    /// </summary>
    public static Tensor Table(ITensorStore store, string name, int rows, int columns, Device device, bool trained = true)
    {
        var shape = Shape(store, name);
        if (shape.Length != 2 || shape[0] != rows || shape[1] != columns)
        {
            throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(shape)}; [{rows}, {columns}] was expected.");
        }

        return trained || StoredWeights.KeptAsStored(store, name) ? StoredWeights.Parameter(store, name, [rows, columns], device)
            : Tensor.Persistent(store.Read(name), [rows, columns], device, requiresGrad: false);
    }

    /// <summary>A layer normalization from <c>{name}.weight</c> and <c>{name}.bias</c> (recorded in <paramref name="layout"/>).</summary>
    public static LayerNorm Norm(ITensorStore store, string name, int features, float epsilon, Device device, WhisperLayout? layout = null)
    {
        var norm = LayerNorm.FromWeights(Vector(store, name + ".weight", features, device), Vector(store, name + ".bias", features, device), epsilon);
        layout?.Add(name, norm);
        return norm;
    }

    /// <summary>A projection from <c>{name}.weight</c> [out, in] (and <c>{name}.bias</c> when stored), checked to be [inputs, outputs].</summary>
    public static Linear Projection(ITensorStore store, string name, int inputs, int outputs, Device device, WhisperLayout? layout = null)
    {
        var shape = Shape(store, name + ".weight");
        if (shape.Length != 2 || shape[0] != outputs || shape[1] != inputs)
        {
            throw new InvalidDataException($"The checkpoint's '{name}.weight' is {Tensor.FormatShape(shape)}; [{outputs}, {inputs}] was expected.");
        }

        var linear = StoredWeights.Linear(store, name, device);              // a weight of a type of its own kept as stored
        layout?.Add(name, linear);
        return linear;
    }

    /// <summary>
    /// The query, key and value projections of <paramref name="prefix"/> (<c>q_proj</c>, <c>k_proj</c>, <c>v_proj</c>) side
    /// by side as one layer [dim → 3 · dim] for <see cref="MultiHeadAttention.FromWeights"/>
    /// (<see cref="StoredWeights.FusedProjection"/>: weights of a type of their own kept as stored, their rows one after
    /// another; a key projection without a bias gets zeros).
    /// </summary>
    public static Linear PackedQkv(ITensorStore store, string prefix, int dim, Device device, WhisperLayout? layout = null)
    {
        Span<bool> stored = stackalloc bool[3];
        string[] parts = ["q_proj", "k_proj", "v_proj"];
        bool anyBias = false;
        for (int p = 0; p < 3; p++)
        {
            string name = prefix + parts[p] + ".weight";
            var shape = Shape(store, name);
            if (shape.Length != 2 || shape[0] != dim || shape[1] != dim)
            {
                throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(shape)}; [{dim}, {dim}] was expected.");
            }

            anyBias |= stored[p] = store.Contains(prefix + parts[p] + ".bias");
        }

        var linear = StoredWeights.FusedProjection(store, [.. parts.Select(p => prefix + p)], dim, dim, anyBias, device, zeroMissingBiases: true);
        layout?.AddPacked(prefix, linear, dim, stored);
        return linear;
    }

    /// <summary>The feed-forward activation named by the configuration.</summary>
    public static Module Activation(string name) => name switch
    {
        "gelu" => new ExactGELU(),
        "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => new GELU(),
        "relu" => new ReLU(),
        _ => throw new NotSupportedException($"The activation '{name}' is not one this family runs (gelu, gelu_new, gelu_pytorch_tanh, relu)."),
    };

    private static int[] Shape(ITensorStore store, string name) =>
        store.Contains(name) ? store.ShapeOf(name) : throw new InvalidDataException($"The checkpoint has no tensor '{name}'.");
}
