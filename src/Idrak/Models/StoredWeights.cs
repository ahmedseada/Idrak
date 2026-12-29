// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// Building layers from a checkpoint's tensors in the precision they are stored in (family-neutral: any encoder a vision
/// family builds from an <see cref="ITensorStore"/>). A bfloat16 checkpoint's projection weights can stay bfloat16: the
/// values are the same as float32 copies of them, and the products read them into float32 sums, so the layer computes
/// what a float32 layer holding those values computes, in half the memory.
/// </summary>
public static class StoredWeights
{
    /// <summary>
    /// Whether projection weights read from <paramref name="names"/> are kept as bfloat16 under
    /// <paramref name="weights"/>: <see cref="EncoderWeights.BFloat16"/> always, <see cref="EncoderWeights.AsStored"/>
    /// when every one of them is stored as bfloat16 (<see cref="ITensorStore.FormatOf"/>), <see cref="EncoderWeights.Float32"/> never.
    /// </summary>
    /// <param name="store">The checkpoint's tensors.</param>
    /// <param name="weights">What the caller asked for.</param>
    /// <param name="names">The stored tensors the layer's weight is made of (several when they are joined, as q, k and v).</param>
    public static bool KeepsBFloat16(ITensorStore store, EncoderWeights weights, params IEnumerable<string> names)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(names);
        return weights switch
        {
            EncoderWeights.BFloat16 => true,
            EncoderWeights.AsStored => names.All(n => store.FormatOf(n) == WeightFormat.BFloat16),
            _ => false,
        };
    }

    /// <summary>
    /// Whether projection weights read from <paramref name="names"/> are kept as IEEE half precision under
    /// <paramref name="weights"/>: <see cref="EncoderWeights.Float16"/> always, <see cref="EncoderWeights.AsStored"/>
    /// when every one of them is stored as float16, otherwise never.
    /// </summary>
    public static bool KeepsFloat16(ITensorStore store, EncoderWeights weights, params IEnumerable<string> names)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(names);
        return weights switch
        {
            EncoderWeights.Float16 => true,
            EncoderWeights.AsStored => names.All(n => store.FormatOf(n) == WeightFormat.Float16),
            _ => false,
        };
    }

    /// <summary>
    /// The precision projection weights read from <paramref name="names"/> keep under <paramref name="weights"/>:
    /// bfloat16 (<see cref="KeepsBFloat16"/>), float16 (<see cref="KeepsFloat16"/>) or float32.
    /// </summary>
    public static WeightFormat Kept(ITensorStore store, EncoderWeights weights, params IEnumerable<string> names)
    {
        var list = names as IReadOnlyCollection<string> ?? [.. names];
        return KeepsBFloat16(store, weights, list) ? WeightFormat.BFloat16 : KeepsFloat16(store, weights, list) ? WeightFormat.Float16 : WeightFormat.Float32;
    }

    /// <summary>
    /// A <see cref="Layers.Linear"/> layer y = x · W (+ b) from host values W [<paramref name="inputs"/>, <paramref name="outputs"/>]
    /// kept in <paramref name="kept"/>: bfloat16 or float16 weights (fixed; rounded to nearest, exact for the values a
    /// checkpoint of that precision stores), else float32 weights that train. The bias stays as given.
    /// </summary>
    public static Linear Linear(float[] values, int inputs, int outputs, Tensor? bias, WeightFormat kept, Device device)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(device);
        if (values.Length != inputs * outputs)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{inputs}, {outputs}].", nameof(values));
        }

        return kept switch
        {
            WeightFormat.BFloat16 => Layers.Linear.FromBFloat16(BFloat16Weight.FromValues(values, inputs, outputs, device), bias),
            WeightFormat.Float16 => Layers.Linear.FromPacked(Float16Weight.FromValues(values, inputs, outputs, device), bias),
            _ => Layers.Linear.FromWeights(Tensor.Persistent(values, [inputs, outputs], device, requiresGrad: true), bias),
        };
    }

    /// <summary>
    /// A <see cref="Layers.Linear"/> layer y = x · W (+ b) from host values W [<paramref name="inputs"/>, <paramref name="outputs"/>]:
    /// bfloat16 weights (fixed) when <paramref name="bfloat16"/>, else float32 weights that train. The bias stays as given.
    /// </summary>
    /// <param name="values">W, row-major [inputs, outputs].</param>
    /// <param name="inputs">Input features.</param>
    /// <param name="outputs">Output features.</param>
    /// <param name="bias">The bias [outputs], or null; the layer takes ownership.</param>
    /// <param name="bfloat16">Keep W as bfloat16 (rounded to nearest; exact for values a bfloat16 checkpoint stores).</param>
    /// <param name="device">Where the layer lives.</param>
    public static Linear Linear(float[] values, int inputs, int outputs, Tensor? bias, bool bfloat16, Device device)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(device);
        if (values.Length != inputs * outputs)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{inputs}, {outputs}].", nameof(values));
        }

        return bfloat16
            ? Layers.Linear.FromBFloat16(BFloat16Weight.FromValues(values, inputs, outputs, device), bias)
            : Layers.Linear.FromWeights(Tensor.Persistent(values, [inputs, outputs], device, requiresGrad: true), bias);
    }

    /// <summary>
    /// The names of a weight-normed tensor's gains and directions under <paramref name="prefix"/>, in either of PyTorch's
    /// schemes (<c>prefix.parametrizations.weight.original0</c> and <c>original1</c>, or the older <c>prefix.weight_g</c>
    /// and <c>prefix.weight_v</c>), or null when the store holds a plain <c>prefix.weight</c> (or nothing).
    /// </summary>
    public static (string Gains, string Directions)? WeightNormNames(ITensorStore store, string prefix)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (store.Contains(prefix + ".parametrizations.weight.original1"))
        {
            return (prefix + ".parametrizations.weight.original0", prefix + ".parametrizations.weight.original1");
        }

        return store.Contains(prefix + ".weight_v") ? (prefix + ".weight_g", prefix + ".weight_v") : null;
    }

    /// <summary>
    /// The weight w[o] = g[o] · v[o] / ‖v[o]‖ of a weight norm folded on the host (PyTorch's <c>weight_norm</c> with dim 0:
    /// one gain per row of <paramref name="shape"/>'s first dimension, the norm over every other dimension), for a model
    /// that speaks without training the parametrization.
    /// </summary>
    /// <exception cref="InvalidDataException">The gains do not count the rows.</exception>
    public static float[] FoldWeightNorm(ReadOnlySpan<float> gains, ReadOnlySpan<float> directions, ReadOnlySpan<int> shape)
    {
        int rows = shape.Length == 0 ? 1 : shape[0], columns = rows == 0 ? 0 : directions.Length / rows;
        if (gains.Length != rows)
        {
            throw new InvalidDataException($"A weight norm's gains hold {gains.Length} values for {rows} filters.");
        }

        var folded = new float[directions.Length];
        for (int o = 0; o < rows; o++)
        {
            double norm = 0;
            var row = directions.Slice(o * columns, columns);
            for (int i = 0; i < columns; i++)
            {
                norm += (double)row[i] * row[i];
            }

            double scale = gains[o] / Math.Sqrt(norm);
            var target = folded.AsSpan(o * columns, columns);
            for (int i = 0; i < columns; i++)
            {
                target[i] = (float)(row[i] * scale);
            }
        }

        return folded;
    }

    /// <summary>
    /// A <see cref="Layers.Conv2d"/> from PyTorch's tensors <c>{name}.weight</c> [out, in / groups, kh, kw] and, when the
    /// checkpoint has it, <c>{name}.bias</c> [out]; the kernel size comes from the weight. The weight is read once, straight
    /// into the layer's [out, in / groups · kh · kw] tensor (float32: a convolution has no narrower form; a bfloat16
    /// checkpoint's values are kept exactly).
    /// </summary>
    /// <exception cref="InvalidDataException">The weight is missing or not 4-D, or the bias does not match it.</exception>
    public static Conv2d Conv2d(ITensorStore store, string name, (int Height, int Width)? stride = null, (int Height, int Width)? padding = null,
        (int Height, int Width)? dilation = null, int groups = 1, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        var shape = ShapeOf(store, name + ".weight", 4);
        var weight = Tensor.Persistent(store.Read(name + ".weight"), [shape[0], shape[1] * shape[2] * shape[3]], device, requiresGrad: true);
        Tensor? bias = null;
        try
        {
            bias = Optional(store, name + ".bias", shape[0], device);
            return Layers.Conv2d.FromWeights(weight, bias, (shape[2], shape[3]), stride, padding, dilation, groups);
        }
        catch
        {
            weight.Dispose();
            bias?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// A <see cref="Layers.BatchNorm"/> from PyTorch's <c>{name}.weight</c>, <c>.bias</c>, <c>.running_mean</c> and
    /// <c>.running_var</c> (a norm without affine parameters keeps scale 1 and shift 0; <c>num_batches_tracked</c> is not read).
    /// </summary>
    /// <exception cref="InvalidDataException">The running statistics are missing or their sizes disagree.</exception>
    public static BatchNorm BatchNorm(ITensorStore store, string name, float epsilon = 1e-5f, float momentum = 0.1f, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        int channels = ShapeOf(store, name + ".running_mean", 1)[0];
        var norm = new BatchNorm(channels, momentum, epsilon, device);
        try
        {
            norm.RunningMean.Load(Values(store, name + ".running_mean", channels));
            norm.RunningVariance.Load(Values(store, name + ".running_var", channels));
            if (store.Contains(name + ".weight"))
            {
                norm.Gamma.Load(Values(store, name + ".weight", channels));
            }

            if (store.Contains(name + ".bias"))
            {
                norm.Beta.Load(Values(store, name + ".bias", channels));
            }

            return norm;
        }
        catch
        {
            norm.Dispose();
            throw;
        }
    }

    /// <summary>
    /// A <see cref="Layers.Linear"/> from PyTorch's <c>{name}.weight</c> [out, in] (transposed while it is read) and, when
    /// the checkpoint has it, <c>{name}.bias</c> [out]; the weight kept as bfloat16 when <see cref="KeepsBFloat16"/> says so
    /// for <paramref name="weights"/>.
    /// </summary>
    /// <exception cref="InvalidDataException">The weight is missing or not 2-D, or the bias does not match it.</exception>
    public static Linear Linear(ITensorStore store, string name, EncoderWeights weights = EncoderWeights.AsStored, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        var shape = ShapeOf(store, name + ".weight", 2);
        device ??= Device.Default;
        var bias = Optional(store, name + ".bias", shape[0], device);
        try
        {
            // A bfloat16 tensor kept as bfloat16 goes to the device as its stored bits, transposed as such: the weights
            // its float32 copy would round to, without that copy (IBFloat16TensorStore.ReadBFloat16).
            string weight = name + ".weight";
            bool bfloat16 = KeepsBFloat16(store, weights, weight);
            if (bfloat16 && store is IBFloat16TensorStore bits16 && store.FormatOf(weight) == WeightFormat.BFloat16
                && BFloat16Weight.FromBits(shape[1], shape[0], device, (Span<ushort> bits, int stride) => bits16.ReadBFloat16(weight, transposed: true, bits, stride)) is { } stored)
            {
                return Layers.Linear.FromBFloat16(stored, bias);
            }

            var kept = bfloat16 ? WeightFormat.BFloat16 : Kept(store, weights, weight);
            return kept == WeightFormat.Float32
                ? Layers.Linear.FromWeights(Transposed(store, weight, [shape[1], shape[0]], device, requiresGrad: true), bias)
                : Linear(store.ReadTransposed(weight), shape[1], shape[0], bias, kept, device);
        }
        catch
        {
            bias?.Dispose();
            throw;
        }
    }

    // The matrix `name` of the store, transposed, as a float32 tensor of `shape` [columns, rows].
    internal static Tensor Transposed(ITensorStore store, string name, int[] shape, Device device, bool requiresGrad) =>
        Filled(shape, device, requiresGrad, values =>
        {
            store.ReadInto(name, transposed: true, values);
            return true;
        }, () => store.ReadTransposed(name));

    // A float32 tensor no scope captures, its values read straight into its memory by `readInto` where that is host memory
    // (never held twice), else (or when `readInto` gives false) through the array `read` gives.
    internal static Tensor Filled(int[] shape, Device device, bool requiresGrad, Func<Span<float>, bool> readInto, Func<float[]> read)
    {
        var tensor = Tensor.Empty(shape, device, track: false);
        try
        {
            if (tensor.Storage is not IHostStorage host || tensor.Storage.Evicted || !readInto(host.HostMemory[..tensor.Size]))
            {
                var values = read();
                if (values.Length != tensor.Size)
                {
                    throw new ArgumentException($"{values.Length} values cannot fill a tensor of shape {Tensor.FormatShape(shape)} ({tensor.Size} elements).");
                }

                tensor.Load(values);
            }

            tensor.RequiresGrad = requiresGrad;
            return tensor;
        }
        catch
        {
            tensor.Dispose();
            throw;
        }
    }

    // The shape of a tensor a layer needs, of the given rank.
    private static int[] ShapeOf(ITensorStore store, string tensor, int rank)
    {
        if (!store.Contains(tensor))
        {
            throw new InvalidDataException($"The checkpoint has no tensor '{tensor}'.");
        }

        var shape = store.ShapeOf(tensor);
        return shape.Length == rank ? shape
            : throw new InvalidDataException($"The checkpoint's '{tensor}' is {Tensor.FormatShape(shape)}; a {rank}-D tensor was expected.");
    }

    private static float[] Values(ITensorStore store, string tensor, int count)
    {
        var shape = ShapeOf(store, tensor, 1);
        return shape[0] == count ? store.Read(tensor)
            : throw new InvalidDataException($"The checkpoint's '{tensor}' has {shape[0]} values; {count} were expected.");
    }

    // A [count] tensor the checkpoint may leave out (a bias), trainable as the layer's own.
    private static Tensor? Optional(ITensorStore store, string tensor, int count, Device? device) =>
        store.Contains(tensor) ? Tensor.Persistent(Values(store, tensor, count), [count], device, requiresGrad: true) : null;
}
