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
        int rows = shape.Length == 0 ? 1 : shape[0];
        if (gains.Length != rows)
        {
            throw new InvalidDataException($"A weight norm's gains hold {gains.Length} values for {rows} filters.");
        }

        var folded = directions.ToArray();
        FoldWeightNorm(gains, folded);
        return folded;
    }

    /// <summary>
    /// <see cref="FoldWeightNorm(ReadOnlySpan{float}, ReadOnlySpan{float}, ReadOnlySpan{int})"/> in place: the directions of
    /// as many rows as there are <paramref name="gains"/> become those rows' folded weights. A row needs no other, so a large
    /// weight is folded a piece of rows at a time as it is read.
    /// </summary>
    /// <param name="gains">The rows' gains.</param>
    /// <param name="directions">The rows' directions, replaced by the weights.</param>
    public static unsafe void FoldWeightNorm(ReadOnlySpan<float> gains, Span<float> directions)
    {
        int rows = gains.Length, columns = rows == 0 ? 0 : directions.Length / rows;
        if (rows * columns != directions.Length)
        {
            throw new InvalidDataException($"A weight norm's gains hold {rows} values for {directions.Length} directions.");
        }

        if (columns == 0)
        {
            return;
        }

        fixed (float* pinnedGains = gains, pinnedRows = directions)
        {
            nint by = (nint)pinnedGains, at = (nint)pinnedRows;
            HostParallel.For(rows, Math.Max(1, (1 << 16) / columns), (first, last) =>
            {
                for (int o = first; o < last; o++)
                {
                    var row = new Span<float>((float*)at + (long)o * columns, columns);
                    double norm = 0;
                    foreach (float v in row)
                    {
                        norm += (double)v * v;
                    }

                    double scale = ((float*)by)[o] / Math.Sqrt(norm);
                    foreach (ref float v in row)
                    {
                        v = (float)(v * scale);
                    }
                }
            });
        }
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
        var weight = Load(store, name + ".weight", device, [shape[0], shape[1] * shape[2] * shape[3]], requiresGrad: true);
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
            // A bfloat16 tensor kept as bfloat16 is copied as its stored bits, transposed as such: the weights its float32
            // copy would round to, without that copy (IBFloat16TensorStore). A device with memory of its own is given it a
            // piece of outputs at a time.
            string weight = name + ".weight";
            bool bfloat16 = KeepsBFloat16(store, weights, weight);
            if (bfloat16 && store is IBFloat16TensorStore bits16 && store.FormatOf(weight) == WeightFormat.BFloat16
                && ((device.Type == DeviceType.Cpu ? null : BFloat16Weight.FromStoredRows(shape[0], shape[1], device, (first, count, bits) => bits16.ReadBFloat16Rows(weight, first, count, bits), transposed: true))
                    ?? BFloat16Weight.FromBits(shape[1], shape[0], device, (Span<ushort> bits, int stride) => bits16.ReadBFloat16(weight, transposed: true, bits, stride))) is { } stored)
            {
                return Layers.Linear.FromBFloat16(stored, bias);
            }

            var kept = bfloat16 ? WeightFormat.BFloat16 : Kept(store, weights, weight);
            return kept == WeightFormat.Float32
                ? Layers.Linear.FromWeights(Load(store, weight, device, transposed: true, requiresGrad: true), bias)
                : Joined(store, [weight], shape[1], bias, kept, device);
        }
        catch
        {
            bias?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The tensor <paramref name="name"/> of <paramref name="store"/> as float32 on <paramref name="device"/>, never held a
    /// second time in host memory: read into place where the device's memory is the host's, else a piece of rows at a time
    /// (<see cref="ComputeResources.WeightPieceBytes"/>), each put in its place on the device, which turns those of a
    /// transposed one. A store that reads a tensor whole only gives its array.
    /// </summary>
    /// <param name="store">The checkpoint.</param>
    /// <param name="name">The tensor's name in it.</param>
    /// <param name="device">Where the tensor is made (null: the default device).</param>
    /// <param name="shape">The shape it is given, of as many values (null: the stored one, or its reverse when transposed).</param>
    /// <param name="transposed">Whether a matrix is read transposed, [columns, rows].</param>
    /// <param name="requiresGrad">Whether it takes gradients.</param>
    /// <exception cref="InvalidDataException">The store has no such tensor, or it has another number of values.</exception>
    public static Tensor Load(ITensorStore store, string name, Device? device = null, IReadOnlyList<int>? shape = null, bool transposed = false, bool requiresGrad = false)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        if (!store.Contains(name))
        {
            throw new InvalidDataException($"The checkpoint has no tensor '{name}'.");
        }

        var stored = store.ShapeOf(name);
        if (transposed && stored.Length != 2)
        {
            throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(stored)}: only a matrix is read transposed.");
        }

        int[] made = shape is not null ? [.. shape] : transposed ? [stored[1], stored[0]] : stored;
        if (made.Aggregate(1L, (n, d) => n * d) != stored.Aggregate(1L, (n, d) => n * d))
        {
            throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(stored)}; its values do not fill {Tensor.FormatShape(made)}.");
        }

        return Filled(made, device ?? Device.Default, requiresGrad, transposed ? stored[1] : stored.Length == 0 ? 1 : stored[0],
            values =>
            {
                store.ReadInto(name, transposed, values);
                return true;
            },
            (columns, first, count, values) => stored.Length > 0 && store.ReadRows(name, transposed != columns, first, count, values),
            () => transposed ? store.ReadTransposed(name) : store.Read(name),
            tensor => !transposed && ByParts(store, name, stored, tensor));
    }

    // A tensor whose rows are not one stretch of the file each (a permuted view), by the dimension whose parts are.
    private static bool ByParts(ITensorStore store, string name, int[] stored, Tensor tensor)
    {
        int before = 1;
        for (int d = 0; d < stored.Length; before *= stored[d], d++)
        {
            int axis = d;
            if (d > 0 && stored[d] > 1 && MatrixPieces.FillAlong(tensor, before, stored[d], (first, count, values) => store.ReadPart(name, axis, first, count, values)))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// A weight-normed weight folded as it is read (<see cref="FoldWeightNorm(ReadOnlySpan{float}, Span{float})"/>), on
    /// <paramref name="device"/>: into place in host memory, else a piece of rows at a time, as <see cref="Load"/> reads one.
    /// </summary>
    /// <param name="store">The checkpoint.</param>
    /// <param name="gains">The gains' name (<see cref="WeightNormNames"/>), one per row of the directions' first dimension.</param>
    /// <param name="directions">The directions' name.</param>
    /// <param name="device">Where the weight is made (null: the default device).</param>
    /// <param name="shape">The shape it is given, of as many values (null: the directions').</param>
    /// <exception cref="InvalidDataException">The gains do not count the rows.</exception>
    public static Tensor LoadFolded(ITensorStore store, string gains, string directions, Device? device = null, IReadOnlyList<int>? shape = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(gains);
        ArgumentNullException.ThrowIfNull(directions);
        var stored = store.ShapeOf(directions);
        int rows = stored.Length == 0 ? 1 : stored[0];
        var by = store.Read(gains);
        if (by.Length != rows)
        {
            throw new InvalidDataException($"The weight norm '{gains}' holds {by.Length} values for the {rows} filters of '{directions}'.");
        }

        bool Whole(Span<float> values)
        {
            store.ReadInto(directions, transposed: false, values);
            FoldWeightNorm(by, values);
            return true;
        }

        return Filled(shape is null ? stored : [.. shape], device ?? Device.Default, requiresGrad: false, rows, Whole, (columns, first, count, values) =>
        {
            if (columns || stored.Length == 0 || !store.ReadRows(directions, first, count, values))
            {
                return false;
            }

            FoldWeightNorm(by.AsSpan(first, count), values);
            return true;
        }, () =>
        {
            var values = new float[stored.Aggregate(1, (n, d) => checked(n * d))];
            Whole(values);
            return values;
        });
    }

    /// <summary>
    /// A <see cref="Layers.Linear"/> layer y = x · W (+ b) whose weight is <paramref name="names"/> side by side, matrices the
    /// checkpoint stores [outputs, <paramref name="inputs"/>] each (an attention's query, key and value projections as the one
    /// [dim, 3 · dim] it multiplies): read a piece of outputs at a time straight into the joined weight, so neither it nor any
    /// of them is held in host memory besides. Kept in <paramref name="kept"/> as
    /// <see cref="Linear(float[], int, int, Tensor?, WeightFormat, Device)"/> keeps it.
    /// </summary>
    /// <param name="store">The checkpoint.</param>
    /// <param name="names">The stored matrices, in the order of the joined outputs.</param>
    /// <param name="inputs">Input features of each.</param>
    /// <param name="bias">The bias of all their outputs, or null; the layer takes ownership.</param>
    /// <param name="kept">The precision the weight is kept in (<see cref="Kept"/>).</param>
    /// <param name="device">Where the layer lives.</param>
    /// <exception cref="InvalidDataException">One is missing, or is no matrix of <paramref name="inputs"/> inputs.</exception>
    public static Linear Joined(ITensorStore store, IReadOnlyList<string> names, int inputs, Tensor? bias, WeightFormat kept, Device device) =>
        Joined(store, names, inputs, device, (outputs, read, whole) => kept switch
        {
            WeightFormat.Float32 => Layers.Linear.FromWeights(Filled([inputs, outputs], device, requiresGrad: true, inputs, null,
                (columns, first, count, values) => columns && read(first, count, values), whole), bias),
            WeightFormat.BFloat16 when BFloat16Weight.FromRows(outputs, inputs, device, new(read), transposed: true) is { } bits => Layers.Linear.FromBFloat16(bits, bias),
            WeightFormat.Float16 when Float16Weight.FromRows(outputs, inputs, device, new(read), transposed: true) is { } halves => Layers.Linear.FromPacked(halves, bias),
            _ => Linear(whole(), inputs, outputs, bias, kept, device),
        });

    /// <summary>
    /// <see cref="Joined(ITensorStore, IReadOnlyList{string}, int, Tensor?, WeightFormat, Device)"/> packed as
    /// <paramref name="format"/> packs (<c>PackedWeightFormats.Get("int4")</c>, or a format of one's own), from blocks of outputs
    /// where the format packs those (<see cref="IPackedFormat.CreateByColumns"/>: every built-in one).
    /// </summary>
    /// <param name="store">The checkpoint.</param>
    /// <param name="names">The stored matrices, in the order of the joined outputs.</param>
    /// <param name="inputs">Input features of each.</param>
    /// <param name="bias">The bias of all their outputs, or null; the layer takes ownership.</param>
    /// <param name="format">The packed format.</param>
    /// <param name="device">Where the layer lives.</param>
    /// <exception cref="InvalidDataException">One is missing, or is no matrix of <paramref name="inputs"/> inputs.</exception>
    public static Linear Joined(ITensorStore store, IReadOnlyList<string> names, int inputs, Tensor? bias, IPackedFormat format, Device device)
    {
        ArgumentNullException.ThrowIfNull(format);
        return Joined(store, names, inputs, device, (outputs, read, whole) =>
            Layers.Linear.FromPacked(PackedWeightFormats.Pack(format, inputs, outputs, device, (first, count, values) => read(first, count, values), whole), bias));
    }

    // The joined layer `make` makes of its outputs' count, what reads a block of them and what reads them all [inputs, outputs].
    private static Linear Joined(ITensorStore store, IReadOnlyList<string> names, int inputs, Device device, Func<int, PartReader, Func<float[]>, Linear> make)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(names);
        ArgumentNullException.ThrowIfNull(device);
        var starts = new int[names.Count + 1];                              // where each one's outputs begin
        for (int i = 0; i < names.Count; i++)
        {
            var shape = ShapeOf(store, names[i], 2);
            starts[i + 1] = shape[1] == inputs ? checked(starts[i] + shape[0])
                : throw new InvalidDataException($"The checkpoint's '{names[i]}' is {Tensor.FormatShape(shape)}; {inputs} inputs were expected.");
        }

        int outputs = starts[^1];

        // Joined outputs [first, first + count), each one's inputs after another, from the matrices they lie in: one the store
        // does not give by rows is held whole while its own are taken, and no other with it.
        (int Matrix, float[] Rows) held = (-1, []);
        bool Outputs(int first, int count, Span<float> values)
        {
            for (int i = 0; i < names.Count; i++)
            {
                int from = Math.Max(first, starts[i]), to = Math.Min(first + count, starts[i + 1]);
                if (from >= to)
                {
                    continue;
                }

                var rows = values.Slice((from - first) * inputs, (to - from) * inputs);
                if (held.Matrix != i && !store.ReadRows(names[i], from - starts[i], to - from, rows))
                {
                    held = (-1, []);
                    held = (i, store.Read(names[i]));
                }

                if (held.Matrix == i)
                {
                    held.Rows.AsSpan((from - starts[i]) * inputs, rows.Length).CopyTo(rows);
                }
            }

            return true;
        }

        // From a store that reads a tensor whole only.
        float[] Whole()
        {
            var rows = new float[checked(outputs * inputs)];
            for (int i = 0; i < names.Count; i++)
            {
                store.ReadInto(names[i], transposed: false, rows.AsSpan(starts[i] * inputs, (starts[i + 1] - starts[i]) * inputs));
            }

            return HostParallel.Transpose(rows, outputs, inputs);
        }

        return make(outputs, Outputs, Whole);
    }

    // A float32 tensor no scope captures, taken as a matrix of `rows` rows: its values read straight into its memory by
    // `readInto` where that is host memory, else (or when `readInto` gives false) a piece at a time by `pieces`, so they are
    // never held twice, or by `parts`, which fills the tensor another way; only a source that gives none goes through the array
    // of `read`.
    internal static Tensor Filled(int[] shape, Device device, bool requiresGrad, int rows, Func<Span<float>, bool>? readInto, MatrixPieceReader pieces, Func<float[]> read,
        Func<Tensor, bool>? parts = null)
    {
        var tensor = Tensor.Empty(shape, device, track: false);
        try
        {
            bool placed = readInto is not null && tensor.Storage is IHostStorage host && !tensor.Storage.Evicted && readInto(host.HostMemory[..tensor.Size]);
            if (!placed && !MatrixPieces.Fill(tensor, rows, pieces) && parts?.Invoke(tensor) != true)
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
