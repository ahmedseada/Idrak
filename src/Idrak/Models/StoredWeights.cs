// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// Building layers from a checkpoint's tensors (family-neutral: any encoder a vision family builds from an
/// <see cref="ITensorStore"/>). A tensor stored in a type of its own (a bfloat16 or float16 checkpoint's) is kept as
/// stored (<see cref="KeptAsStored"/>), never widened: a linear layer's weight [out, in] as its product of stored weights
/// reads it, a bias, a convolution's filters and a norm's gain and shift read through their type where the operations use
/// them; a float32 tensor becomes float32 values that train. A store read for training (<see cref="ForTraining"/>) gives
/// every tensor as its float32 master copy, so its layers train.
/// </summary>
public static class StoredWeights
{
    /// <summary>
    /// <paramref name="store"/> read for training: every tensor as its float32 master copy (<see cref="ITensorStore.Read"/>,
    /// the values an optimizer updates), its type reported as float32, so every layer built from it is float32 values that
    /// train (a stored value takes no gradient). The store is read through, not owned: dispose it as before.
    /// </summary>
    public static ITensorStore ForTraining(ITensorStore store)
    {
        ArgumentNullException.ThrowIfNull(store);
        return store is MasterCopies ? store : new MasterCopies(store);
    }

    /// <summary>
    /// Whether the tensor <paramref name="name"/> is kept as its checkpoint stores it: a type of its own (not float32, the
    /// device's own, which is read as values), never widened. A store read for training (<see cref="ForTraining"/>) keeps none.
    /// </summary>
    /// <exception cref="InvalidDataException">The store has no such tensor.</exception>
    public static bool KeptAsStored(ITensorStore store, string name)
    {
        ArgumentNullException.ThrowIfNull(store);
        return (store.Contains(name) ? store.TypeOf(name) : throw new InvalidDataException($"The checkpoint has no tensor '{name}'.")).Native != NativeKind.Float32;
    }

    /// <summary>
    /// The tensor <paramref name="name"/> as a layer holds it, its values in their stored order laid out as
    /// <paramref name="shape"/> (a class embedding stored [dim] held as [1, 1, dim]): kept as stored (its bytes as they
    /// lie, of its type: a tensor no gradient reaches) when <see cref="KeptAsStored"/>, else its float32 values in a
    /// tensor that trains.
    /// </summary>
    /// <exception cref="InvalidDataException">The tensor is missing or does not hold <paramref name="shape"/>'s values.</exception>
    /// <exception cref="NotSupportedException">The store's format added an offset to its values, which a stored tensor cannot carry.</exception>
    public static Tensor Parameter(ITensorStore store, string name, int[] shape, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(shape);
        var stored = store.Contains(name) ? store.ShapeOf(name) : throw new InvalidDataException($"The checkpoint has no tensor '{name}'.");
        static long Count(int[] dims)
        {
            long n = 1;
            foreach (int d in dims)
            {
                n *= d;
            }

            return n;
        }

        if (Count(stored) != Count(shape))
        {
            throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(stored)}; {Tensor.FormatShape(shape)} was expected.");
        }

        return KeptAsStored(store, name) ? Stored(store, name, shape, device ?? Device.Default) : Tensor.Persistent(store.Read(name), shape, device, requiresGrad: true);
    }

    /// <summary>
    /// Whether <paramref name="module"/> holds any value as its checkpoint stores it (a linear layer's stored weight, or a
    /// tensor of a type of its own): such values take no gradient and cannot be set from trained ones.
    /// </summary>
    public static bool HoldsStored(Module module)
    {
        ArgumentNullException.ThrowIfNull(module);
        foreach (var layer in module.Descendants().Prepend(module))
        {
            if (layer is Linear { Stored: not null } or Linear { ComputeMaster: true } or Embedding { ComputeTable: true })
            {
                return true;                                               // (a master made only so the device can compute: untrained as stored)
            }
        }

        foreach (var tensor in module.Parameters())
        {
            if (tensor.Type.Native != NativeKind.Float32)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// One layer [<paramref name="inputs"/> → parts · <paramref name="outputs"/>] from the projections
    /// <paramref name="names"/> (PyTorch's <c>{name}.weight</c> [outputs, inputs] each, and <c>{name}.bias</c> [outputs] when
    /// <paramref name="bias"/>), side by side in order (q, k and v as attention reads them): weights of a type of their own
    /// kept as stored, their rows one after another ([parts · outputs, inputs], the same type for all); float32 ones read
    /// into the layer's values that train. Biases likewise: float32 values, or stored ones of a type holding one value a unit.
    /// With <paramref name="zeroMissingBiases"/>, a part whose checkpoint stores no bias (Whisper's key projection) gives
    /// zeros in its place, written in the type the other parts' biases are stored in; without it (the default) every part
    /// needs its bias.
    /// </summary>
    /// <exception cref="InvalidDataException">A tensor is missing or of another shape.</exception>
    /// <exception cref="NotSupportedException">The projections mix float32 and stored weights or stored types, or a stored bias's type packs values in blocks.</exception>
    public static Linear FusedProjection(ITensorStore store, IReadOnlyList<string> names, int inputs, int outputs, bool bias, Device? device = null, bool zeroMissingBiases = false)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(names);
        device ??= Device.Default;
        int parts = names.Count;
        foreach (string name in names)
        {
            var shape = store.Contains(name + ".weight") ? store.ShapeOf(name + ".weight") : throw new InvalidDataException($"The checkpoint has no tensor '{name}.weight'.");
            bool hasBias = store.Contains(name + ".bias");
            if (!shape.AsSpan().SequenceEqual([outputs, inputs])
                || bias && (hasBias ? !store.ShapeOf(name + ".bias").AsSpan().SequenceEqual([outputs]) : !zeroMissingBiases))
            {
                throw new InvalidDataException($"'{name}': the weight is {Tensor.FormatShape(shape)}{(bias ? " with a bias" : "")}; [{outputs}, {inputs}]{(bias ? $" and [{outputs}]" : "")} were expected.");
            }
        }

        Tensor? fusedBias = bias ? Fused(store, names, ".bias", outputs, [parts * outputs], device, zeroMissingBiases) : null;
        try
        {
            if (Kept(store, names, ".weight") is { } type)
            {
                var rows = new byte[type.ByteCount((long)parts * outputs * inputs)];
                long at = 0;
                foreach (string name in names)
                {
                    var stored = store.ReadStored(name + ".weight");
                    stored.CopyTo(rows, at);
                    at += stored.Length;
                }

                return Layers.Linear.FromStored(Tensor.Stored(type, rows, [parts * outputs, inputs], device), fusedBias);
            }

            // Float32: [inputs, parts · outputs], each part's [in, out] values side by side in every row.
            var weight = new float[inputs * parts * outputs];
            for (int part = 0; part < parts; part++)
            {
                var values = store.ReadTransposed(names[part] + ".weight");
                for (int row = 0; row < inputs; row++)
                {
                    Array.Copy(values, row * outputs, weight, row * parts * outputs + part * outputs, outputs);
                }
            }

            return Layers.Linear.FromWeights(Tensor.Persistent(weight, [inputs, parts * outputs], device, requiresGrad: true), fusedBias);
        }
        catch
        {
            fusedBias?.Dispose();
            throw;
        }
    }

    // The one stored type the tensors `names` + `suffix` share, null when every one is float32; refused when they mix. With
    // `skipMissing`, names the store lacks are left out (zeros take their place).
    private static IElementType? Kept(ITensorStore store, IReadOnlyList<string> names, string suffix, bool skipMissing = false)
    {
        IElementType? kept = null;
        int stored = 0, present = 0;
        foreach (string name in names)
        {
            if (skipMissing && !store.Contains(name + suffix))
            {
                continue;
            }

            present++;
            if (KeptAsStored(store, name + suffix))
            {
                var type = store.TypeOf(name + suffix);
                if (kept is not null && !Equals(kept.Description, type.Description))
                {
                    throw new NotSupportedException($"'{names[0]}{suffix}' is stored as {kept.Name} and '{name}{suffix}' as {type.Name}: one layer holds one stored type.");
                }

                kept = type;
                stored++;
            }
        }

        return stored == 0 ? null : stored == present ? kept
            : throw new NotSupportedException($"Of {string.Join(", ", names.Select(n => $"'{n}{suffix}'"))}, some are stored as {kept!.Name} and some as float32: one layer holds one type.");
    }

    // The 1-D tensors `names` + `suffix` ([count] each) one after another: float32 values that train, or stored bytes of a
    // type holding one value a unit (whose bytes simply follow each other). With `zeroMissing`, a name the store lacks gives
    // `count` zeros, written in the stored type.
    private static Tensor Fused(ITensorStore store, IReadOnlyList<string> names, string suffix, int count, int[] shape, Device device, bool zeroMissing = false)
    {
        if (Kept(store, names, suffix, zeroMissing) is { } type)
        {
            long partBytes = type.ByteCount(count);
            if (type.Description.UnitValues != 1 || type.ByteCount((long)count * names.Count) != names.Count * partBytes)
            {
                throw new NotSupportedException($"'{names[0]}{suffix}' is stored as {type.Name}, whose values come in blocks: the parts' values cannot follow each other in one tensor.");
            }

            var bytes = new byte[type.ByteCount((long)count * names.Count)];
            long at = 0;
            foreach (string name in names)
            {
                if (zeroMissing && !store.Contains(name + suffix))
                {
                    var zeros = new float[count];
                    type.Write(zeros, bytes.AsSpan(checked((int)at), checked((int)partBytes)));
                    at += partBytes;
                    continue;
                }

                var stored = store.ReadStored(name + suffix);
                stored.CopyTo(bytes, at);
                at += stored.Length;
            }

            return Tensor.Stored(type, bytes, shape, device);
        }

        var values = new float[count * names.Count];                         // a missing part's values stay zeros
        for (int part = 0; part < names.Count; part++)
        {
            if (!zeroMissing || store.Contains(names[part] + suffix))
            {
                store.Read(names[part] + suffix).CopyTo(values, part * count);
            }
        }

        return Tensor.Persistent(values, shape, device, requiresGrad: true);
    }

    /// <summary>
    /// A <see cref="Layers.Linear"/> from a weight <paramref name="name"/> stored [<paramref name="inputs"/>,
    /// <paramref name="outputs"/>] (used as x · W, the transpose of PyTorch's layout): float32 values that train, or, of a
    /// type of its own holding one value a unit, its values kept as stored and laid [outputs, inputs] (their order changed,
    /// never widened).
    /// </summary>
    /// <exception cref="InvalidDataException">The weight is missing or of another shape.</exception>
    /// <exception cref="NotSupportedException">Its stored type packs values in blocks, which cannot be laid out again.</exception>
    public static Linear InputsFirst(ITensorStore store, string name, int inputs, int outputs, Tensor? bias, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        device ??= Device.Default;
        var shape = ShapeOf(store, name, 2);
        if (shape[0] != inputs || shape[1] != outputs)
        {
            throw new InvalidDataException($"The checkpoint's '{name}' is {Tensor.FormatShape(shape)}; [{inputs}, {outputs}] was expected.");
        }

        if (!KeptAsStored(store, name))
        {
            return Linear(store.Read(name), inputs, outputs, bias, device);
        }

        var type = store.TypeOf(name);
        long unit = type.ByteCount(1);
        if (type.Description.UnitValues != 1 || type.ByteCount((long)inputs * outputs) != unit * inputs * outputs || store.AddedOffset(name) != 0f)
        {
            throw new NotSupportedException($"The checkpoint stores '{name}' [{inputs}, {outputs}] as {type.Name}, whose values come in blocks: it cannot be laid out as a layer's [out, in] rows "
                + "without widening it, which a stored value never is.");
        }

        var stored = store.ReadStored(name);
        var rows = new byte[stored.Length];
        int size = (int)unit;
        for (int i = 0; i < inputs; i++)
        {
            for (int o = 0; o < outputs; o++)
            {
                stored.AsSpan((i * outputs + o) * size, size).CopyTo(rows.AsSpan((o * inputs + i) * size, size));
            }
        }

        return Layers.Linear.FromStored(Tensor.Stored(type, rows, [outputs, inputs], device), bias);
    }

    // The tensor's stored bytes, of its type, in a tensor of `shape` (the same values in the same order).
    private static Tensor Stored(ITensorStore store, string name, int[] shape, Device device)
    {
        if (store.AddedOffset(name) != 0f)
        {
            throw new NotSupportedException($"The checkpoint's '{name}' is stored with an offset added to its values ({store.AddedOffset(name)}), which a stored tensor does not carry.");
        }

        return Tensor.Stored(store.TypeOf(name), store.ReadStored(name), shape, device);
    }

    /// <summary>
    /// A <see cref="Layers.Linear"/> layer y = x · W (+ b) from host values W [<paramref name="inputs"/>, <paramref name="outputs"/>]:
    /// float32 weights that train. The bias stays as given.
    /// </summary>
    /// <param name="values">W, row-major [inputs, outputs].</param>
    /// <param name="inputs">Input features.</param>
    /// <param name="outputs">Output features.</param>
    /// <param name="bias">The bias [outputs], or null; the layer takes ownership.</param>
    /// <param name="device">Where the layer lives.</param>
    public static Linear Linear(float[] values, int inputs, int outputs, Tensor? bias, Device device)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(device);
        if (values.Length != inputs * outputs)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{inputs}, {outputs}].", nameof(values));
        }

        return Layers.Linear.FromWeights(Tensor.Persistent(values, [inputs, outputs], device, requiresGrad: true), bias);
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
    /// <see cref="FoldWeightNorm(ReadOnlySpan{float}, ReadOnlySpan{float}, ReadOnlySpan{int})"/> of gains and directions kept as
    /// stored, each value read through its type as the fold uses it (never widened as a whole): the same arithmetic on the
    /// same values, so the same weight.
    /// </summary>
    /// <exception cref="InvalidDataException">The gains do not count the rows.</exception>
    public static float[] FoldWeightNorm(StoredValues gains, StoredValues directions, ReadOnlySpan<int> shape)
    {
        int rows = shape.Length == 0 ? 1 : shape[0], columns = rows == 0 ? 0 : directions.Count / rows;
        if (gains.Count != rows)
        {
            throw new InvalidDataException($"A weight norm's gains hold {gains.Count} values for {rows} filters.");
        }

        var folded = new float[directions.Count];
        for (int o = 0; o < rows; o++)
        {
            double norm = 0;
            int first = o * columns;
            for (int i = 0; i < columns; i++)
            {
                float v = directions[first + i];
                norm += (double)v * v;
            }

            double scale = gains[o] / Math.Sqrt(norm);
            var target = folded.AsSpan(first, columns);
            for (int i = 0; i < columns; i++)
            {
                target[i] = (float)(directions[first + i] * scale);
            }
        }

        return folded;
    }

    /// <summary>
    /// A <see cref="Layers.Conv2d"/> from PyTorch's tensors <c>{name}.weight</c> [out, in / groups, kh, kw] and, when the
    /// checkpoint has it, <c>{name}.bias</c> [out]; the kernel size comes from the weight. The weight is read once, straight
    /// into the layer's [out, in / groups · kh · kw] tensor; filters of a type of their own are kept as stored.
    /// </summary>
    /// <exception cref="InvalidDataException">The weight is missing or not 4-D, or the bias does not match it.</exception>
    public static Conv2d Conv2d(ITensorStore store, string name, (int Height, int Width)? stride = null, (int Height, int Width)? padding = null,
        (int Height, int Width)? dilation = null, int groups = 1, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        var shape = ShapeOf(store, name + ".weight", 4);
        var weight = KeptAsStored(store, name + ".weight") ? Stored(store, name + ".weight", [shape[0], shape[1] * shape[2] * shape[3]], device ?? Device.Default)
            : Tensor.Persistent(store.Read(name + ".weight"), [shape[0], shape[1] * shape[2] * shape[3]], device, requiresGrad: true);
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
    /// <exception cref="NotSupportedException">
    /// One of them is stored in a type of its own: a batch norm holds them as float32 values its kernels read, and a
    /// stored value is never widened (read the store for training, <see cref="ForTraining"/>, to take float32 master copies).
    /// </exception>
    public static BatchNorm BatchNorm(ITensorStore store, string name, float epsilon = 1e-5f, float momentum = 0.1f, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        foreach (string part in (string[])[".weight", ".bias", ".running_mean", ".running_var"])
        {
            if (store.Contains(name + part) && KeptAsStored(store, name + part))
            {
                throw new NotSupportedException($"The checkpoint stores '{name}{part}' as {store.TypeOf(name + part).Name}: a batch norm holds its scale, shift and running "
                    + "statistics as float32 values, and a stored value is never widened (read the checkpoint for training to take float32 master copies).");
            }
        }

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
    /// A <see cref="Layers.Linear"/> from PyTorch's <c>{name}.weight</c> [out, in] and, when the checkpoint has it,
    /// <c>{name}.bias</c> [out]: a weight of a type of its own kept as stored (<see cref="Layers.Linear.FromStored"/>), a
    /// float32 one transposed while it is read into the layer's [in, out] values that train.
    /// </summary>
    /// <exception cref="InvalidDataException">The weight is missing or not 2-D, or the bias does not match it.</exception>
    public static Linear Linear(ITensorStore store, string name, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);
        var shape = ShapeOf(store, name + ".weight", 2);
        device ??= Device.Default;
        var bias = Optional(store, name + ".bias", shape[0], device);
        try
        {
            return KeptAsStored(store, name + ".weight") ? Layers.Linear.FromStored(Stored(store, name + ".weight", shape, device), bias)
                : Linear(store.ReadTransposed(name + ".weight"), shape[1], shape[0], bias, device);
        }
        catch
        {
            bias?.Dispose();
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

    // A [count] tensor the checkpoint may leave out (a bias): kept as stored when of a type of its own, else trainable as the
    // layer's own.
    private static Tensor? Optional(ITensorStore store, string tensor, int count, Device? device) =>
        store.Contains(tensor) ? Parameter(store, tensor, [count], device) : null;

    // A store read for training: every tensor's float32 master copy, its type float32; the rest as the store reads it.
    private sealed class MasterCopies(ITensorStore inner) : ITensorStore
    {
        public IEnumerable<string> Names => inner.Names;

        public bool Contains(string name) => inner.Contains(name);

        public int[] ShapeOf(string name) => inner.ShapeOf(name);

        public float[] Read(string name) => inner.Read(name);

        public IElementType TypeOf(string name) => Idrak.Abstraction.Types.F32.Type;

        public bool SameValues(string first, string second) => inner.SameValues(first, second);

        public float[] ReadTransposed(string name) => inner.ReadTransposed(name);

        public bool ReadRows(string name, int first, int count, Span<float> destination) => inner.ReadRows(name, first, count, destination);

        public string? IdentityOf(string name) => inner.IdentityOf(name);

        public TimeSpan? ReadTime => inner.ReadTime;

        public long? BytesRead => inner.BytesRead;

        public void Dispose()
        {
            // Read through, not owned: the caller disposes the store it gave.
        }
    }
}
