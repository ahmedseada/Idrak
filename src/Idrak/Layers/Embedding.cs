// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Maps integer token ids to learned vectors: [..., ] ids → [..., dim]. Ids are stored as floats
/// (exact up to 16,777,216) and must lie in [0, vocabulary). On the CPU an invalid id throws; on CUDA, Vulkan and HIP
/// it is clamped to the valid range, so validate ids when loading data.
/// </summary>
public sealed class Embedding : Module, INamedWeights, IStoredWeights, IOffloadableLayer, Idrak.Onnx.Abstractions.IOnnxExportable, Idrak.Layers.Abstractions.IDescribedLayer
{
    /// <inheritdoc />
    System.Text.Json.Nodes.JsonObject Idrak.Layers.Abstractions.IDescribedLayer.Describe() => LayerDescriptions.DescribeEmbedding(this);

    /// <inheritdoc />
    Idrak.Onnx.Abstractions.OnnxValue Idrak.Onnx.Abstractions.IOnnxExportable.ExportOnnx(Idrak.Onnx.Abstractions.OnnxGraph graph, Idrak.Onnx.Abstractions.OnnxValue input,
        IReadOnlyList<int> outputShape) => Idrak.Onnx.OnnxLayerExports.Embedding(graph, this, input, outputShape);

    /// <summary>Creates a table of <paramref name="vocabulary"/> vectors of size <paramref name="dim"/>, initialized N(0, 1).</summary>
    public Embedding(int vocabulary, int dim, Device? device = null, Random? random = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabulary);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        Vocabulary = vocabulary;
        Dim = dim;
        random ??= Random.Shared;
        var values = new float[vocabulary * dim];
        for (int i = 0; i < values.Length; i++)
        {
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            values[i] = (float)(Math.Sqrt(-2 * PortableMath.Log(u1)) * PortableMath.Cos(2 * Math.PI * u2));
        }

        Weight = CreateParameter(values, [vocabulary, dim], device ?? Device.Default);
    }

    private Embedding(Tensor weight)
    {
        Vocabulary = weight.Shape[0];
        Dim = weight.Shape[1];
        Weight = weight;
    }

    /// <summary>
    /// A lookup table around existing weights [vocabulary, dim]: float32, or a table of another type as its checkpoint
    /// stores it (<see cref="Tensor.Stored(IElementType, ReadOnlySpan{byte}, ReadOnlySpan{int}, Device?)"/>, never widened; each
    /// row looked up read through its type, for inference). The layer takes ownership.
    /// </summary>
    public static Embedding FromWeights(Tensor weight) =>
        weight.Rank == 2 ? new Embedding(weight) : throw new ArgumentException($"Embedding weights must be [vocabulary, dim], got {Tensor.FormatShape(weight.Shape)}.");

    /// <summary>Number of distinct ids.</summary>
    public int Vocabulary { get; }

    /// <summary>Vector size.</summary>
    public int Dim { get; }

    /// <summary>The [vocabulary, dim] table.</summary>
    public Tensor Weight
    {
        get => _weight!;
        private set => _weight = value;
    }

    private Tensor? _weight;

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Stored ? StoredLookup(input) : Weight.EmbeddingLookup(input);

    // Whether the table is stored in a type of its own.
    private bool Stored => _weight is { } w && w.Storage.Typed && w.Type.Native != NativeKind.Float32;

    // The rows of a table stored in its own type (each row whole groups of the type's blocks). Where the table's device reads
    // the type (Backend.Reads), looked up there (Backend.Gather of a typed table: each id's row read through its type from
    // its stored bytes, never a wider copy of the table, nothing read back to the host, so a decoding step that looks its
    // token up records as a graph); elsewhere each id's row alone is read to the host and through its type there.
    private Tensor StoredLookup(Tensor input)
    {
        var table = Weight;
        var type = table.Type;
        long rowBytes = type.ByteCount(Dim);
        if (type.ByteCount(2L * Dim) != 2 * rowBytes)
        {
            throw new NotSupportedException($"{this}: a row of {Dim} values of {type.Name} is not whole groups; its rows are not read one by one.");
        }

        if (table.Backend.Reads(type.Description))
        {
            return table.EmbeddingLookup(input);
        }

        if (rowBytes % sizeof(float) != 0)
        {
            throw new NotSupportedException($"{this}: a row of {Dim} values of {type.Name} is not whole words; its rows are not read one by one on the host.");
        }

        int words = (int)(rowBytes / sizeof(float));
        var ids = input.ToArray();
        var values = new float[ids.Length * Dim];
        var row = new float[words];
        for (int i = 0; i < ids.Length; i++)
        {
            int id = (int)ids[i];
            if (id < 0 || id >= Vocabulary || id != ids[i])
            {
                throw new ArgumentOutOfRangeException(nameof(input), $"Id {ids[i]} (element {i}) is not one of the {Vocabulary} rows.");
            }

            table.Backend.DownloadRange(table.Storage, id * words, row);
            type.Read(System.Runtime.InteropServices.MemoryMarshal.AsBytes(row.AsSpan()), values.AsSpan(i * Dim, Dim));
        }

        return Tensor.From(values, [.. input.Shape, Dim], table.Device);
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => _weight is null || Stored ? [] : [_weight];

    /// <inheritdoc />
    /// <remarks>A table stored in its own type, which takes no gradient.</remarks>
    public override IEnumerable<Tensor> Buffers() => Stored ? [_weight!] : [];

    // The layer's parameter slots (PipelineStage.Slots): its table in one slot whether kept as stored or as values.
    internal IEnumerable<Tensor> ParameterSlots() => _weight is null ? [] : [_weight];

    internal Device Device => Weight.Device;

    // The table's values [vocabulary, dim] on the host.
    internal float[] WeightValues() => Weight.ToArray();

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        if (_weight is { } table && table.Storage.Typed && table.Type.Native == NativeKind.Float32 && !device.Backend.StoredFloat32 && table.Device != device)
        {
            // A float32 table kept as stored (a CPU load's, a deferred build's) going to a device whose products read no
            // float32 rows (Backend.StoredFloat32 false): plain float32 values there, as a direct load onto that device makes
            // it; inside DeferredTensors.StayDeferred still unread, read on its first restore.
            // A move never changes what trains: values made only so the device can compute take no gradient (a trainer
            // turns it on, TrainStored), and a table that took gradients keeps taking them (a float32 table read as stored
            // and trained, as a pipeline stage moves it to its device: every stage holding it sums its gradient).
            bool trained = table.RequiresGrad;
            _weight = DeferredTensors.TryMoveAsValues(table, device, transposed: false, requiresGrad: trained)
                ?? Tensor.Persistent(table.ToArray(), [.. table.Shape], device, requiresGrad: trained);
            _computeTable = !trained;
            table.Dispose();
            return;
        }

        _weight = _weight is null ? null : MoveTensor(_weight, device);
    }

    /// <inheritdoc />
    /// <remarks>"weight", the [vocabulary, dim] table.</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("weight", Weight)];

    // The table replaced by `table` ([vocabulary, dim] of its type), the earlier one released: a weights file's table of
    // another type read into the layer (ModuleFiles).
    internal void HoldStored(Tensor table)
    {
        if (table.Rank != 2 || table.Shape[0] != Vocabulary || table.Shape[1] != Dim)
        {
            throw new ArgumentException($"A table of {this} is [{Vocabulary}, {Dim}], not {Tensor.FormatShape(table.Shape)}.", nameof(table));
        }

        var old = _weight;
        _weight = table;
        old?.Dispose();
    }

    // Whether the table is float32 values made only so its device can compute (a float32 table kept as stored where the
    // device's products read no float32 rows): it takes no gradient until a trainer makes it (TrainStored).
    private bool _computeTable;

    /// <summary>Whether the table is float32 values made only so its device can compute, untrainable until a trainer converts it.</summary>
    internal bool ComputeTable => _computeTable;

    // The table marked float32 values made only so its device can compute, taking no gradient (a direct load onto a device
    // whose products read no float32 rows).
    internal Embedding AsComputeTable()
    {
        if (_weight is { } table)
        {
            table.RequiresGrad = false;
            _computeTable = true;
        }

        return this;
    }

    /// <inheritdoc />
    bool IStoredWeights.HoldsStored => Stored || _computeTable;

    /// <inheritdoc />
    /// <remarks>The table's float32 master [vocabulary, dim] from its stored values.</remarks>
    void IStoredWeights.TrainStored()
    {
        if (_computeTable && _weight is { } values)
        {
            values.RequiresGrad = true;                                    // trained now: the table takes gradients
            _computeTable = false;
            return;
        }

        if (Stored && _weight is { } table)
        {
            _weight = Tensor.Persistent(table.ToArray(), [.. table.Shape], table.Device, requiresGrad: true);
            table.Dispose();
        }
    }

    /// <inheritdoc />
    /// <remarks>None: a lookup reads only the rows it needs, which system memory serves without copying the whole table.</remarks>
    IEnumerable<Tensor> IOffloadableLayer.StagedParameters() => [];

    /// <inheritdoc />
    IEnumerable<Tensor> IOffloadableLayer.StagedBuffers() => [];

    /// <inheritdoc />
    public override string ToString() => $"Embedding({Vocabulary} -> {Dim})";
}
