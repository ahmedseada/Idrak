// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Maps integer token ids to learned vectors: [..., ] ids → [..., dim]. Ids are stored as floats
/// (exact up to 16,777,216) and must lie in [0, vocabulary). On the CPU an invalid id throws; on the GPU
/// it is clamped to the valid range, so validate ids when loading data.
/// </summary>
public sealed class Embedding : Module, INamedWeights, IOffloadableLayer
{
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

    private Embedding(BFloat16Weight packed)
    {
        Vocabulary = packed.Rows;
        Dim = packed.Columns;
        BFloat16 = packed;
    }

    private Embedding(Linear head)
    {
        Vocabulary = head.OutFeatures;
        Dim = head.InFeatures;
        _head = head;
        head.SharedTable = this;
    }

    /// <summary>
    /// A lookup table that reads the columns of a tied output head's bfloat16 weights [dim, vocabulary]: id i is column
    /// i, so the model holds one copy of the table, the head's (a decoder whose embeddings are tied to a packed
    /// bfloat16 head: half the table memory of a separate embedding). The head owns the weights; the table is fixed. When
    /// the head's weights change format (<c>ToFloat32</c>, quantizing), the embedding takes its own bfloat16 copy first,
    /// so its values never change.
    /// </summary>
    /// <exception cref="ArgumentException">The head does not hold bfloat16 weights, or already serves an embedding.</exception>
    public static Embedding FromHead(Linear head)
    {
        ArgumentNullException.ThrowIfNull(head);
        if (head.BFloat16 is null || head.SharedTable is not null)
        {
            throw new ArgumentException($"{head} must hold bfloat16 weights [dim, vocabulary] and serve no other embedding.", nameof(head));
        }

        return new Embedding(head);
    }

    /// <summary>The output head whose bfloat16 weights this table reads (see <see cref="FromHead"/>), else null.</summary>
    public Linear? Head => _head;

    private Linear? _head;

    /// <summary>
    /// A lookup table around existing bfloat16 weights [vocabulary, dim] (half the memory of float32; lossless for tables
    /// stored in bfloat16, as most checkpoints are); the layer takes ownership. The table is fixed (not trained).
    /// </summary>
    public static Embedding FromBFloat16(BFloat16Weight weight) => new(weight);

    /// <summary>A lookup table around existing weights [vocabulary, dim]; the layer takes ownership.</summary>
    public static Embedding FromWeights(Tensor weight) =>
        weight.Rank == 2 ? new Embedding(weight) : throw new ArgumentException($"Embedding weights must be [vocabulary, dim], got {Tensor.FormatShape(weight.Shape)}.");

    /// <summary>Number of distinct ids.</summary>
    public int Vocabulary { get; }

    /// <summary>Vector size.</summary>
    public int Dim { get; }

    /// <summary>The [vocabulary, dim] table.</summary>
    public Tensor Weight
    {
        get => _weight ?? throw new InvalidOperationException($"{this} holds a bfloat16 table (see BFloat16); call ToFloat32() on the model to get float weights back.");
        private set => _weight = value;
    }

    private Tensor? _weight;

    /// <summary>The bfloat16 table when the layer holds one (see <see cref="FromBFloat16"/>), else null.</summary>
    public BFloat16Weight? BFloat16 { get; private set; }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) =>
        _head is { } head ? Tensor.EmbeddingLookupColumns(head.BFloat16!, input)
        : BFloat16 is { } h ? Tensor.EmbeddingLookup(h, input) : Weight.EmbeddingLookup(input);

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => _weight is null ? [] : [_weight];

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => BFloat16 is { } h ? [h.Packed] : [];

    internal Device Device => _head?.Device ?? (_weight ?? BFloat16!.Packed).Device;

    // The table's values [vocabulary, dim] on the host.
    internal float[] WeightValues()
    {
        if (_head is { } head)
        {
            using var columns = head.BFloat16!.Dequantize();                          // [dim, vocabulary]
            return HostParallel.Transpose(columns.ToArray(), Dim, Vocabulary);
        }

        if (_weight is not null)
        {
            return _weight.ToArray();
        }

        using var w = BFloat16!.Dequantize();
        return w.ToArray();
    }

    // Rows [first, first + count) of the table alone on the host.
    internal void ReadRows(int first, int count, Span<float> destination)
    {
        if (_head is { } head)
        {
            head.BFloat16!.ReadColumns(first, count, destination);                   // the head's outputs are the table's rows
            return;
        }

        if (_weight is not null)
        {
            _weight.CopyTo(destination, checked(first * Dim));
            return;
        }

        // Its rows' words gathered and widened on the device, as the whole table would be.
        var backend = BFloat16!.Packed.Backend;
        int stride = (Dim + 1) / 2;
        Storage? packed = null, rows = null;
        try
        {
            packed = backend.Allocate(checked(count * stride), zeroed: false);
            rows = backend.Allocate(checked(count * Dim), zeroed: false);
            backend.Copy2D(BFloat16.Packed.Storage, checked(first * stride), stride, packed, 0, stride, count, stride, accumulate: false);
            backend.BFloat16Dequantize(packed, rows, count, Dim);
            backend.DownloadRange(rows, 0, destination);
        }
        finally
        {
            packed?.Release();
            rows?.Release();
        }
    }

    internal void ToBFloat16()
    {
        if (_weight is null)
        {
            return;
        }

        BFloat16 = BFloat16Weight.Convert(_weight);
        _weight.Dispose();
        _weight = null;
    }

    // Loading a bfloat16 table (Module.Load): room for it, without rounding the current values the file replaces.
    internal void LoadAsBFloat16()
    {
        if (_weight is null)
        {
            return;
        }

        BFloat16 = BFloat16Weight.Empty(Vocabulary, Dim, _weight.Device);
        _weight.Dispose();
        _weight = null;
    }

    // Stops reading the head's weights: the table becomes a bfloat16 copy of its own (the same values), before the head
    // changes its weights' format.
    internal void TakeOwnTable()
    {
        if (_head is not { } head)
        {
            return;
        }

        BFloat16 = BFloat16Weight.FromRows(Vocabulary, Dim, head.Device, (first, count, rows) =>
        {
            ReadRows(first, count, rows);
            return true;
        });
        head.SharedTable = null;
        _head = null;
    }

    internal void ToFloat32(bool trainable)
    {
        TakeOwnTable();
        if (BFloat16 is not { } h)
        {
            return;
        }

        var weight = Tensor.Empty([Vocabulary, Dim], h.Device, track: false);
        try
        {
            h.DequantizeInto(weight.Storage);
        }
        catch
        {
            weight.Dispose();
            throw;
        }

        weight.RequiresGrad = trainable;
        _weight = weight;
        h.Dispose();
        BFloat16 = null;
    }

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        _weight = _weight is null ? null : MoveTensor(_weight, device);
        BFloat16?.MoveWeights(device, MoveTensor);
    }

    /// <inheritdoc />
    /// <remarks>"weight", the [vocabulary, dim] table.</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("weight", Weight)];

    /// <inheritdoc />
    /// <remarks>None: a lookup reads only the rows it needs, which system memory serves without copying the whole table.</remarks>
    IEnumerable<Tensor> IOffloadableLayer.StagedParameters() => [];

    /// <inheritdoc />
    IEnumerable<Tensor> IOffloadableLayer.StagedBuffers() => [];

    /// <inheritdoc />
    public override string ToString() => $"Embedding({Vocabulary} -> {Dim}{(_head is not null ? ", bf16, the head's columns" : BFloat16 is null ? "" : ", bf16")})";
}
