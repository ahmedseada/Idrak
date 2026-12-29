// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Maps integer token ids to learned vectors: [..., ] ids → [..., dim]. Ids are stored as floats
/// (exact up to 16,777,216) and must lie in [0, vocabulary). On the CPU an invalid id throws; on the GPU
/// it is clamped to the valid range, so validate ids when loading data.
/// </summary>
public sealed class Embedding : Module, ITiedWeights, INamedWeights, IOffloadableLayer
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

    private Embedding(StoredWeight table)
    {
        Vocabulary = table.Columns;
        Dim = table.Rows;
        Stored = table;
    }

    private Embedding(Linear head)
    {
        Vocabulary = head.OutFeatures;
        Dim = head.InFeatures;
        _head = head;
        head.SharedTable = this;
    }

    /// <summary>
    /// A lookup table that reads the columns of a tied output head's weights [dim, vocabulary], bfloat16 ones or ones stored
    /// in any element type (<see cref="StoredWeight"/>): id i is column i, so the model holds one copy of the table, the
    /// head's (a decoder whose embeddings are tied to a packed head: no table of the embedding's own). The head owns the
    /// weights; the table is fixed. When the head's weights change format (<c>ToFloat32</c>, quantizing), the embedding
    /// takes its own copy first, in the same format, so its values never change.
    /// </summary>
    /// <exception cref="ArgumentException">The head holds neither (<see cref="Serves"/>), or already serves an embedding.</exception>
    public static Embedding FromHead(Linear head)
    {
        ArgumentNullException.ThrowIfNull(head);
        if (!Serves(head))
        {
            throw new ArgumentException($"{head} must hold bfloat16 weights [dim, vocabulary] (or weights stored in an element type) and serve no other embedding.", nameof(head));
        }

        return new Embedding(head);
    }

    /// <summary>Whether <paramref name="head"/>'s weights can be an embedding's table too: bfloat16 or stored in an element type, and no other embedding reads them.</summary>
    public static bool Serves(Linear head)
    {
        ArgumentNullException.ThrowIfNull(head);
        return head.PackedWeight is BFloat16Weight or StoredWeight && head.SharedTable is null;
    }

    /// <summary>
    /// A lookup table around weights stored in any element type (<see cref="StoredWeight"/>, [dim, vocabulary]: each stored
    /// row is one id's vector), a checkpoint's own bytes or values encoded in the type; the layer takes ownership. A lookup
    /// widens only the rows asked for. The table is fixed (not trained).
    /// </summary>
    public static Embedding FromStored(StoredWeight table)
    {
        ArgumentNullException.ThrowIfNull(table);
        return new Embedding(table);
    }

    /// <summary>What a refusal calls this use of an element type.</summary>
    internal const string Use = "an embedding table";

    /// <summary>The output head whose weights this table reads (see <see cref="FromHead"/>), else null.</summary>
    public Linear? Head => _head;

    /// <inheritdoc />
    /// <remarks>The head (<see cref="Head"/>): a pipeline stage holding this table then holds the head's weights too.</remarks>
    Module? ITiedWeights.WeightsOf => _head;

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
        get => _weight ?? throw new InvalidOperationException($"{this} holds a {Format} table (see {(Stored is null ? nameof(BFloat16) : nameof(Stored))}); call ToFloat32() on the model to get float weights back.");
        private set => _weight = value;
    }

    private Tensor? _weight;

    /// <summary>The bfloat16 table when the layer holds one (see <see cref="FromBFloat16"/>), else null.</summary>
    public BFloat16Weight? BFloat16 { get; private set; }

    /// <summary>The table as stored in an element type when the layer holds one of its own (see <see cref="FromStored"/>), else null.</summary>
    public StoredWeight? Stored { get; private set; }

    /// <summary>The format the table is read in: "float32", "bfloat16", or the element type it, or the head it reads, is stored in.</summary>
    public string Format => _head?.PackedWeight?.Name ?? Stored?.Name ?? (BFloat16 is null ? "float32" : "bfloat16");

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        if (FeedsTokens)
        {
            TokenFeed.Set(input);
        }

        return Vectors(input);
    }

    /// <summary>Whether a layer after this one reads the pass's token ids too (a <see cref="Abstraction.Generation.TokenMemory"/>): they are then kept for it (<see cref="TokenFeed"/>).</summary>
    internal bool FeedsTokens { get; set; }

    private Tensor Vectors(Tensor input) =>
        _head is { } head ? head.PackedWeight is StoredWeight columns ? columns.Lookup(input) : Tensor.EmbeddingLookupColumns(head.BFloat16!, input)
        : Stored is { } table ? table.Lookup(input)
        : BFloat16 is { } h ? Tensor.EmbeddingLookup(h, input) : Weight.EmbeddingLookup(input);

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => _weight is null ? [] : [_weight];

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => Stored is { } table ? table.Buffers() : BFloat16 is { } h ? [h.Packed] : [];

    /// <summary>
    /// Where a bfloat16 table of the layer's own lives on a device that can keep it in system memory
    /// (<see cref="LookupTablePlacement"/>): done now, and again when the table moves to a device (a deferred model's when it
    /// is placed). Null leaves it where it is allocated.
    /// </summary>
    internal LookupTablePlacement? Placement
    {
        get;
        set
        {
            field = value;
            PlaceTable();
        }
    }

    // A separate table (beside a head of another format) is only looked up: a few rows a token, which the device reads in
    // place from system memory, so it is the first thing to leave a full device.
    private void PlaceTable()
    {
        if (Placement is not { } placement || BFloat16 is not { } table || table.Packed.Device.Backend.Offload is not { } offload)
        {
            return;
        }

        switch (placement)
        {
            case LookupTablePlacement.Automatic:
                offload.MarkLookupTable(table.Packed.Storage);
                break;
            case LookupTablePlacement.HostMemory:
                offload.PlaceOnHost(table.Packed.Storage);
                break;
        }
    }

    internal Device Device => _head?.Device ?? Stored?.Device ?? (_weight ?? BFloat16!.Packed).Device;

    // The table's values [vocabulary, dim] on the host.
    internal float[] WeightValues()
    {
        if ((_head?.PackedWeight ?? Stored) is { } packed)
        {
            using var columns = packed.Dequantize();                                  // [dim, vocabulary]
            return HostParallel.Transpose(columns.ToArray(), Dim, Vocabulary);
        }

        if (_weight is not null)
        {
            return _weight.ToArray();
        }

        using var w = BFloat16!.Dequantize();
        return w.ToArray();
    }

    // Holds the table as `type` (a type that stores real values: TypeUses.For), from the values it holds now, a block of
    // rows at a time; nothing for a table read from a head.
    internal void ToStored(ElementType type)
    {
        if (_head is not null || ReferenceEquals(Stored?.Type, type))
        {
            return;
        }

        var stored = StoredWeight.FromRows(type, Vocabulary, Dim, Device, (first, count, destination) =>
        {
            ReadRows(first, count, destination);
            return true;
        }, transposed: true)!;
        Release();
        Stored = stored;
    }

    // Reads the table from `head`'s weights from now on, freeing its own; false when they cannot serve (Serves).
    internal bool ReadFrom(Linear head)
    {
        if (!Serves(head) || head.InFeatures != Dim || head.OutFeatures != Vocabulary)
        {
            return false;
        }

        Release();
        _head = head;
        head.SharedTable = this;
        return true;
    }

    // Frees the table the layer holds.
    private void Release()
    {
        _weight?.Dispose();
        BFloat16?.Dispose();
        Stored?.Dispose();
        (_weight, BFloat16, Stored) = (null, null, null);
    }

    // Rows [first, first + count) of the table alone on the host.
    internal void ReadRows(int first, int count, Span<float> destination)
    {
        if ((_head?.PackedWeight ?? Stored) is { } columns)
        {
            if (!columns.ReadColumns(first, count, destination))                      // the outputs of [dim, vocabulary] are the table's rows
            {
                WeightValues().AsSpan(checked(first * Dim), checked(count * Dim)).CopyTo(destination);
            }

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

    // Stops reading the head's weights: the table becomes a copy of its own in the same format (the same values), before the
    // head changes its weights' format.
    internal void TakeOwnTable()
    {
        if (_head is not { } head)
        {
            return;
        }

        if (head.PackedWeight is StoredWeight stored)
        {
            Stored = stored.Copy();
        }
        else
        {
            BFloat16 = BFloat16Weight.FromRows(Vocabulary, Dim, head.Device, (first, count, rows) =>
            {
                ReadRows(first, count, rows);
                return true;
            });
        }

        head.SharedTable = null;
        _head = null;
    }

    internal void ToFloat32(bool trainable)
    {
        TakeOwnTable();
        if (Stored is not null)
        {
            var (values, device) = (WeightValues(), Device);
            Release();
            _weight = Tensor.Persistent(values, [Vocabulary, Dim], device, trainable);
            return;
        }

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
        Stored?.MoveWeights(device, MoveTensor);
        PlaceTable();
    }

    /// <inheritdoc />
    /// <remarks>
    /// "weight", the [vocabulary, dim] table; of one stored in an element type, its own or the head's it reads, the stored values
    /// in their type (<see cref="INamedWeights.StoredWeightOf"/>).
    /// </remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("weight", StoredTable?.StoredValues ?? Weight)];

    /// <inheritdoc />
    StoredWeight? INamedWeights.StoredWeightOf(string name) => name == "weight" ? StoredTable : null;

    // The table where it is stored in an element type: the layer's own, or the weights of the head it reads.
    private StoredWeight? StoredTable => (_head?.PackedWeight ?? Stored) as StoredWeight;

    /// <inheritdoc />
    /// <remarks>None: a lookup reads only the rows it needs, which system memory serves without copying the whole table.</remarks>
    IEnumerable<Tensor> IOffloadableLayer.StagedParameters() => [];

    /// <inheritdoc />
    IEnumerable<Tensor> IOffloadableLayer.StagedBuffers() => [];

    /// <inheritdoc />
    public override string ToString() => $"Embedding({Vocabulary} -> {Dim}{(Format == "float32" ? "" : Format == "bfloat16" ? ", bf16" : $", {Format}")}{(_head is null ? "" : ", the head's columns")})";
}
