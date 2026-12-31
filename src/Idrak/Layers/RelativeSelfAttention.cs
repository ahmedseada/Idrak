// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// The encoded distances relative attention reads: a row of sines and cosines for each distance from a query back to its key
/// (negative ahead), sin(p / period^(2i / width)) and the cosine beside it. The table is made on the host for the furthest
/// distance asked so far, twice as far when one asks for more, and kept on the device; the blocks of an encoder share one.
/// </summary>
public sealed class RelativeOffsets : IDisposable
{
    private readonly Lock _gate = new();
    private readonly List<Tensor> _tables = [];
    private Tensor? _table;
    private int _reach;

    /// <summary>Distances of <paramref name="width"/> values each on <paramref name="device"/>.</summary>
    /// <param name="width">The values of each row, an even number.</param>
    /// <param name="device">Where the table is kept.</param>
    /// <param name="period">The longest wave's length over 2π.</param>
    /// <param name="interleaved">Sine and cosine of one wave side by side (the Conformer's order); false: every sine, then every cosine (Transformer-XL's).</param>
    public RelativeOffsets(int width, Device device, float period = 10000f, bool interleaved = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentNullException.ThrowIfNull(device);
        if (width % 2 != 0)
        {
            throw new ArgumentException($"A row holds a sine and a cosine of each wave: {width} values is not an even number.", nameof(width));
        }

        if (!(period > 1f) || float.IsInfinity(period))
        {
            throw new ArgumentOutOfRangeException(nameof(period), period, "The period is a finite number above 1.");
        }

        (Width, Device, Period, Interleaved) = (width, device, period, interleaved);
    }

    /// <summary>The values of each row.</summary>
    public int Width { get; }

    /// <summary>Where the table is.</summary>
    public Device Device { get; }

    /// <summary>The longest wave's length over 2π.</summary>
    public float Period { get; }

    /// <summary>Whether a wave's sine and cosine are side by side.</summary>
    public bool Interleaved { get; }

    /// <summary>
    /// The rows of the distances <paramref name="first"/>, <paramref name="first"/> − 1, …, <paramref name="last"/> (a query's
    /// step minus its key's), [first − last + 1, <see cref="Width"/>]. The caller reads it and does not dispose it.
    /// </summary>
    public Tensor Rows(int first, int last)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(first, last);
        int reach = Math.Max(Math.Abs(first), Math.Abs(last));
        Tensor table;
        lock (_gate)
        {
            if (_table is null || _reach < reach)
            {
                _reach = Math.Max(reach, 2 * _reach);
                _table = Make(_reach);
                _tables.Add(_table);                                            // an outgrown one stays: another thread may be reading it
            }

            (table, reach) = (_table, _reach);
        }

        int count = first - last + 1;
        return count == table.Shape[0] ? table : table.Narrow(0, reach - first, count);
    }

    // The distances reach, reach - 1, …, -reach.
    private Tensor Make(int reach)
    {
        int rows = checked(2 * reach + 1), waves = Width / 2;
        var values = new float[checked(rows * Width)];
        var rates = new double[waves];
        for (int i = 0; i < waves; i++)
        {
            rates[i] = 1 / PortableMath.Pow(Period, 2.0 * i / Width);
        }

        Parallel.For(0, rows, r =>
        {
            var row = values.AsSpan(r * Width, Width);
            for (int i = 0; i < waves; i++)
            {
                double angle = (reach - r) * rates[i];
                row[Interleaved ? 2 * i : i] = (float)PortableMath.Sin(angle);
                row[Interleaved ? 2 * i + 1 : waves + i] = (float)PortableMath.Cos(angle);
            }
        });
        return Tensor.Persistent(values, [rows, Width], Device);
    }

    /// <summary>Releases the tables.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            _tables.ForEach(t => t.Dispose());
            _tables.Clear();
            (_table, _reach) = (null, 0);
        }
    }
}

/// <summary>
/// Self-attention with relative positions as Transformer-XL (Dai et al. 2019) and the Conformer (Gulati et al. 2020) have it
/// (<see cref="SequenceAttentions.Relative"/>): the score of query i and key j is (qᵢ + u)·kⱼ + (qᵢ + v)·r(i − j), scaled by
/// 1 / √head, where r is a projection of the encoded distance (<see cref="RelativeOffsets"/>) and u and v are a learned
/// content and position bias a head. Parts: "q_proj", "k_proj", "v_proj" (or "qkv_proj"), "o_proj", "relative_k_proj",
/// "bias_u" and "bias_v".
/// <para>
/// A long sound does not store its steps · steps scores at once: the queries are scored
/// <see cref="SequenceAttentionRequest.RowsAtOnce"/> at a time (unless set, as many as fit
/// <see cref="ComputeResources.WorkspaceShare"/> of the memory the device reports free), and with a left and a right context
/// each step scores only the keys within them, so time and memory follow the length and not its square.
/// </para>
/// </summary>
public sealed class RelativeSelfAttention : SequenceAttention
{
    // Scores below this many bytes are taken whole, without asking the device what it has free.
    private const long SmallScores = 64L << 20;

    private readonly Linear? _joined, _q, _k, _v;
    private readonly Linear _output, _position;
    private readonly RelativeOffsets _offsets;
    private readonly bool _ownsOffsets;
    private readonly Dropout? _dropout;
    private readonly int _heads, _headDim, _rowsAtOnce;
    private readonly int? _left, _right;
    private readonly float _scale;

    /// <summary>Creates the layer from <paramref name="request"/>.</summary>
    /// <exception cref="ArgumentException">The heads do not divide the width, a context is negative, or the shared offsets are of another width or device.</exception>
    public RelativeSelfAttention(SequenceAttentionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        _headDim = HeadDim(request);
        (_heads, Width, _left, _right, _rowsAtOnce) = (request.Heads, request.Width, request.LeftContext, request.RightContext, request.RowsAtOnce);
        if (_left is < 0 || _right is < 0 || _rowsAtOnce < 0)
        {
            throw new ArgumentException($"An attention's contexts and its rows at once are not negative; got {_left}, {_right} and {_rowsAtOnce}.", nameof(request));
        }

        var parts = request.Parts;
        if (request.Offsets is { } shared && (shared.Width != Width || shared.Device != parts.Device))
        {
            throw new ArgumentException($"The shared offsets are {shared.Width} wide on {shared.Device}; the attention is {Width} wide on {parts.Device}.", nameof(request));
        }

        _scale = 1f / MathF.Sqrt(_headDim);
        if (request.Joined)
        {
            _joined = parts.Linear(request.Part("qkv_proj"), Width, 3 * Width, request.Bias);
        }
        else
        {
            _q = parts.Linear(request.Part("q_proj"), Width, Width, request.Bias);
            _k = parts.Linear(request.Part("k_proj"), Width, Width, request.Bias);
            _v = parts.Linear(request.Part("v_proj"), Width, Width, request.Bias);
        }

        _output = parts.Linear(request.Part("o_proj"), Width, Width, request.Bias);
        _position = parts.Linear(request.Part("relative_k_proj"), Width, Width, false);
        ContentBias = parts.Parameter(request.Part("bias_u"), [_heads, _headDim], () => new float[Width]);
        PositionBias = parts.Parameter(request.Part("bias_v"), [_heads, _headDim], () => new float[Width]);
        _offsets = request.Offsets ?? new RelativeOffsets(Width, parts.Device);
        _ownsOffsets = request.Offsets is null;
        _dropout = request.Dropout > 0f ? new Dropout(request.Dropout) : null;
    }

    /// <summary>The size of each head, checked.</summary>
    internal static int HeadDim(SequenceAttentionRequest request)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(request.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(request.Heads);
        ArgumentNullException.ThrowIfNull(request.Parts);
        return request.Width % request.Heads == 0 ? request.Width / request.Heads
            : throw new ArgumentException($"The width {request.Width} is not a multiple of {request.Heads} heads.", nameof(request));
    }

    /// <inheritdoc />
    public override int Width { get; }

    /// <inheritdoc />
    public override int Heads => _heads;

    /// <summary>The learned bias added to the queries of the content scores (u), [heads, head size].</summary>
    public Tensor ContentBias { get; }

    /// <summary>The learned bias added to the queries of the position scores (v), [heads, head size].</summary>
    public Tensor PositionBias { get; }

    /// <inheritdoc />
    public override Tensor Forward(Tensor x, SequenceBatch batch)
    {
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(batch);
        int n = x.Shape[0], t = x.Shape[1], h = _heads, d = _headDim;
        if (x.Rank != 3 || x.Shape[2] != Width || !batch.Matches(n, t))
        {
            throw new ArgumentException($"The attention takes [{batch.Batch}, {batch.Steps}, {Width}], got {Tensor.FormatShape(x.Shape)}.", nameof(x));
        }

        Tensor q, k, v;
        if (_joined is null)
        {
            (q, k, v) = (_q!.Forward(x), _k!.Forward(x), _v!.Forward(x));
        }
        else
        {
            var packed = _joined.Forward(x);
            (q, k, v) = (packed.Narrow(2, 0, Width), packed.Narrow(2, Width, Width), packed.Narrow(2, 2 * Width, Width));
        }

        // Head after head, each over every sequence, [heads · n, t, d]: a head's scores over the batch are then rows against
        // one table of distances, and the padding's mask repeats over the heads.
        Tensor Split(Tensor rows) => rows.Permute(2, 0, 1, 3).Reshape(h * n, t, d);
        var queries = q.Reshape(n, t, h, d);
        var content = Split(queries + ContentBias);
        var position = Split(queries + PositionBias);
        var keys = Split(k.Reshape(n, t, h, d));
        var values = Split(v.Reshape(n, t, h, d));

        int rows = RowsFor(x, n, t);
        int back = Math.Min(t - 1, _left is { } l ? Math.Min(l, t) + rows - 1 : t - 1), ahead = Math.Min(t - 1, _right is { } r ? Math.Min(r, t) + rows - 1 : t - 1);
        var distances = _position.Forward(_offsets.Rows(back, -ahead)).Reshape(back + ahead + 1, h, d).Permute(1, 0, 2);   // [heads, distances, d]
        if (rows < t)
        {
            distances = distances.Contiguous();                                 // read by every piece
        }

        int pieces = (t + rows - 1) / rows;
        var outputs = new Tensor[pieces];
        for (int p = 0; p < pieces; p++)
        {
            int start = p * rows, count = Math.Min(rows, t - start);
            int from = _left is { } a ? Math.Max(0, start - a) : 0, to = _right is { } b ? (int)Math.Min(t, (long)start + count + b) : t;
            outputs[p] = Piece(content, position, keys, values, distances, batch, n, t, start, count, from, to - from, back, keepMask: pieces <= h || batch.Full);
        }

        var context = pieces == 1 ? outputs[0] : Tensor.Concat(outputs, 1);      // [heads · n, t, d]
        return _output.Forward(context.Reshape(h, n, t, d).Permute(1, 2, 0, 3).Reshape(n, t, Width));
    }

    // The attention of the queries [start, + rows) over the keys [from, + count), [heads · n, rows, d].
    private Tensor Piece(Tensor content, Tensor position, Tensor keys, Tensor values, Tensor distances, SequenceBatch batch, int n, int t, int start, int rows, int from,
        int count, int back, bool keepMask)
    {
        int h = _heads, d = _headDim, all = h * n, wide = rows + count - 1;
        Tensor Cut(Tensor x, int first, int length) => length == t ? x : x.Narrow(1, first, length);
        var (k, v) = (Cut(keys, from, count), Cut(values, from, count));
        var scores = Cut(content, start, rows).MatMul(k, transposeB: true);      // [heads · n, rows, count]

        // The distances of the piece, furthest back first: query i (from the piece's first) meets key j in column rows − 1 − i + j,
        // which is element i · (wide − 1) + rows − 1 + j of the rows one after another: a table one column narrower.
        int furthest = start + rows - 1 - from;
        var table = wide == distances.Shape[1] ? distances : distances.Narrow(1, back - furthest, wide);
        var relative = Cut(position, start, rows).Reshape(h, n * rows, d).MatMul(table, transposeB: true).Reshape(all, rows * wide);
        relative = rows == 1 ? relative.Reshape(all, 1, count)
            : relative.Narrow(1, rows - 1, rows * (wide - 1)).Reshape(all, rows, wide - 1).Narrow(2, 0, count);
        scores = scores + relative;

        var mask = batch.Mask(start, rows, from, count, _left, _right, keepMask);
        Tensor weights;
        if (!Autograd.IsEnabled)
        {
            weights = scores.ScaleMaskSoftmax(_scale, mask);                    // the mask's rows repeat over the heads
        }
        else
        {
            scores = scores * _scale;
            if (mask is not null)
            {
                scores = (batch.Full ? scores : scores.Reshape(h, n * rows, count)) + mask;
            }

            weights = scores.Softmax().Reshape(all, rows, count);
        }

        if (_dropout is not null)
        {
            weights = _dropout.Forward(weights);
        }

        return weights.MatMul(v);
    }

    // The queries scored at once: what is set, else every one whose scores fit.
    private int RowsFor(Tensor x, int n, int t)
    {
        if (_rowsAtOnce > 0)
        {
            return Math.Min(_rowsAtOnce, t);
        }

        long seen = Math.Min(t, (_left ?? t) + 1L + (_right ?? t));
        int rows = t;
        if (seen < t)
        {
            // With a context a piece of as many queries as a query has keys scores at most twice what is seen.
            rows = (int)Math.Min(t, Math.Max(64, seen));
        }

        // Held at once for each query: its content scores, its scores by distance as made and as shifted, their sum and the weights.
        long keys = Math.Min(t, seen + rows), each = 6L * sizeof(float) * _heads * n * keys;
        if (each * rows <= SmallScores)
        {
            return rows;
        }

        long budget = x.Device.Backend.AvailableMemory() is { } free ? (long)(free * ComputeResources.WorkspaceShare) : SmallScores;
        return (int)Math.Clamp(Math.Max(budget, SmallScores) / each, 1, rows);
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _joined is null ? [_q!, _k!, _v!, _output, _position] : [_joined, _output, _position];

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => [.. base.Parameters(), ContentBias, PositionBias];

    /// <inheritdoc />
    protected override void MoveTo(Device device) => throw new NotSupportedException("The attention is built on its device: its table of distances is there.");

    /// <inheritdoc />
    public override void Dispose()
    {
        if (_ownsOffsets)
        {
            _offsets.Dispose();
        }

        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() =>
        $"RelativeSelfAttention({Width}, {_heads} heads{(_left is null && _right is null ? "" : $", sees {_left?.ToString() ?? "all"} back and {_right?.ToString() ?? "all"} ahead")})";
}
