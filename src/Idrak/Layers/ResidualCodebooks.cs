// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Layers;

/// <summary>
/// The code tables of a residual vector quantizer: a step of a signal's features is written as one index in each table, and
/// read back as the sum of the rows they name, each table refining what the ones before it left (<see cref="Decode"/>).
/// Optionally each table's rows are narrower than the features and go through a projection of the table's own, and the
/// features go through one projection in and one out. <see cref="SplitResidualCodebooks"/> joins two (a first group of tables
/// and the rest).
/// <para>
/// The tables are one tensor, one after another, so the rows of every table are read in one gather, however many there are.
/// </para>
/// </summary>
public sealed class ResidualCodebooks : Module
{
    private readonly int[] _firstRow;                                            // each table's first row in the joined one
    private readonly Linear[] _projections;                                      // each table's rows to the inner width, or none
    private Tensor? _squares;                                                    // each row's squared norm, for Encode

    /// <summary>Over tables joined one after another; the layer takes ownership.</summary>
    /// <param name="tables">Every table's rows, [the sizes' sum, row width].</param>
    /// <param name="sizes">Each table's rows, in order.</param>
    /// <param name="output">What the sum goes through (row width → features), or null.</param>
    /// <param name="input">What the features go through before they are written as codes (features → row width), or null; decoding does not read it.</param>
    /// <param name="projections">Each table's own projection of its rows (row width → features), or null.</param>
    /// <exception cref="ArgumentException">The parts do not fit together.</exception>
    public ResidualCodebooks(Tensor tables, IReadOnlyList<int> sizes, Linear? output = null, Linear? input = null, IReadOnlyList<Linear>? projections = null)
    {
        ArgumentNullException.ThrowIfNull(tables);
        ArgumentNullException.ThrowIfNull(sizes);
        _firstRow = new int[sizes.Count];
        int rows = 0;
        for (int i = 0; i < sizes.Count; i++)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sizes[i], nameof(sizes));
            _firstRow[i] = rows;
            rows = checked(rows + sizes[i]);
        }

        if (sizes.Count == 0 || tables.Rank != 2 || tables.Shape[0] != rows)
        {
            throw new ArgumentException($"{sizes.Count} code tables of {rows} rows in all take a tensor [{rows}, width], got {Tensor.FormatShape(tables.Shape)}.", nameof(tables));
        }

        RowWidth = tables.Shape[1];
        _projections = [.. projections ?? []];
        if (_projections.Length != 0 && (_projections.Length != sizes.Count || _projections.Any(p => p.InFeatures != RowWidth || p.OutFeatures != _projections[0].OutFeatures)))
        {
            throw new ArgumentException($"Each of the {sizes.Count} code tables has one projection from {RowWidth} values, all to one width.", nameof(projections));
        }

        int inner = _projections.Length == 0 ? RowWidth : _projections[0].OutFeatures;
        if (output is not null && output.InFeatures != inner)
        {
            throw new ArgumentException($"The output projection reads {output.InFeatures} values; the tables give {inner}.", nameof(output));
        }

        if (input is not null && input.OutFeatures != RowWidth)
        {
            throw new ArgumentException($"The input projection gives {input.OutFeatures} values; the tables' rows have {RowWidth}.", nameof(input));
        }

        (Tables, Sizes, Output, Input) = (tables, [.. sizes], output, input);
        Features = output?.OutFeatures ?? inner;
    }

    /// <summary>
    /// The tables from their values: <paramref name="tables"/>[k] is table k's rows one after another, each
    /// <paramref name="rowWidth"/> wide, joined on <paramref name="device"/>.
    /// </summary>
    public static ResidualCodebooks FromTables(IReadOnlyList<ReadOnlyMemory<float>> tables, int rowWidth, Device device, Linear? output = null, Linear? input = null,
        IReadOnlyList<Linear>? projections = null, bool trainable = false)
    {
        ArgumentNullException.ThrowIfNull(tables);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rowWidth);
        var sizes = new int[tables.Count];
        int total = 0;
        for (int i = 0; i < sizes.Length; i++)
        {
            if (tables[i].Length == 0 || tables[i].Length % rowWidth != 0)
            {
                throw new ArgumentException($"Code table {i} holds {tables[i].Length} values, not whole rows of {rowWidth}.", nameof(tables));
            }

            sizes[i] = tables[i].Length / rowWidth;
            total = checked(total + tables[i].Length);
        }

        var joined = new float[total];
        int at = 0;
        foreach (var table in tables)
        {
            table.Span.CopyTo(joined.AsSpan(at));
            at += table.Length;
        }

        return new ResidualCodebooks(Tensor.Persistent(joined, [total / rowWidth, rowWidth], device, trainable), sizes, output, input, projections);
    }

    /// <summary>Every table's rows, one table after another, [the sizes' sum, <see cref="RowWidth"/>].</summary>
    public Tensor Tables { get; }

    /// <summary>Each table's rows (the codes it takes: 0 to one less).</summary>
    public IReadOnlyList<int> Sizes { get; }

    /// <summary>The tables: the codes of each step.</summary>
    public int Codebooks => Sizes.Count;

    /// <summary>The values of each row.</summary>
    public int RowWidth { get; }

    /// <summary>The features a step decodes to.</summary>
    public int Features { get; }

    /// <summary>What the sum of the rows goes through, or null.</summary>
    public Linear? Output { get; }

    /// <summary>What the features go through before they are written as codes, or null.</summary>
    public Linear? Input { get; }

    /// <summary>
    /// The features of <paramref name="codes"/>, [batch, steps, <paramref name="codebooks"/>] one after another (null: every
    /// table; fewer reads the first ones only, a rougher signal): [batch, <see cref="Features"/>, steps].
    /// </summary>
    /// <exception cref="ArgumentException">Not whole steps, or a code outside its table (the message names both).</exception>
    public Tensor Decode(ReadOnlySpan<int> codes, int batch, int? codebooks = null)
    {
        int k = Used(codebooks), steps = Steps(codes.Length, batch, k);
        int[] rented = ArrayPool<int>.Shared.Rent(codes.Length);
        try
        {
            var rows = rented.AsSpan(0, codes.Length);
            for (int i = 0; i < codes.Length; i++)
            {
                int table = i % k, code = codes[i];
                if ((uint)code >= (uint)Sizes[table])
                {
                    throw new ArgumentException($"Code {code} at step {i / k % steps} is not in code table {table}, whose codes are 0 to {Sizes[table] - 1}.", nameof(codes));
                }

                rows[i] = _firstRow[table] + code;
            }

            return Sum(Tensor.Indices(rows, Tables.Device), batch, steps, k).Permute(0, 2, 1);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rented);
        }
    }

    // The rows named, [batch · steps · k] of them, as features [batch, steps, features].
    private Tensor Sum(Tensor rows, int batch, int steps, int k)
    {
        var read = Tables.EmbeddingLookup(rows).Reshape(batch * steps, k, RowWidth);
        Tensor sum;
        if (_projections.Length == 0)
        {
            sum = k == 1 ? read.Reshape(batch * steps, RowWidth) : read.Sum(1);
        }
        else
        {
            sum = _projections[0].Forward(read.Narrow(1, 0, 1).Reshape(batch * steps, RowWidth));
            for (int i = 1; i < k; i++)
            {
                sum = sum + _projections[i].Forward(read.Narrow(1, i, 1).Reshape(batch * steps, RowWidth));
            }
        }

        return (Output?.Forward(sum) ?? sum).Reshape(batch, steps, Features);
    }

    /// <summary>
    /// <paramref name="features"/> [batch, features, steps] written as codes, [batch, steps, <paramref name="codebooks"/>] one
    /// after another: the nearest row of the first table, then of each next one to what is left. Not recorded.
    /// </summary>
    /// <exception cref="NotSupportedException">The tables have projections of their own: only the network that wrote the codes knows how its features reach a table.</exception>
    public int[] Encode(Tensor features, int? codebooks = null)
    {
        ArgumentNullException.ThrowIfNull(features);
        int width = Input?.InFeatures ?? RowWidth, k = Used(codebooks);
        if (features.Rank != 3 || features.Shape[1] != width)
        {
            throw new ArgumentException($"The code tables write features [batch, {width}, steps], got {Tensor.FormatShape(features.Shape)}.", nameof(features));
        }

        if (_projections.Length > 0)
        {
            throw new NotSupportedException("These code tables each project their rows: writing codes needs the network's own way into each table.");
        }

        int batch = features.Shape[0], steps = features.Shape[2], count = batch * steps;
        var codes = new int[count * k];
        using var noGrad = Autograd.NoGrad();
        using var scope = new TensorScope();
        _squares ??= TensorScope.Untrack(Tables.Square().Sum(1));
        var left = features.Permute(0, 2, 1).Reshape(count, width);
        left = Input?.Forward(left) ?? left;
        for (int table = 0; table < k; table++)
        {
            // The nearest row minimizes |row|² − 2·x·row: the largest of x·row − ½·|row|².
            var rows = Tables.Narrow(0, _firstRow[table], Sizes[table]);
            var closeness = left.MatMul(rows, transposeB: true) + _squares.Narrow(0, _firstRow[table], Sizes[table]).Contiguous() * -0.5f;
            var nearest = closeness.ArgMax().ToArray();
            int[] chosen = new int[count];
            for (int i = 0; i < count; i++)
            {
                int code = (int)nearest[i];
                codes[i * k + table] = code;
                chosen[i] = _firstRow[table] + code;
            }

            if (table + 1 < k)
            {
                left = left - Tables.EmbeddingLookup(Tensor.Indices(chosen, Tables.Device));
            }
        }

        return codes;
    }

    private int Used(int? codebooks) => codebooks is not { } k ? Codebooks
        : k >= 1 && k <= Codebooks ? k : throw new ArgumentOutOfRangeException(nameof(codebooks), k, $"There are {Codebooks} code tables.");

    private static int Steps(int codes, int batch, int k)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);
        return codes > 0 && codes % ((long)batch * k) == 0 ? codes / (batch * k)
            : throw new ArgumentException($"{codes} codes are not whole steps of {k} code tables for {batch} sequence(s).", nameof(codes));
    }

    /// <inheritdoc />
    /// <remarks>Codes [batch, steps, code tables] in, features [batch, features, steps] out.</remarks>
    protected override Tensor ForwardCore(Tensor input) => input.Rank == 3
        ? Decode(input.ToInt32Array(), input.Shape[0], input.Shape[2])
        : throw new ArgumentException($"The code tables read codes [batch, steps, code tables], got {Tensor.FormatShape(input.Shape)}.", nameof(input));

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [.. _projections, .. Output is null ? Array.Empty<Module>() : [Output], .. Input is null ? Array.Empty<Module>() : [Input]];

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => [Tables, .. base.Parameters()];

    /// <inheritdoc />
    protected override void MoveTo(Device device) => throw new NotSupportedException("The code tables are built on their device.");

    /// <inheritdoc />
    public override void Dispose()
    {
        _squares?.Dispose();
        _squares = null;
        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"ResidualCodebooks({Codebooks} x {RowWidth} -> {Features})";
}

/// <summary>
/// Code tables in two groups, each with projections of its own, whose features add up: the first codes of a step from one
/// group (what is said), the rest from the other (how it sounds). With fewer codes a step than the first group has tables,
/// the second is not read.
/// </summary>
public sealed class SplitResidualCodebooks : Module
{
    /// <summary>Joins <paramref name="first"/> (each step's first codes) and <paramref name="rest"/>; the layer takes ownership.</summary>
    /// <exception cref="ArgumentException">The groups decode to different features.</exception>
    public SplitResidualCodebooks(ResidualCodebooks first, ResidualCodebooks rest)
    {
        ArgumentNullException.ThrowIfNull(first);
        ArgumentNullException.ThrowIfNull(rest);
        if (first.Features != rest.Features)
        {
            throw new ArgumentException($"The first code tables decode to {first.Features} features, the rest to {rest.Features}.", nameof(rest));
        }

        (First, Rest) = (first, rest);
        Sizes = [.. first.Sizes, .. rest.Sizes];
    }

    /// <summary>The tables of each step's first codes.</summary>
    public ResidualCodebooks First { get; }

    /// <summary>The tables of the rest.</summary>
    public ResidualCodebooks Rest { get; }

    /// <summary>Each table's codes, the first group's before the rest's.</summary>
    public IReadOnlyList<int> Sizes { get; }

    /// <summary>The codes of each step.</summary>
    public int Codebooks => Sizes.Count;

    /// <summary>The features a step decodes to.</summary>
    public int Features => First.Features;

    /// <summary>The features of <paramref name="codes"/>, as <see cref="ResidualCodebooks.Decode"/>: [batch, <see cref="Features"/>, steps].</summary>
    public Tensor Decode(ReadOnlySpan<int> codes, int batch, int? codebooks = null)
    {
        int k = codebooks ?? Codebooks, a = Math.Min(First.Codebooks, k), b = k - a;
        if (k < 1 || k > Codebooks)
        {
            throw new ArgumentOutOfRangeException(nameof(codebooks), k, $"There are {Codebooks} code tables.");
        }

        if (codes.Length == 0 || codes.Length % ((long)batch * k) != 0)
        {
            throw new ArgumentException($"{codes.Length} codes are not whole steps of {k} code tables for {batch} sequence(s).", nameof(codes));
        }

        if (b == 0)
        {
            return First.Decode(codes, batch, a);
        }

        int steps = codes.Length / k;
        int[] rented = ArrayPool<int>.Shared.Rent(codes.Length);
        try
        {
            var first = rented.AsSpan(0, steps * a);
            var rest = rented.AsSpan(steps * a, steps * b);
            for (int i = 0; i < steps; i++)
            {
                codes.Slice(i * k, a).CopyTo(first[(i * a)..]);
                codes.Slice(i * k + a, b).CopyTo(rest[(i * b)..]);
            }

            return First.Decode(first, batch, a) + Rest.Decode(rest, batch, b);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rented);
        }
    }

    /// <summary><paramref name="features"/> [batch, features, steps] written as codes, each group from the features themselves: [batch, steps, codes a step] one after another.</summary>
    public int[] Encode(Tensor features, int? codebooks = null)
    {
        int k = codebooks ?? Codebooks, a = Math.Min(First.Codebooks, k), b = k - a;
        if (k < 1 || k > Codebooks)
        {
            throw new ArgumentOutOfRangeException(nameof(codebooks), k, $"There are {Codebooks} code tables.");
        }

        var first = First.Encode(features, a);
        if (b == 0)
        {
            return first;
        }

        var rest = Rest.Encode(features, b);
        int steps = first.Length / a;
        var codes = new int[steps * k];
        for (int i = 0; i < steps; i++)
        {
            first.AsSpan(i * a, a).CopyTo(codes.AsSpan(i * k));
            rest.AsSpan(i * b, b).CopyTo(codes.AsSpan(i * k + a));
        }

        return codes;
    }

    /// <inheritdoc />
    /// <remarks>Codes [batch, steps, code tables] in, features [batch, features, steps] out.</remarks>
    protected override Tensor ForwardCore(Tensor input) => input.Rank == 3
        ? Decode(input.ToInt32Array(), input.Shape[0], input.Shape[2])
        : throw new ArgumentException($"The code tables read codes [batch, steps, code tables], got {Tensor.FormatShape(input.Shape)}.", nameof(input));

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [First, Rest];

    /// <inheritdoc />
    public override string ToString() => $"SplitResidualCodebooks({First.Codebooks} + {Rest.Codebooks} -> {Features})";
}
