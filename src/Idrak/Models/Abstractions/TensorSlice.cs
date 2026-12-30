// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Models.Abstractions;

/// <summary>
/// One of a model's matrices that a checkpoint keeps inside a larger tensor: rows of <paramref name="Stored"/>, which is taken as
/// a matrix of its last dimension whatever its dimensions are. The slice's rows are <paramref name="Run"/> rows from
/// <paramref name="First"/>, then <paramref name="Run"/> rows from <paramref name="First"/> + <paramref name="Step"/>, and so on. A
/// family gives them (<see cref="ISlicedArchitecture"/>), and <see cref="SlicedTensorStore"/> shows each as a tensor of its own,
/// read alone in the type the file stores the whole in.
/// </summary>
/// <param name="Name">The name the matrix is read under, one the checkpoint does not use.</param>
/// <param name="Shape">The matrix's shape, [rows, columns] as stored.</param>
/// <param name="Stored">The checkpoint's tensor.</param>
/// <param name="StoredShape">The shape of the checkpoint's tensor.</param>
/// <param name="First">The first row taken.</param>
/// <param name="Run">Rows taken one after another.</param>
/// <param name="Step">Rows from the start of one run to the next one's.</param>
public sealed record TensorSlice(string Name, int[] Shape, string Stored, int[] StoredShape, long First, int Run, long Step)
{
    /// <summary>
    /// The rows that follow the ones above, taken from another tensor or from elsewhere in the same one (a matrix a file keeps in
    /// pieces); null when there are none. <see cref="Shape"/> counts them all.
    /// </summary>
    public TensorSlice? Next { get; init; }

    // The rows taken from Stored, without Next's.
    internal int OwnRows => Shape[0] - (Next?.Shape[0] ?? 0);

    /// <summary>One matrix of the rows of several slices, one after another.</summary>
    /// <param name="name">The name the matrix is read under.</param>
    /// <param name="parts">The slices, whose rows are equally long.</param>
    /// <exception cref="ArgumentException">No slices, or rows of different lengths.</exception>
    public static TensorSlice Joined(string name, params ReadOnlySpan<TensorSlice> parts)
    {
        TensorSlice? joined = null;
        for (int i = parts.Length - 1; i >= 0; i--)
        {
            for (var part = parts[i]; part is not null; part = part.Next)
            {
                if (part.Next is not null || part.Shape[1] != parts[0].Shape[1])
                {
                    throw new ArgumentException($"'{name}' joins '{part.Name}' [{string.Join(", ", part.Shape)}] to rows of {parts[0].Shape[1]}; it takes plain slices of one length of row.", nameof(parts));
                }
            }

            joined = parts[i] with { Name = name, Shape = [parts[i].Shape[0] + (joined?.Shape[0] ?? 0), parts[i].Shape[1]], Next = joined };
        }

        return joined ?? throw new ArgumentException($"'{name}' joins no slices.", nameof(parts));
    }

    /// <summary>The rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of <paramref name="stored"/>, one after another.</summary>
    public static TensorSlice Rows(string name, string stored, int[] storedShape, long first, int count)
    {
        ArgumentNullException.ThrowIfNull(storedShape);
        return new(name, [count, storedShape[^1]], stored, storedShape, first, count, count);
    }

    /// <summary>
    /// Every other part of a matrix whose rows come in turns: part <paramref name="part"/> of <paramref name="parts"/>, each turn
    /// <paramref name="run"/> rows of the first part, then as many of the next (two projections stored as one, head by head).
    /// </summary>
    /// <exception cref="ArgumentException">The rows are not a whole number of turns.</exception>
    public static TensorSlice Turns(string name, string stored, int[] storedShape, int run, int part, int parts)
    {
        ArgumentNullException.ThrowIfNull(storedShape);
        long rows = RowCount(storedShape), turn = (long)run * parts;
        if (run < 1 || part < 0 || part >= parts || rows % turn != 0)
        {
            throw new ArgumentException($"'{stored}' [{string.Join(", ", storedShape)}] has {rows} rows, which are not {parts} parts of {run} rows in turns.", nameof(storedShape));
        }

        return new(name, [checked((int)(rows / parts)), storedShape[^1]], stored, storedShape, (long)part * run, run, turn);
    }

    /// <summary>Whether its rows lie one after another in the stored tensor.</summary>
    public bool OneRun => Next is null && OwnOneRun;

    // Whether the rows taken from Stored lie one after another in it.
    internal bool OwnOneRun => Run >= OwnRows || Step == Run;

    /// <summary>The stored tensor's row the slice's row <paramref name="row"/> is, for the rows before <see cref="Next"/>'s.</summary>
    public long RowOf(int row) => First + row / Run * Step + row % Run;

    // The stored tensors' rows of all of the slice's, in its order.
    internal IEnumerable<long> StoredRows()
    {
        for (var part = this; part is not null; part = part.Next)
        {
            for (int row = 0; row < part.OwnRows; row++)
            {
                yield return part.RowOf(row);
            }
        }
    }

    /// <summary>What the rows are, for messages and identities: "rows 1024 to 2047", or with the step.</summary>
    public string Describe()
    {
        string own = OwnOneRun
            ? string.Create(CultureInfo.InvariantCulture, $"rows {First} to {First + OwnRows - 1}")
            : string.Create(CultureInfo.InvariantCulture, $"{OwnRows} rows, {Run} from {First} in every {Step}");
        return Next is null ? own : $"{own}, then {Next.Describe()} of '{Next.Stored}'";
    }

    internal static long RowCount(int[] shape)
    {
        long rows = 1;
        foreach (int d in shape.AsSpan(0, Math.Max(0, shape.Length - 1)))
        {
            rows *= d;
        }

        return rows;
    }

    /// <inheritdoc />
    public bool Equals(TensorSlice? other) => other is not null && Name == other.Name && Stored == other.Stored && First == other.First && Run == other.Run && Step == other.Step
        && Shape.AsSpan().SequenceEqual(other.Shape) && StoredShape.AsSpan().SequenceEqual(other.StoredShape) && Equals(Next, other.Next);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(Name, Stored, First, Run, Step);
}
