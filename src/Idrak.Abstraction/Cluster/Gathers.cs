// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Cluster;

/// <summary>
/// Gathers of pieces of uneven length beside <see cref="ICollectives"/>' own operations (plan 23): every rank's piece of a
/// sharded value (a rank's rows of a tensor, the values of the parameters it owns) collected onto every rank or onto one.
/// Every rank of the group calls the same gather with the same counts; the values travel bits unchanged, in rank order.
/// <list type="bullet">
/// <item>Where the collectives take host values and gather uneven pieces (<see cref="IShardedHostValueCollectives"/>, and
/// <see cref="IGatherHostValueCollectives"/> for a root's: the library's collectives over a transport, and a simulated
/// rank over them), the pieces go from host buffers; a root's gather sends each piece to the root alone, point to point,
/// so no other rank receives or holds the others'.</item>
/// <item>Collectives that work on device storage only (a plug-in's) gather through <see cref="ICollectives.AllGather"/>:
/// every piece padded to the longest, then the padding left out. A root's gather is then an all-gather whose result only
/// the root keeps (every rank receives every piece for the moment).</item>
/// </list>
/// </summary>
public static class Gathers
{
    /// <summary>
    /// Every rank's piece onto every rank: <paramref name="input"/> holds this rank's
    /// <paramref name="counts"/>[Rank] values; <paramref name="output"/> receives every rank's in rank order (the counts'
    /// sum). <paramref name="counts"/> is the same list on every rank, one count per rank.
    /// </summary>
    public static void AllGather(this ICollectives collectives, Storage input, ReadOnlySpan<int> counts, Storage output)
    {
        ArgumentNullException.ThrowIfNull(collectives);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        int total = Total(collectives, counts);
        CheckLengths(collectives, input, counts, output, total);
        if (total == 0)
        {
            return;
        }

        var backend = collectives.Device.Backend;
        if (collectives is IShardedHostValueCollectives { SupportsHostValues: true } host)
        {
            var values = ArrayPool<float>.Shared.Rent(total);
            try
            {
                var all = values.AsSpan(0, total);
                int start = Start(counts, collectives.Rank);
                if (counts[collectives.Rank] > 0)
                {
                    backend.DownloadRange(input, 0, all.Slice(start, counts[collectives.Rank]));
                }

                if (host.TryAllGather(all, counts))
                {
                    backend.UploadRange(all, output, 0);
                    return;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(values);
            }
        }

        Padded(collectives, input, counts, total, (backend, gathered) => backend.UploadRange(gathered, output, 0));
    }

    /// <summary>
    /// Every rank's piece onto rank <paramref name="root"/>: <paramref name="input"/> holds this rank's
    /// <paramref name="counts"/>[Rank] values; <paramref name="output"/> (the counts' sum) receives every rank's in rank
    /// order on the root, and is not read elsewhere (null there). Each piece goes to the root alone where the collectives
    /// gather point to point (<see cref="IGatherHostValueCollectives"/>), else through an all-gather (the class's remarks).
    /// </summary>
    public static void Gather(this ICollectives collectives, Storage input, ReadOnlySpan<int> counts, Storage? output, int root)
    {
        ArgumentNullException.ThrowIfNull(collectives);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentOutOfRangeException.ThrowIfNegative(root);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(root, collectives.WorldSize);
        bool isRoot = collectives.Rank == root;
        if (isRoot)
        {
            ArgumentNullException.ThrowIfNull(output);
        }

        int total = Total(collectives, counts);
        CheckLengths(collectives, input, counts, isRoot ? output : null, total);
        if (total == 0)
        {
            return;
        }

        var backend = collectives.Device.Backend;
        if (collectives is IGatherHostValueCollectives { SupportsHostValues: true } host)
        {
            int own = counts[collectives.Rank];
            var values = ArrayPool<float>.Shared.Rent(Math.Max(1, isRoot ? total : own));
            try
            {
                var piece = values.AsSpan(isRoot ? Start(counts, root) : 0, own);
                if (own > 0)
                {
                    backend.DownloadRange(input, 0, piece);
                }

                // The root's own piece is read at its place in the result (TryGather's copy of it onto itself leaves it as it is).
                var all = isRoot ? values.AsSpan(0, total) : Span<float>.Empty;
                if (host.TryGather(piece, counts, all, root))
                {
                    if (isRoot)
                    {
                        backend.UploadRange(all, output!, 0);
                    }

                    return;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(values);
            }
        }

        Padded(collectives, input, counts, total, (backend, gathered) =>
        {
            if (isRoot)
            {
                backend.UploadRange(gathered, output!, 0);
            }
        });
    }

    /// <summary>
    /// Each rank's rows of one tensor (<paramref name="piece"/>: [rows, ...], its rows this rank's, any number of them, the
    /// trailing dimensions the same on every rank) as one tensor on every rank, the ranks' rows in rank order, on the
    /// collectives' device. The ranks' row counts and shapes are exchanged first.
    /// </summary>
    public static Tensor GatherRows(this ICollectives collectives, Tensor piece) => GatherRows(collectives, piece, root: -1)!;

    /// <summary>
    /// <see cref="GatherRows(ICollectives, Tensor)"/> onto rank <paramref name="root"/> alone: the whole tensor there, null
    /// on every other rank (each piece sent to the root alone where the collectives gather point to point).
    /// </summary>
    public static Tensor? GatherRows(this ICollectives collectives, Tensor piece, int root)
    {
        ArgumentNullException.ThrowIfNull(collectives);
        ArgumentNullException.ThrowIfNull(piece);
        if (piece.Rank == 0)
        {
            throw new ArgumentException("A piece of rows has at least one dimension: [rows, ...].", nameof(piece));
        }

        if (piece.Storage.Typed)
        {
            throw new ArgumentException($"A piece of {piece.Type.Name} values: gather float32 pieces (Tensor.ToFloat32 first).", nameof(piece));
        }

        int world = collectives.WorldSize;
        var shapes = ExchangeShapes(collectives, piece);
        int rowSize = 1;
        for (int d = 1; d < piece.Rank; d++)
        {
            rowSize = checked(rowSize * piece.Shape[d]);
        }

        var counts = new int[world];
        int rows = 0;
        for (int r = 0; r < world; r++)
        {
            var header = shapes.AsSpan(r * Header, Header);
            if (header[1] != piece.Rank || !header.Slice(2, piece.Rank - 1).SequenceEqual(Trailing(piece)))
            {
                throw new ArgumentException($"Rank {r}'s piece is [{header[0]}, {string.Join(", ", header.Slice(2, Math.Max(0, header[1] - 1)).ToArray())}] "
                                            + $"(rank {header[1]}); rank {collectives.Rank}'s {Tensor.FormatShape(piece.Shape)}: the trailing dimensions must agree.", nameof(piece));
            }

            counts[r] = checked(header[0] * rowSize);
            rows = checked(rows + header[0]);
        }

        int[] shape = [rows, .. Trailing(piece)];
        using var moved = ReferenceEquals(piece.Device.Backend, collectives.Device.Backend) ? null : piece.To(collectives.Device);
        var input = (moved ?? piece).Storage;
        if (root < 0)
        {
            var all = Tensor.Zeros(shape, collectives.Device);
            collectives.AllGather(input, counts, all.Storage);
            return all;
        }

        var whole = collectives.Rank == root ? Tensor.Zeros(shape, collectives.Device) : null;
        collectives.Gather(input, counts, whole?.Storage, root);
        return whole;
    }

    // A rank's shape as the gather of rows exchanges it: rows, the rank of the shape, then up to MostTrailing trailing
    // dimensions (zeros past them), each a whole number in two float32 values.
    private const int MostTrailing = 7;
    private const int Header = 2 + MostTrailing;

    private static int[] Trailing(Tensor piece)
    {
        var trailing = new int[piece.Rank - 1];
        for (int d = 1; d < piece.Rank; d++)
        {
            trailing[d - 1] = piece.Shape[d];
        }

        return trailing;
    }

    // Every rank's header (rows, rank, trailing dimensions), gathered: one equal-sized all-gather of exact float32 halves.
    private static int[] ExchangeShapes(ICollectives collectives, Tensor piece)
    {
        if (piece.Rank - 1 > MostTrailing)
        {
            throw new ArgumentException($"A piece of {piece.Rank} dimensions: at most {MostTrailing + 1} are gathered by rows.", nameof(piece));
        }

        int world = collectives.WorldSize;
        var mine = new float[2 * Header];
        int[] header = [piece.Shape[0], piece.Rank, .. Trailing(piece), .. new int[MostTrailing - (piece.Rank - 1)]];
        for (int i = 0; i < Header; i++)
        {
            (mine[2 * i], mine[2 * i + 1]) = ((float)(header[i] >> 16), (float)(header[i] & 0xFFFF));
        }

        var backend = collectives.Device.Backend;
        var gathered = new float[2 * Header * world];
        var input = backend.Allocate(2 * Header, zeroed: false);
        var output = backend.Allocate(2 * Header * world, zeroed: false);
        try
        {
            backend.Upload(mine, input);
            collectives.AllGather(input, 2 * Header, output);
            backend.Download(output, gathered);
        }
        finally
        {
            input.Release();
            output.Release();
        }

        var shapes = new int[Header * world];
        for (int i = 0; i < shapes.Length; i++)
        {
            shapes[i] = ((int)gathered[2 * i] << 16) | (int)gathered[2 * i + 1];
        }

        return shapes;
    }

    // The pieces through the device all-gather: each padded to the longest, gathered, the padding left out on the host
    // (`deliver` given the pieces in rank order, back to back).
    private static void Padded(ICollectives collectives, Storage input, ReadOnlySpan<int> counts, int total, Action<Backend, ReadOnlySpan<float>> deliver)
    {
        int longest = 0;
        foreach (int c in counts)
        {
            longest = Math.Max(longest, c);
        }

        int world = collectives.WorldSize;
        var backend = collectives.Device.Backend;
        var padded = backend.Allocate(longest, zeroed: true);
        var gathered = backend.Allocate(checked(longest * world), zeroed: false);
        var host = ArrayPool<float>.Shared.Rent(checked(longest * world));
        var packed = ArrayPool<float>.Shared.Rent(total);
        try
        {
            if (counts[collectives.Rank] > 0)
            {
                backend.Copy(input, padded, counts[collectives.Rank]);
            }

            collectives.AllGather(padded, longest, gathered);
            backend.Download(gathered, host.AsSpan(0, longest * world));
            int at = 0;
            for (int r = 0; r < world; r++)
            {
                host.AsSpan(r * longest, counts[r]).CopyTo(packed.AsSpan(at, counts[r]));
                at += counts[r];
            }

            deliver(backend, packed.AsSpan(0, total));
        }
        finally
        {
            ArrayPool<float>.Shared.Return(host);
            ArrayPool<float>.Shared.Return(packed);
            padded.Release();
            gathered.Release();
        }
    }

    private static int Total(ICollectives collectives, ReadOnlySpan<int> counts)
    {
        if (counts.Length != collectives.WorldSize)
        {
            throw new ArgumentException($"{counts.Length} counts for {collectives.WorldSize} ranks: give one count per rank.", nameof(counts));
        }

        long total = 0;
        foreach (int c in counts)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(c, nameof(counts));
            total += c;
        }

        return total <= int.MaxValue ? (int)total : throw new ArgumentException($"The pieces hold {total} values: at most {int.MaxValue} are gathered at once.", nameof(counts));
    }

    private static int Start(ReadOnlySpan<int> counts, int rank)
    {
        int start = 0;
        for (int r = 0; r < rank; r++)
        {
            start += counts[r];
        }

        return start;
    }

    private static void CheckLengths(ICollectives collectives, Storage input, ReadOnlySpan<int> counts, Storage? output, int total)
    {
        if (input.Length < counts[collectives.Rank])
        {
            throw new ArgumentException($"Rank {collectives.Rank}'s piece is {counts[collectives.Rank]} values; its storage holds {input.Length}.", nameof(input));
        }

        if (output is not null && output.Length < total)
        {
            throw new ArgumentException($"The pieces hold {total} values; the output's storage {output.Length}.", nameof(output));
        }
    }
}
