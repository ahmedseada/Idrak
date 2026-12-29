// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// The library's ways to hold a table read by rows (RowTables): from its file, or in host memory.
internal static class RowTableKinds
{
    public static void RegisterAll()
    {
        RowTables.Register(new Auto());
        RowTables.Register(new FromFile());
        RowTables.Register(new InMemory());
    }

    // The type a policy names for the table, as a table is held in it; null when none is named.
    private static ElementType? Named(RowTableRequest request) => request.Type is not { } named ? null
        : TypeUses.For(ElementTypes.Find(named) ?? throw new NotSupportedException(
            $"The table '{request.Name}' cannot be stored as '{named}': name an element type ({string.Join(", ", ElementTypes.Names)})."), Embedding.Use);

    // Whether a part's file holds it in that type already.
    private static bool IsStoredIn(RowTableRequest request, int part, ElementType type) =>
        request.Weights.TableTypeOf(request.PartName(part), [request.PartRows[part], request.Width]) is { } stored && WeightEncoding.Same(stored, type);

    private sealed class Auto : IRowTableKind
    {
        public string Name => RowTables.Auto;

        public string Summary => "in host memory when a type its file does not store it in is named for the table (WeightTypes, role memory), else read from its file";

        public IRowTable Open(RowTableRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            bool stored = Named(request) is not { } type || Enumerable.Range(0, request.PartRows.Count).All(i => IsStoredIn(request, i, type));
            return stored ? RowTables.Get(RowTables.File).Open(request with { Type = null }) : RowTables.Get(RowTables.Memory).Open(request);
        }
    }

    private sealed class FromFile : IRowTableKind
    {
        public string Name => RowTables.File;

        public string Summary => "rows read from the checkpoint as they are asked for, in the type it stores them: no memory of its own, the file stays open";

        public IRowTable Open(RowTableRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            if (request.Type is { } type)
            {
                throw new NotSupportedException($"The table '{request.Name}' is read from its file ({RowTables.EnvironmentVariable}={RowTables.File}), which stores it in its own type: "
                    + $"hold it in memory to have it in {type} ({RowTables.Memory}, or {RowTables.Auto}), or store the file so.");
            }

            var readers = new Func<int, int, Span<float>, bool>[request.PartRows.Count];
            for (int i = 0; i < readers.Length; i++)
            {
                readers[i] = request.Weights.RowReader(request.PartName(i), [request.PartRows[i], request.Width])
                    ?? throw new InvalidDataException($"The weights have no '{request.PartName(i)}' [{request.PartRows[i]}, {request.Width}].");
            }

            return new FileRows(readers, request);
        }
    }

    private sealed class InMemory : IRowTableKind
    {
        public string Name => RowTables.Memory;

        public string Summary => "the table held in host memory, in the type named for it, else its file's own, else bfloat16 (exact for a bfloat16 checkpoint)";

        public IRowTable Open(RowTableRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            var type = Named(request);
            var parts = new List<(StoredWeight Rows, int Together)>();
            try
            {
                for (int i = 0; i < request.PartRows.Count; i++)
                {
                    int rows = request.PartRows[i];
                    string name = request.PartName(i);
                    if (type is null || IsStoredIn(request, i, type))
                    {
                        // The file's own type, its bytes as they are.
                        int together = 1;
                        if ((request.Weights.ReadStoredTable(name, [rows, request.Width], Device.Cpu, keep: true)
                            ?? request.Weights.ReadStoredBlocks(name, [rows, request.Width], Device.Cpu, out together)) is { } kept)
                        {
                            parts.Add((kept, together));
                            continue;
                        }
                    }

                    parts.Add(Encoded(request.Weights, name, rows, request.Width, type ?? ElementType.BFloat16));
                }

                return new HeldRows([.. parts], request);
            }
            catch
            {
                parts.ForEach(p => p.Rows.Dispose());
                throw;
            }
        }

        // A part encoded from pieces of its rows. A block longer than a row holds several rows one after another, so none of
        // it is filling: `Together` rows make one stored row.
        private static (StoredWeight Rows, int Together) Encoded(IWeightSource weights, string name, int rows, int width, ElementType type)
        {
            int together = 1;
            while (!WeightEncoding.WholeRows(type, checked(width * together)))
            {
                together++;
            }

            int stored = (rows + together - 1) / together;
            var weight = StoredWeight.FromRows(type, stored, width * together, Device.Cpu, (first, count, destination) =>
            {
                int from = first * together, take = Math.Min(count * together, rows - from);
                if (!weights.ReadRows(name, [rows, width], from, take, destination[..(take * width)]))
                {
                    return false;
                }

                destination.Slice(take * width, (count * together - take) * width).Clear();
                return true;
            }, transposed: true);
            return (weight ?? throw new InvalidDataException($"The weights have no '{name}' [{rows}, {width}] that is read a piece at a time."), together);
        }
    }

    // Where each part's rows start, and which part a row is in.
    private abstract class PartedRows : IRowTable
    {
        private readonly long[] _starts;

        protected PartedRows(RowTableRequest request)
        {
            _starts = new long[request.PartRows.Count + 1];
            for (int i = 0; i < request.PartRows.Count; i++)
            {
                _starts[i + 1] = _starts[i] + request.PartRows[i];
            }

            (Width, Label) = (request.Width, request.Name);
        }

        public long Rows => _starts[^1];

        public int Width { get; }

        public abstract string Format { get; }

        public abstract long HeldBytes { get; }

        protected string Label { get; }

        protected (int Part, int Row) Find(long row)
        {
            int at = Array.BinarySearch(_starts, row);
            int part = at >= 0 ? at : ~at - 1;
            while (_starts[part + 1] == row)                               // an empty part starts where the next one does
            {
                part++;
            }

            return (part, (int)(row - _starts[part]));
        }

        public void Read(ReadOnlySpan<long> rows, Span<float> destination)
        {
            if (destination.Length != (long)rows.Length * Width)
            {
                throw new ArgumentException($"{rows.Length} rows of {Width} values into {destination.Length} values.", nameof(destination));
            }

            long count = Rows;
            foreach (long row in rows)
            {
                if ((ulong)row >= (ulong)count)
                {
                    throw new ArgumentOutOfRangeException(nameof(rows), row, $"The table '{Label}' has rows 0 to {(count - 1).ToString(CultureInfo.InvariantCulture)}.");
                }
            }

            if (rows.Length > 0)
            {
                ReadChecked(rows, destination);
            }
        }

        protected abstract void ReadChecked(ReadOnlySpan<long> rows, Span<float> destination);

        public abstract void Dispose();
    }

    // Rows read where they are in the file, several at a time (each waits on the disk, not on the processor).
    private sealed class FileRows(Func<int, int, Span<float>, bool>[] readers, RowTableRequest request) : PartedRows(request)
    {
        // Rows one thread reads one after another: fewer cost more to hand out than to read from the system's cache.
        private const int Grain = 4;

        public override string Format => "read from its file";

        public override long HeldBytes => 0;

        protected override unsafe void ReadChecked(ReadOnlySpan<long> rows, Span<float> destination)
        {
            int width = Width, count = rows.Length;
            fixed (long* wanted = rows)
            {
                fixed (float* values = destination)
                {
                    var (from, to) = ((nint)wanted, (nint)values);         // a lambda takes no span: both stay pinned here
                    HostParallel.For(count, Grain, (first, last) =>
                    {
                        for (int i = first; i < last; i++)
                        {
                            var (part, row) = Find(((long*)from)[i]);
                            if (!readers[part](row, 1, new Span<float>((float*)to + (long)i * width, width)))
                            {
                                throw new InvalidDataException($"Row {row} of part {part} of the table '{Label}' is not read on its own from this checkpoint: hold the table in memory ({RowTables.EnvironmentVariable}={RowTables.Memory}).");
                            }
                        }
                    });
                }
            }
        }

        public override void Dispose()
        {
            // The checkpoint is the model's.
        }
    }

    // Each part a stored weight on the CPU whose rows are the table's, `Together` of them to a stored row.
    private sealed class HeldRows((StoredWeight Rows, int Together)[] parts, RowTableRequest request) : PartedRows(request)
    {
        public override string Format => parts.Length == 0 ? "float32" : parts[0].Rows.Name + " in memory";

        public override long HeldBytes => parts.Sum(p => p.Rows.Bytes);

        protected override void ReadChecked(ReadOnlySpan<long> rows, Span<float> destination)
        {
            // Part by part: the rows wanted of it in one lookup, each put back where it was asked for.
            int[] places = ArrayPool<int>.Shared.Rent(rows.Length), wanted = ArrayPool<int>.Shared.Rent(rows.Length), inside = ArrayPool<int>.Shared.Rent(rows.Length);
            var of = ArrayPool<int>.Shared.Rent(rows.Length);
            try
            {
                for (int i = 0; i < rows.Length; i++)
                {
                    (of[i], inside[i]) = Find(rows[i]);
                }

                for (int p = 0; p < parts.Length; p++)
                {
                    int found = 0;
                    var (weight, together) = parts[p];
                    for (int i = 0; i < rows.Length; i++)
                    {
                        if (of[i] == p)
                        {
                            places[found] = i;
                            wanted[found++] = inside[i] / together;
                        }
                    }

                    if (found == 0)
                    {
                        continue;
                    }

                    using var indices = TensorScope.Untrack(Tensor.Indices(wanted.AsSpan(0, found), Device.Cpu));
                    using var read = TensorScope.Untrack(weight.Lookup(indices));
                    for (int j = 0; j < found; j++)
                    {
                        int i = places[j];
                        read.CopyTo(destination.Slice(i * Width, Width), j * weight.Rows + inside[i] % together * Width);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(places);
                ArrayPool<int>.Shared.Return(wanted);
                ArrayPool<int>.Shared.Return(inside);
                ArrayPool<int>.Shared.Return(of);
            }
        }

        public override void Dispose()
        {
            foreach (var (weight, _) in parts)
            {
                weight.Dispose();
            }
        }
    }

    // A new model's table, its values drawn: held as they are.
    public sealed class DrawnRows(float[] values, int width) : IRowTable
    {
        public long Rows => values.Length / width;

        public int Width => width;

        public string Format => "float32 in memory";

        public long HeldBytes => (long)values.Length * sizeof(float);

        public void Read(ReadOnlySpan<long> rows, Span<float> destination)
        {
            for (int i = 0; i < rows.Length; i++)
            {
                values.AsSpan(checked((int)(rows[i] * width)), width).CopyTo(destination.Slice(i * width, width));
            }
        }

        public void Dispose()
        {
        }
    }
}
