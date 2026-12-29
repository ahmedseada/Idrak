// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Training;

/// <summary>
/// One parameter's moments held in an element type between an optimizer's steps (<see cref="StoredAdam"/>,
/// <see cref="StoredSgd"/>): each moment as rows of whole blocks divided by the row's mean magnitude, that scale beside
/// them as a float32, in parts widened to float32 one at a time.
/// </summary>
internal sealed class StoredMoments : IDisposable
{
    private const string Use = "an optimizer's moments";
    private const float SmallestNormal = 1.17549435e-38f;                   // the least divisor: a row of zeros stays zeros

    private readonly ElementType _type;
    private readonly int _row;
    private readonly (Tensor[] Stored, Tensor Scales)[] _parts;             // each moment [rows, words]; the scales [moments · rows, 1], the first moment's first

    private StoredMoments(ElementType type, int row, (Tensor[], Tensor)[] parts) => (_type, _row, _parts) = (type, row, parts);

    /// <summary>The float32 words the moments and their scales take.</summary>
    public long Words => _parts.Sum(p => p.Stored.Sum(t => (long)t.Size) + p.Scales.Size);

    /// <summary>The type moments are stored in when <paramref name="type"/> is named: a plain integer's scaled form.</summary>
    /// <exception cref="NotSupportedException">It cannot be read or written.</exception>
    public static ElementType TypeFor(ElementType type) => TypeUses.For(type, Use);

    /// <summary>Zero moments of <paramref name="p"/>.</summary>
    /// <param name="p">The parameter.</param>
    /// <param name="type">What they are stored in.</param>
    /// <param name="moments">How many the optimizer keeps.</param>
    /// <param name="rowValues">The values that share a scale, taken up to whole blocks.</param>
    /// <param name="scratchValues">The most values widened at once, or null: a sixteenth of the device's free memory, over the float32 values a step holds.</param>
    /// <param name="state">Makes a zeroed state tensor (the optimizer's own allocation).</param>
    public static StoredMoments Create(Tensor p, ElementType type, int moments, int rowValues, int? scratchValues, Func<int[], Tensor> state)
    {
        TypeUses.Check(type, p.Device, Use, written: true, Ops.KeyValueWriteStored, Ops.KeyValueExpandStored);
        int row = checked((Math.Max(1, rowValues) + type.BlockSize - 1) / type.BlockSize * type.BlockSize), words = type.RowWords(row);
        int rows = (p.Size + row - 1) / row;
        // A step holds the part's moments and, for a parameter of several parts, its values and gradient.
        long scratch = scratchValues ?? (p.Backend.AvailableMemory() is { } free ? free / 16 / ((moments + 2) * sizeof(float)) : long.MaxValue);
        int per = (int)Math.Clamp(scratch / row, 1, rows);
        var parts = new (Tensor[], Tensor)[(rows + per - 1) / per];
        for (int i = 0; i < parts.Length; i++)
        {
            int count = Math.Min(per, rows - i * per);
            parts[i] = ([.. Enumerable.Range(0, moments).Select(_ => Zero(count))], state([moments * count, 1]));
        }

        return new StoredMoments(type, row, parts);

        // Zeros as the type stores them (a type's zero need not be all zero bits).
        Tensor Zero(int count)
        {
            var stored = state([count, words]);
            using var zeros = Tensor.Zeros([count, row], p.Device);
            using var position = Tensor.Zeros([1], p.Device);
            p.Backend.KeyValueWriteStored(zeros.Storage, stored.Storage, position.Storage, 1, count, count, row, type);
            return stored;
        }
    }

    /// <summary>One optimizer step over some values, their gradient and their moments as float32 (<paramref name="second"/> empty for an optimizer of one).</summary>
    public delegate void RowStep(Span<float> values, ReadOnlySpan<float> gradient, Span<float> first, Span<float> second);

    /// <summary>
    /// <see cref="Update"/> on the CPU in one pass: each thread widens a few rows' moments, steps them and stores them again
    /// while they are in its cache, with nothing of the parameter's size beside it. False where the device is another one, or
    /// where an app's kernel must be asked.
    /// </summary>
    public bool TryUpdateRows(Tensor p, RowStep step)
    {
        if (p.Backend is not CpuBackend { RunsOwnKernels: true } || p.Storage.Typed || p.Grad!.Storage.Typed)
        {
            return false;
        }

        float[] values = CpuBackend.D(p.Storage), gradient = CpuBackend.D(p.Grad.Storage);
        int words = _type.RowWords(_row), kept = checked((int)_type.ByteCount(_row));
        int together = kept == words * sizeof(float) ? Math.Max(1, ValuesAtOnce / _row) : 1;   // rows with no bytes between them: one call for all
        int start = 0;
        foreach (var (stored, scales) in _parts)
        {
            int from = start, rows = stored[0].Shape[0], count = Math.Min(rows * _row, p.Size - from);
            float[] scale = CpuBackend.D(scales.Storage);
            float[][] codes = Array.ConvertAll(stored, t => CpuBackend.D(t.Storage));
            HostParallel.For(rows, Math.Max(1, ValuesAThread / _row), (first, last) =>
            {
                int most = together * _row;
                float[] rented = ArrayPool<float>.Shared.Rent(codes.Length * most);
                try
                {
                    for (int r = first; r < last; r += together)
                    {
                        int some = Math.Min(together, last - r), size = some * _row, at = from + r * _row;
                        for (int k = 0; k < codes.Length; k++)
                        {
                            var moment = rented.AsSpan(k * most, size);
                            _type.Decode(MemoryMarshal.AsBytes(codes[k].AsSpan(r * words, some * words)), moment);
                            for (int i = 0; i < some; i++)
                            {
                                Multiply(moment.Slice(i * _row, _row), scale[k * rows + r + i]);
                            }
                        }

                        int stepped = Math.Min(size, from + count - at);   // the last row may be past the parameter's end: zeros
                        step(values.AsSpan(at, stepped), gradient.AsSpan(at, stepped), rented.AsSpan(0, stepped), codes.Length > 1 ? rented.AsSpan(most, stepped) : default);
                        for (int k = 0; k < codes.Length; k++)
                        {
                            var moment = rented.AsSpan(k * most, size);
                            for (int i = 0; i < some; i++)
                            {
                                var row = moment.Slice(i * _row, _row);
                                float mean = scale[k * rows + r + i] = MeanMagnitude(row);
                                Multiply(row, 1f / MathF.Max(mean, SmallestNormal));
                            }

                            var bytes = MemoryMarshal.AsBytes(codes[k].AsSpan(r * words, some * words));
                            _type.Write(moment, bytes, default, BlockWriters.StepEffort);   // as the operations write it
                            bytes[(some == 1 ? kept : bytes.Length)..].Clear();
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(rented);
                }
            });

            start += count;
        }

        return true;
    }

    private const int ValuesAtOnce = 4096;                                  // widened at once by a thread: two moments in half an L1 cache
    private const int ValuesAThread = 1 << 14;                              // fewer do not pay for another thread

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Multiply(Span<float> row, float by)
    {
        var vectors = MemoryMarshal.Cast<float, Vector<float>>(row);
        for (int i = 0; i < vectors.Length; i++)
        {
            vectors[i] *= by;
        }

        for (int i = vectors.Length * Vector<float>.Count; i < row.Length; i++)
        {
            row[i] *= by;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MeanMagnitude(ReadOnlySpan<float> row)
    {
        var vectors = MemoryMarshal.Cast<float, Vector<float>>(row);
        var sums = Vector<float>.Zero;
        foreach (var vector in vectors)
        {
            sums += Vector.Abs(vector);
        }

        float sum = Vector.Sum(sums);
        for (int i = vectors.Length * Vector<float>.Count; i < row.Length; i++)
        {
            sum += MathF.Abs(row[i]);
        }

        return sum / row.Length;
    }

    /// <summary>
    /// Updates <paramref name="p"/> part by part: <paramref name="step"/> gets a part's values, its gradient, its moments as
    /// float32 and its length, steps them in place and gives the moments to store.
    /// </summary>
    public void Update(Tensor p, Func<Storage, Storage, Tensor[], int, Tensor[]> step)
    {
        var backend = p.Backend;
        int start = 0;
        foreach (var (stored, scales) in _parts)
        {
            using var scope = new TensorScope();
            int rows = stored[0].Shape[0], count = Math.Min(rows * _row, p.Size - start);
            Tensor[] moments = [.. stored.Select((s, k) => Read(s, scales, k * rows))];
            if (count == p.Size)
            {
                moments = step(p.Storage, p.Grad!.Storage, moments, count);
            }
            else
            {
                Tensor values = Tensor.Empty([count], p.Device), gradient = Tensor.Empty([count], p.Device);
                backend.Copy2D(p.Storage, start, count, values.Storage, 0, count, 1, count, accumulate: false);
                backend.Copy2D(p.Grad!.Storage, start, count, gradient.Storage, 0, count, 1, count, accumulate: false);
                moments = step(values.Storage, gradient.Storage, moments, count);
                backend.Copy2D(values.Storage, 0, count, p.Storage, start, count, 1, count, accumulate: false);
            }

            for (int k = 0; k < stored.Length; k++)
            {
                Write(moments[k], stored[k], scales, k * rows);
            }

            start += count;
        }

        // The part's rows widened, each multiplied by its scale (`at`: the moment's first scale).
        Tensor Read(Tensor stored, Tensor scales, int at)
        {
            int rows = stored.Shape[0];
            var x = Tensor.Empty([rows, _row], p.Device);
            backend.KeyValueExpandStored(stored.Storage, x.Storage, rows, _row, _type);
            return x * scales.Narrow(0, at, rows).Expand(rows, _row);
        }

        void Write(Tensor x, Tensor stored, Tensor scales, int at)
        {
            int rows = stored.Shape[0];
            var size = x.Abs().Mean(1, keepDim: true);                        // no host read: the scales stay on the device
            backend.Copy2D(size.Storage, 0, 1, scales.Storage, at, 1, rows, 1, accumulate: false);
            using var position = Tensor.Zeros([1], p.Device);
            backend.KeyValueWriteStored((x * size.Maximum(SmallestNormal).Pow(-1f).Expand(rows, _row)).Storage, stored.Storage, position.Storage, 1, rows, rows, _row, _type);
        }
    }

    /// <summary>The moments as saved values "type.name.index" (one name a moment) and "type.scales.index", the parts joined, since another run may cut them elsewhere.</summary>
    public void Save(Dictionary<string, OptimizerStateValue> state, int index, params ReadOnlySpan<string> names)
    {
        for (int k = 0; k < names.Length; k++)
        {
            int moment = k;
            state[Key(_type, names[k], index)] = Joined([.. _parts.Select(p => p.Stored[moment])]);
        }

        // The first moment's scales over every part, then the second's: no trace of how this run cut the parts.
        int rows = _parts.Sum(p => p.Stored[0].Shape[0]);
        var scales = new float[names.Length * rows];
        int start = 0;
        foreach (var (stored, part) in _parts)
        {
            int count = stored[0].Shape[0];
            var own = part.ToArray();
            for (int k = 0; k < names.Length; k++)
            {
                own.AsSpan(k * count, count).CopyTo(scales.AsSpan(k * rows + start));
            }

            start += count;
        }

        state[Key(_type, "scales", index)] = new([scales.Length, 1], scales);

        static OptimizerStateValue Joined(Tensor[] parts)
        {
            var values = new float[parts.Sum(t => t.Size)];
            int at = 0;
            foreach (var part in parts)
            {
                part.CopyTo(values.AsSpan(at, part.Size));
                at += part.Size;
            }

            return new([parts.Sum(t => t.Shape[0]), parts[0].Shape[1]], values);
        }
    }

    /// <summary>Whether <paramref name="state"/> holds parameter <paramref name="index"/>'s moments in <paramref name="type"/>.</summary>
    /// <param name="state">The saved state.</param>
    /// <param name="type">The optimizer's type.</param>
    /// <param name="index">The parameter's index.</param>
    /// <param name="name">A moment's name.</param>
    /// <param name="plain">Whether float32 moments under the plain name are the optimizer's own (a small parameter).</param>
    /// <exception cref="ArgumentException">It holds them in another type.</exception>
    public static bool Holds(IReadOnlyDictionary<string, OptimizerStateValue> state, ElementType type, int index, string name, bool plain)
    {
        if (state.ContainsKey(Key(type, name, index)))
        {
            return true;
        }

        string own = $"{name}.{index}";
        var other = state.Keys.Where(k => k.EndsWith("." + own, StringComparison.Ordinal) || !plain && k == own).ToList();
        return other.Count == 0 ? false
            : throw new ArgumentException($"The saved optimizer state holds parameter {index}'s moments in another type than {type.Name}: it holds {string.Join(", ", other)}.", nameof(state));
    }

    /// <summary>Loads what <see cref="Save"/> wrote.</summary>
    public void Load(IReadOnlyDictionary<string, OptimizerStateValue> state, int index, params ReadOnlySpan<string> names)
    {
        int words = _parts[0].Stored[0].Shape[1], rows = _parts.Sum(part => part.Stored[0].Shape[0]);
        for (int k = 0; k < names.Length; k++)
        {
            var values = Saved(Key(_type, names[k], index), rows, words);
            int at = 0;
            foreach (var (stored, _) in _parts)
            {
                stored[k].Load(values.AsSpan(at, stored[k].Size).ToArray());
                at += stored[k].Size;
            }
        }

        var scales = Saved(Key(_type, "scales", index), names.Length * rows, 1);
        int start = 0;
        foreach (var (stored, part) in _parts)
        {
            int count = stored[0].Shape[0];
            var own = new float[part.Size];
            for (int k = 0; k < names.Length; k++)
            {
                scales.AsSpan(k * rows + start, count).CopyTo(own.AsSpan(k * count));
            }

            part.Load(own);
            start += count;
        }

        float[] Saved(string name, int height, int width) =>
            state.TryGetValue(name, out var value) && value.Shape.SequenceEqual([height, width]) && value.Values.Length == height * width ? value.Values
                : throw new ArgumentException($"The saved optimizer state '{name}' {(value is null ? "is missing" : $"has shape [{string.Join(", ", value.Shape)}]")}, not [{height}, {width}] "
                    + "(another block or row length than it was saved with?).", nameof(state));
    }

    public void Dispose()
    {
        foreach (var (stored, scales) in _parts)
        {
            foreach (var t in stored)
            {
                t.Dispose();
            }

            scales.Dispose();
        }
    }

    private static string Key(ElementType type, string name, int index) => $"{type.Name}.{name}.{index}";
}
