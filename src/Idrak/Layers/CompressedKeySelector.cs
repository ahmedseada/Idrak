// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Chooses the positions a query reads by runs of <see cref="Ratio"/> consecutive ones: each position gets a small key, a run
/// the mean of its keys, normalized and rotated by its first position; a query's own small heads score every whole run before
/// it (the products below zero count as zero) and it reads the best runs, <see cref="Budget"/> positions together, and
/// besides them the positions after the last whole run, its own included. Runs of one score are taken from the earliest. A
/// sequence of at most <see cref="Budget"/> positions is read whole.
/// <para>
/// A cached pass keeps the runs' keys and the last, unfinished run's in the context, from its first step on. The scores are
/// computed on the device and the runs chosen on the host.
/// </para>
/// </summary>
public sealed class CompressedKeySelector : KeySelector, IHostRoundTrip
{
    private readonly Module _projection, _queryNorm, _keyNorm;
    private readonly RopeSettings? _rope;
    private readonly int _heads, _size, _ropeSize, _maxPositions;
    private RopeTable? _turns;

    /// <summary>Creates the selector from its parts, which it takes ownership of.</summary>
    /// <param name="projection">"qk": [dim] → [(heads + 1) · size], the query heads' values, then the key's.</param>
    /// <param name="queryNorm">"q_norm": the normalization of each query head's values.</param>
    /// <param name="keyNorm">"k_norm": the normalization of a run's mean key.</param>
    /// <param name="heads">Query heads.</param>
    /// <param name="size">Values of a query head and of a key.</param>
    /// <param name="budget">Positions read besides the unfinished run: a multiple of <paramref name="ratio"/>.</param>
    /// <param name="ratio">Positions of a run.</param>
    /// <param name="rope">The attention's rotary embedding, or null for none.</param>
    /// <param name="ropeSize">The head size <paramref name="rope"/>'s frequencies are for (the attention's).</param>
    /// <param name="maxPositions">The longest sequence.</param>
    /// <param name="device">Where the layer is.</param>
    /// <exception cref="ArgumentException">A budget that is not whole runs.</exception>
    public CompressedKeySelector(Module projection, Module queryNorm, Module keyNorm, int heads, int size, int budget, int ratio, RopeSettings? rope, int ropeSize,
        int maxPositions, Device device)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(heads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(size, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(ratio, 1);
        if (budget < ratio || budget % ratio != 0)
        {
            throw new ArgumentException($"A budget of {budget} positions is not whole runs of {ratio}.", nameof(budget));
        }

        (_projection, _queryNorm, _keyNorm, _heads, _size, Budget, Ratio) = (projection, queryNorm, keyNorm, heads, size, budget, ratio);
        (_rope, _ropeSize, _maxPositions) = (rope, ropeSize, maxPositions);
        (projection.Name, queryNorm.Name, keyNorm.Name) = ("qk", "q_norm", "k_norm");
        if (rope is not null)
        {
            _turns = RopeTable.Acquire(rope, ropeSize, device);
            if (2 * _turns.Half > size)
            {
                int turned = 2 * _turns.Half;
                _turns.Release();
                throw new ArgumentException($"The rotary embedding turns {turned} values of a head; the selector's have {size}.", nameof(size));
            }
        }
    }

    /// <inheritdoc />
    public override int Budget { get; }

    /// <inheritdoc />
    /// <remarks>A context of at most <see cref="Budget"/> positions is read whole: nothing is scored, chosen or kept.</remarks>
    bool IHostRoundTrip.RoundTrips(Backend backend, DecodingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        return context.Capacity > Budget;
    }

    /// <summary>Positions of a run.</summary>
    public int Ratio { get; }

    /// <inheritdoc />
    public override KeyChoice? Select(Tensor input, DecodingContext? context)
    {
        ArgumentNullException.ThrowIfNull(input);
        int n = input.Shape[0], t = input.Shape[1], before = context?.Length ?? 0, total = before + t;
        if (context is null && total <= Budget)
        {
            return null;
        }

        var projected = _projection.Forward(input);
        var added = projected.Narrow(2, _heads * _size, _size);
        int open = before % Ratio, first = before / Ratio, runs = (open + t) / Ratio, left = open + t - runs * Ratio;
        Tensor? kept = context is null || Ratio == 1 ? null : context.StateFor(this, "open", (Ratio - 1) * _size);
        var row = open == 0 ? added : Tensor.Concat([kept!.Narrow(1, 0, open * _size).Reshape(n, open, _size), added], 1);
        Tensor? made = runs == 0 ? null : Runs(row.Narrow(1, 0, runs * Ratio), first, runs);
        Tensor all;
        if (context is null)
        {
            all = made!;                                                   // a whole pass: every run is in it
        }
        else
        {
            all = context.RowsFor(this, "runs", _size, Ratio);
            if (made is not null)
            {
                all.Backend.Copy2D(made.Storage, 0, runs * _size, all.Storage, first * _size, all.Shape[1] * _size, n, runs * _size, accumulate: false);
            }

            if (left > 0 && kept is not null)
            {
                var rest = row.Narrow(1, runs * Ratio, left).Contiguous();
                kept.Backend.Copy2D(rest.Storage, 0, left * _size, kept.Storage, 0, (Ratio - 1) * _size, n, left * _size, accumulate: false);
            }
        }

        if (total <= Budget)
        {
            return null;
        }

        var queries = Turned(_queryNorm.Forward(projected.Narrow(2, 0, _heads * _size).Reshape(n, t, _heads, _size)), before, 1);
        int whole = total / Ratio;
        return new Choice(this, queries, all.Shape[1] == whole ? all : all.Narrow(1, 0, whole), before);
    }

    // The keys of `count` runs of `rows` [batch, count · ratio, size], the first of them run `first` of the sequence: [batch, count, size].
    private Tensor Runs(Tensor rows, int first, int count)
    {
        int n = rows.Shape[0];
        var means = Ratio == 1 ? rows : rows.Reshape(n, count, Ratio, _size).Mean(2);
        return Turned(_keyNorm.Forward(means).Reshape(n, count, 1, _size), first * Ratio, Ratio).Reshape(n, count, _size);
    }

    // x [batch, steps, heads, size] rotated: step i stands at position first + i · stride.
    private Tensor Turned(Tensor x, int first, int stride)
    {
        if (_rope is null)
        {
            return x;
        }

        int steps = x.Shape[1], last = first + (steps - 1) * stride;
        if (last >= _maxPositions)
        {
            throw new ArgumentException($"Position {last} is past the {_maxPositions} the model was built for.");
        }

        var positions = new float[steps];
        for (int i = 0; i < steps; i++)
        {
            positions[i] = first + i * stride;
        }

        var (cos, sin) = _turns!.Rows(last + 1, _maxPositions);
        return x.Rope(cos, sin, Tensor.From(positions, [steps], x.Device), _turns.Half, _rope.Interleaved);
    }

    // The runs each query reads, chosen when its mask is asked for.
    private sealed class Choice(CompressedKeySelector selector, Tensor queries, Tensor runs, int before) : KeyChoice
    {
        private const float Closed = -1e9f;                                // what the library's masks add

        public override Tensor Mask(int first, int count, int keys)
        {
            int n = queries.Shape[0], heads = selector._heads, size = selector._size, whole = runs.Shape[1], ratio = selector.Ratio, most = selector.Budget / ratio;
            var q = queries.Narrow(1, first, count).Permute(0, 2, 1, 3).Reshape(n, heads * count, size);
            var scores = q.MatMul(runs, transposeB: true).Relu().Reshape(n, heads, count, whole).Sum(1);
            float[] scored = scores.ToArray(), mask = GC.AllocateUninitializedArray<float>(checked(n * count * keys));
            HostParallel.For(n * count, Math.Max(1, (1 << 16) / Math.Max(1, keys)), (from, to) =>
            {
                float[] scratch = ArrayPool<float>.Shared.Rent(Math.Max(1, whole));
                try
                {
                    for (int r = from; r < to; r++)
                    {
                        int position = before + first + r % count, complete = (position + 1) / ratio;
                        var row = mask.AsSpan(r * keys, keys);
                        row.Fill(Closed);
                        Open(scored.AsSpan(r * whole, complete), most, ratio, row, scratch);
                        row[(complete * ratio)..(position + 1)].Clear();   // the unfinished run, the query's own position with it
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(scratch);
                }
            });
            return Tensor.From(mask, [n, count, keys], queries.Device);
        }

        // Clears the positions of the `most` best runs of `scores` in `row`, the earliest first among equals.
        private static void Open(ReadOnlySpan<float> scores, int most, int ratio, Span<float> row, float[] scratch)
        {
            if (scores.Length <= most)
            {
                row[..(scores.Length * ratio)].Clear();
                return;
            }

            float least = Largest(scores, most, scratch, out int equals);
            for (int run = 0; run < scores.Length; run++)
            {
                bool taken = scores[run] > least || scores[run] == least && equals-- > 0;
                if (taken)
                {
                    row.Slice(run * ratio, ratio).Clear();
                }
            }
        }

        // The `most`-th largest score, and how many runs of exactly that score are among the `most`.
        private static float Largest(ReadOnlySpan<float> scores, int most, float[] scratch, out int equals)
        {
            var left = scratch.AsSpan(0, scores.Length);
            scores.CopyTo(left);
            int wanted = most - 1;                                         // from the largest
            while (left.Length > 1)
            {
                float pivot = Middle(left[0], left[left.Length / 2], left[^1]);
                int above = 0, same = 0, end = left.Length;
                for (int i = 0; i < end;)
                {
                    float value = left[i];
                    if (value > pivot)
                    {
                        (left[above], left[i]) = (value, left[above]);
                        above++;
                        i++;
                    }
                    else if (value == pivot)
                    {
                        same++;
                        i++;
                    }
                    else
                    {
                        (left[i], left[--end]) = (left[end], value);
                    }
                }

                if (wanted < above)
                {
                    left = left[..above];
                }
                else if (wanted < above + same || same == 0)
                {
                    left = left[..1];
                    left[0] = pivot;
                }
                else
                {
                    wanted -= above + same;
                    left = left[end..];
                }
            }

            float least = left[0];
            int greater = 0;
            foreach (float score in scores)
            {
                greater += score > least ? 1 : 0;
            }

            equals = most - greater;
            return least;
        }

        private static float Middle(float a, float b, float c) => MathF.Max(MathF.Min(a, b), MathF.Min(MathF.Max(a, b), c));
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [_projection, _queryNorm, _keyNorm];

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        if (_turns is not null && _turns.Device != device)
        {
            _turns.Release();
            _turns = RopeTable.Acquire(_rope!, _ropeSize, device);
        }
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        _turns?.Release();
        _turns = null;
        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"CompressedKeySelector({_heads} heads of {_size}, the best runs of {Ratio} within {Budget} positions)";
}
