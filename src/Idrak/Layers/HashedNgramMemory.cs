// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// A memory of what the last few tokens say together: each run of 2, 3, .. tokens that ends at a position names, by several
/// hashes, rows of one large table (<see cref="HashedNgrams"/>); their vectors side by side are projected to a value every
/// stream of the flow shares and to a key per stream, a stream takes as much of the value as its key agrees with it, and a
/// causal convolution per channel, <see cref="HashedNgrams.Longest"/> positions between its taps, adds what the positions before took.
/// <para>
/// The table is read by rows on the host (<see cref="IRowTable"/>) and only the rows' vectors go to the device, so it takes no
/// device memory; it does not train. A cached pass keeps the last tokens and the convolution's last inputs in the context, and
/// a recorded step takes the rows' vectors as an input written before each replay (<see cref="IStepInput"/>). A row padded on
/// the left starts at its own first token, as if nothing were before it.
/// </para>
/// </summary>
public sealed class HashedNgramMemory : TokenMemory, INamedWeights, INamedTables, IStepInput
{
    // The smallest agreement a stream's gate is computed from.
    private const float LeastAgreement = 1e-6f;

    private readonly Module _key, _value;
    private readonly SharedInput _read;
    private readonly int _streams;
    private readonly float _epsilon, _offset;
    private Tensor _keyGain, _flowGain, _inputGain, _taps;

    /// <summary>Creates the memory from its parts, which it takes ownership of.</summary>
    /// <param name="ngrams">What names the rows of a position.</param>
    /// <param name="table">The table: as many rows as <paramref name="ngrams"/> names, or more.</param>
    /// <param name="key">"key": [heads · table width] → [streams · dim].</param>
    /// <param name="value">"value": [heads · table width] → [dim].</param>
    /// <param name="keyGain">"key_norm" [streams · dim]: the gain of the keys' RMS normalization, a stream at a time.</param>
    /// <param name="flowGain">"flow_norm" [streams · dim]: that of the flow the keys are compared with.</param>
    /// <param name="inputGain">"taps_norm" [streams · dim]: that of what the convolution reads.</param>
    /// <param name="taps">"taps": the convolution's [kernel, streams · dim], the oldest position's first.</param>
    /// <param name="streams">Streams side by side in the flow.</param>
    /// <param name="epsilon">Added to the mean squares the normalizations divide by the root of.</param>
    /// <param name="offset">Added to their gains.</param>
    /// <exception cref="ArgumentException">Parts whose sizes do not agree.</exception>
    public HashedNgramMemory(HashedNgrams ngrams, IRowTable table, Module key, Module value, Tensor keyGain, Tensor flowGain, Tensor inputGain, Tensor taps, int streams,
        float epsilon, float offset)
    {
        ArgumentNullException.ThrowIfNull(ngrams);
        ArgumentNullException.ThrowIfNull(table);
        int width = keyGain.Size;
        if (table.Rows < ngrams.Rows || flowGain.Size != width || inputGain.Size != width || taps.Rank != 2 || taps.Shape[1] != width || streams < 1 || width % streams != 0)
        {
            throw new ArgumentException($"A memory of {ngrams} over {streams} streams takes a table of {ngrams.Rows} rows, gains of one size and taps [kernel, that size]; got {table.Rows} rows, "
                + $"gains of {width}, {flowGain.Size} and {inputGain.Size} and taps {Tensor.FormatShape(taps.Shape)}.", nameof(ngrams));
        }

        (Ngrams, Table, _key, _value, _streams, _epsilon, _offset) = (ngrams, table, key, value, streams, epsilon, offset);
        (_keyGain, _flowGain, _inputGain, _taps) = (keyGain, flowGain, inputGain, taps);
        (key.Name, value.Name) = ("key", "value");
        _read = new SharedInput(key, value);
    }

    /// <summary>What names the rows of a position.</summary>
    public HashedNgrams Ngrams { get; }

    /// <summary>The table the rows are read from.</summary>
    public IRowTable Table { get; }

    /// <summary>The rows of each part the table is stored in ("table.i.weight"), in order; one part unless said otherwise.</summary>
    public IReadOnlyList<int> TableParts { get => field ?? [checked((int)Ngrams.Rows)]; init; }

    /// <summary>Positions the convolution reads: a step's own and those before it, <see cref="HashedNgrams.Longest"/> apart.</summary>
    public int Kernel => _taps.Shape[0];

    /// <inheritdoc />
    public override Tensor Recall(Tensor flow, ReadOnlySpan<int> tokens, DecodingContext? context)
    {
        ArgumentNullException.ThrowIfNull(flow);
        int n = flow.Shape[0], t = flow.Shape[1], width = flow.Shape[2], size = width / _streams;
        bool recorded = ComputeGraph.IsCapturing && context is not null;
        if (width != _taps.Shape[1] || tokens.Length != (recorded ? 0 : n * t))
        {
            throw new ArgumentException($"A flow {Tensor.FormatShape(flow.Shape)} and {tokens.Length} tokens; the memory takes [batch, steps, {_taps.Shape[1]}] and a token for each position.", nameof(flow));
        }

        if (PackedSequences.Current is { } packing && packing.Matches(n, t))
        {
            throw new NotSupportedException("A memory of the last tokens reads along a row: sequences packed in one row would read each other's. Give each a row of its own.");
        }

        int named = Ngrams.Heads * Table.Width;
        var vectors = recorded ? context!.InputFor(this, checked(t * named)).Reshape(n, t, named) : Vectors(tokens, n, t, context, flow.Device);
        var read = _read.Forward(vectors);
        var agreement = (read[0].RmsNormGroups(_keyGain, _streams, _epsilon, _offset) * flow.RmsNormGroups(_flowGain, _streams, _epsilon, _offset))
            .Reshape(n, t, _streams, size).Sum(3) * (1f / MathF.Sqrt(size));
        var gate = (agreement.Abs().Maximum(LeastAgreement).Sqrt() * agreement.Sign()).Sigmoid();
        var taken = Streams.Spread(read[1], gate);

        int before = (Kernel - 1) * Ngrams.Longest;
        var history = context is not null && before > 0 ? context.StateFor(this, "history", before * width) : Tensor.Empty([n, before * width], flow.Device, zeroed: true, track: false);
        try
        {
            var input = RowPadding.Zeroed(taken.RmsNormGroups(_inputGain, _streams, _epsilon, _offset), context);
            return taken + input.CausalDepthwise(_taps, history, Ngrams.Longest, silu: true);
        }
        finally
        {
            if (context is null || before == 0)
            {
                history.Dispose();
            }
        }
    }

    /// <inheritdoc />
    void IStepInput.Fill(ReadOnlySpan<int> tokens, Span<float> values, DecodingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        Read(tokens, context.Batch, tokens.Length / context.Batch, context, values);
    }

    // The vectors of each position's rows side by side, [batch, steps, heads · table width], read on the host.
    private Tensor Vectors(ReadOnlySpan<int> tokens, int n, int t, DecodingContext? context, Device device)
    {
        int named = Ngrams.Heads * Table.Width, values = checked(n * t * named);
        float[] vectors = ArrayPool<float>.Shared.Rent(values);
        try
        {
            Read(tokens, n, t, context, vectors.AsSpan(0, values));
            return Tensor.From(vectors.AsSpan(0, values), [n, t, named], device);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(vectors);
        }
    }

    // Vectors' values into `vectors`, the context's last tokens moved on.
    private void Read(ReadOnlySpan<int> tokens, int n, int t, DecodingContext? context, Span<float> vectors)
    {
        int heads = Ngrams.Heads, earlier = Ngrams.Longest - 1, run = earlier + t;
        int[] line = ArrayPool<int>.Shared.Rent(run);
        long[] rows = ArrayPool<long>.Shared.Rent(checked(n * t * heads));
        try
        {
            // The tokens before the pass, kept one above themselves: 0 is none, which reads as an end.
            var kept = context?.StateFor(this, "tokens", earlier, Device.Cpu);
            float[]? last = kept?.ToArray();
            for (int b = 0; b < n; b++)
            {
                var history = line.AsSpan(0, run);
                for (int i = 0; i < earlier; i++)
                {
                    history[i] = last is null || last[b * earlier + i] == 0f ? Ngrams.End : (int)last[b * earlier + i] - 1;
                }

                tokens.Slice(b * t, t).CopyTo(history[earlier..]);
                int padding = context?.RowStarts is { } starts ? Math.Clamp(starts[b] - context.Length, 0, t) : 0;
                history.Slice(earlier, padding).Fill(Ngrams.End);           // before the row's start: nothing
                Ngrams.RowsOf(history, rows.AsSpan(b * t * heads, t * heads));
                if (last is not null)
                {
                    for (int i = 0; i < earlier; i++)
                    {
                        last[b * earlier + i] = history[t + i] + 1;
                    }
                }
            }

            Table.Read(rows.AsSpan(0, n * t * heads), vectors);
            kept?.Load(last);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(line);
            ArrayPool<long>.Shared.Return(rows);
        }
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [_key, _value];

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => base.Parameters().Concat([_keyGain, _flowGain, _inputGain, _taps]);

    /// <inheritdoc />
    /// <remarks>The table stays on the host.</remarks>
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        (_keyGain, _flowGain, _inputGain, _taps) = (MoveTensor(_keyGain, device), MoveTensor(_flowGain, device), MoveTensor(_inputGain, device), MoveTensor(_taps, device));
    }

    /// <inheritdoc />
    /// <remarks>"key_norm", "flow_norm", "taps_norm" and "taps" (the projections name their own; the table is read, not saved).</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() =>
        [("key_norm", _keyGain), ("flow_norm", _flowGain), ("taps_norm", _inputGain), ("taps", _taps)];

    /// <inheritdoc />
    IEnumerable<NamedTablePart> INamedTables.NamedTables()
    {
        long first = 0;
        for (int i = 0; i < TableParts.Count; i++)
        {
            yield return new NamedTablePart(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"table.{i}.weight"), Table, first, TableParts[i]);
            first += TableParts[i];
        }
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        Table.Dispose();
        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"HashedNgramMemory({Ngrams}, table {Table.Rows} x {Table.Width} {Table.Format})";
}

/// <summary>
/// Names rows of a table after the last tokens of a sequence: for each run length from 2 to <see cref="Longest"/>, the run that
/// ends at a position is mixed into one number (each token times an odd multiplier of its place, the products combined by
/// exclusive or), and each of <see cref="HeadsPerRun"/> heads takes it modulo a prime of its own as a row of its part of the
/// table. A token at or before the last end token counts as the end token, so a run never reads across the start of a text.
/// </summary>
public sealed class HashedNgrams
{
    private readonly long[] _multipliers, _sizes, _offsets;

    /// <summary>Creates the hashes.</summary>
    /// <param name="vocabulary">The token ids are below it.</param>
    /// <param name="longest">The longest run, in tokens (at least 2).</param>
    /// <param name="headsPerRun">Heads for each run length.</param>
    /// <param name="leastRows">Each head has the rows of a prime from here up, a different one each.</param>
    /// <param name="multiple">The table's rows are rounded up to a multiple of this.</param>
    /// <param name="seed">What the multipliers are drawn from.</param>
    /// <param name="index">Which memory of the model this is, from 0: each has multipliers and primes of its own.</param>
    /// <param name="end">The token a text ends with.</param>
    /// <exception cref="ArgumentOutOfRangeException">A setting out of range.</exception>
    public HashedNgrams(int vocabulary, int longest, int headsPerRun, int leastRows, int multiple, long seed, int index, int end)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vocabulary, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(vocabulary, 1 << 24);     // a context keeps ids as float32 values
        ArgumentOutOfRangeException.ThrowIfLessThan(longest, 2);
        ArgumentOutOfRangeException.ThrowIfLessThan(headsPerRun, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(leastRows, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(multiple, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        (Longest, HeadsPerRun, End) = (longest, headsPerRun, end);
        _multipliers = Multipliers(vocabulary, longest, seed, index);
        _sizes = new long[Heads];
        _offsets = new long[Heads];
        long prime = leastRows - 1L, total = 0;
        for (int skipped = 0; skipped < index * Heads; skipped++)
        {
            prime = PrimeAfter(prime);
        }

        for (int h = 0; h < Heads; h++)
        {
            prime = PrimeAfter(prime);
            (_sizes[h], _offsets[h]) = (prime, total);
            total += prime;
        }

        Rows = (total + multiple - 1) / multiple * multiple;
    }

    /// <summary>Creates the hashes from what they are computed with, for a table stored beside it.</summary>
    /// <param name="headsPerRun">Heads for each run length.</param>
    /// <param name="end">The token a text ends with.</param>
    /// <param name="multipliers">What a run's tokens are multiplied by, its last token's first: as many as the longest run has tokens.</param>
    /// <param name="sizes">Rows each head chooses among, the shortest run's heads first.</param>
    /// <param name="offsets">Each head's first row.</param>
    /// <param name="rows">Rows of the table, at least up to the last head's last one.</param>
    /// <exception cref="ArgumentException">Counts that do not agree, or a head whose rows are not in the table.</exception>
    public HashedNgrams(int headsPerRun, int end, ReadOnlySpan<long> multipliers, ReadOnlySpan<long> sizes, ReadOnlySpan<long> offsets, long rows)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(headsPerRun, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(multipliers.Length, 2, nameof(multipliers));
        (Longest, HeadsPerRun, End, Rows) = (multipliers.Length, headsPerRun, end, rows);
        (_multipliers, _sizes, _offsets) = (multipliers.ToArray(), sizes.ToArray(), offsets.ToArray());
        if (sizes.Length != Heads || offsets.Length != Heads)
        {
            throw new ArgumentException($"{sizes.Length} sizes and {offsets.Length} offsets for {Heads} heads ({headsPerRun} for each run of 2 to {Longest} tokens).", nameof(sizes));
        }

        for (int h = 0; h < Heads; h++)
        {
            if (sizes[h] < 1 || offsets[h] < 0 || offsets[h] > rows - sizes[h])
            {
                throw new ArgumentException($"Head {h} takes {sizes[h]} rows from row {offsets[h]} of a table of {rows}.", nameof(offsets));
            }
        }
    }

    /// <summary>Whether <paramref name="other"/> names the same rows of a table of the same size for any tokens.</summary>
    public bool NamesSameRows(HashedNgrams other)
    {
        ArgumentNullException.ThrowIfNull(other);
        return (HeadsPerRun, End, Rows) == (other.HeadsPerRun, other.End, other.Rows) && _multipliers.AsSpan().SequenceEqual(other._multipliers)
            && _sizes.AsSpan().SequenceEqual(other._sizes) && _offsets.AsSpan().SequenceEqual(other._offsets);
    }

    /// <summary>The longest run, in tokens.</summary>
    public int Longest { get; }

    /// <summary>Heads for each run length.</summary>
    public int HeadsPerRun { get; }

    /// <summary>Rows a position names.</summary>
    public int Heads => (Longest - 1) * HeadsPerRun;

    /// <summary>The token a text ends with.</summary>
    public int End { get; }

    /// <summary>Rows of the table, its rounding included.</summary>
    public long Rows { get; }

    // What a run is hashed with, as a checkpoint may keep it beside the table: the multipliers of its tokens, and each head's
    // number of rows and first row.
    internal (long[] Multipliers, long[] Sizes, long[] Offsets) Hashes => (_multipliers, _sizes, _offsets);

    /// <summary>
    /// The rows of each position of a run of tokens after its first <see cref="Longest"/> - 1, which are the ones before it (the
    /// end token where there is none): <see cref="Heads"/> of them a position, the shortest run's first.
    /// </summary>
    /// <param name="tokens">The tokens before the run, then the run's.</param>
    /// <param name="rows">Where the rows go.</param>
    /// <exception cref="ArgumentException">Spans whose lengths do not agree.</exception>
    public void RowsOf(ReadOnlySpan<int> tokens, Span<long> rows)
    {
        int earlier = Longest - 1, count = tokens.Length - earlier;
        if (count < 0 || rows.Length != count * Heads)
        {
            throw new ArgumentException($"{tokens.Length} tokens, {earlier} of them before the run, into {rows.Length} rows of {Heads} a position.", nameof(rows));
        }

        for (int i = 0; i < count; i++)
        {
            int at = earlier + i, row = i * Heads;
            long mixed = unchecked(tokens[at] * _multipliers[0]);
            bool ended = false;
            for (int back = 1; back <= earlier; back++)
            {
                int token = tokens[at - back];
                ended |= token == End;                                     // it, and all before it, belong to another text
                mixed ^= unchecked((ended ? End : token) * _multipliers[back]);
                for (int h = 0; h < HeadsPerRun; h++, row++)
                {
                    int head = (back - 1) * HeadsPerRun + h;
                    long size = _sizes[head], rest = mixed % size;
                    rows[row] = (rest < 0 ? rest + size : rest) + _offsets[head];
                }
            }
        }
    }

    // An odd multiplier for each place of a run, small enough that a token's product with it does not overflow twice over.
    private static long[] Multipliers(int vocabulary, int longest, long seed, int index)
    {
        const ulong Step = 0x9E3779B97F4A7C15;
        const long PerIndex = 10007;
        ulong half = Math.Max(1UL, (ulong)(long.MaxValue / vocabulary) / 2);
        var multipliers = new long[longest];
        for (int i = 0; i < longest; i++)
        {
            ulong value = unchecked((ulong)(seed + PerIndex * index) + Step * (ulong)(i + 1));
            multipliers[i] = (long)(2 * (Mixed(value) % half) + 1);
        }

        return multipliers;

        // The splitmix64 generator's output for a state.
        static ulong Mixed(ulong value)
        {
            unchecked
            {
                value += Step;
                value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9;
                value = (value ^ (value >> 27)) * 0x94D049BB133111EB;
                return value ^ (value >> 31);
            }
        }
    }

    private static long PrimeAfter(long value)
    {
        do
        {
            value++;
        }
        while (!IsPrime(value));

        return value;
    }

    private static bool IsPrime(long value)
    {
        if (value < 4)
        {
            return value > 1;
        }

        if (value % 2 == 0)
        {
            return false;
        }

        for (long divisor = 3; divisor * divisor <= value; divisor += 2)
        {
            if (value % divisor == 0)
            {
                return false;
            }
        }

        return true;
    }

    /// <inheritdoc />
    public override string ToString() => $"runs of 2 to {Longest} tokens, {HeadsPerRun} hashes each";
}
