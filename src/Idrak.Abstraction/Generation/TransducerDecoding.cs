// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Abstraction.Generation;

/// <summary>The library's transducer decoders, registered in <see cref="TransducerDecoders"/> as "greedy" and "beam".</summary>
internal static class TransducerDecoding
{
    // The encoder steps "greedy" scores in its first run, and the most when it follows what it decoded.
    private const int FirstStepsAhead = 4, MostStepsAhead = 16;

    // The bank of a beam search is compacted once it holds this many times the rows its readings can need.
    private const int BankSlack = 4;

    /// <summary>
    /// The prediction network's outputs and states kept side by side, a row for each reading that has them: rows are read by
    /// index, new ones added after the last.
    /// </summary>
    private sealed class Bank : IDisposable
    {
        private Tensor[] _tensors = [];                                          // the outputs, then each state

        public int Rows { get; private set; }

        public Tensor Outputs => _tensors[0];

        /// <summary>Holds <paramref name="made"/> alone; the rows before are gone.</summary>
        public void Replace(in TransducerPrediction made, int rows)
        {
            Tensor[] tensors = [made.Output, .. made.States];
            Take(tensors);
            Rows = rows;
        }

        /// <summary>Adds <paramref name="made"/> after the rows held (after <paramref name="kept"/> of them when given): the first new row.</summary>
        public int Add(in TransducerPrediction made, int rows, int[]? kept = null)
        {
            var added = new Tensor[_tensors.Length];
            for (int i = 0; i < added.Length; i++)
            {
                var old = kept is null ? _tensors[i] : Tensor.GatherRows(_tensors[i], kept);
                added[i] = Tensor.Concat([old, i == 0 ? made.Output : made.States[i - 1]], 0);
            }

            int first = kept?.Length ?? Rows;
            Take(added);
            Rows = first + rows;
            return first;
        }

        /// <summary>Keeps <paramref name="rows"/> alone, in that order.</summary>
        public void Keep(int[] rows)
        {
            var kept = new Tensor[_tensors.Length];
            for (int i = 0; i < kept.Length; i++)
            {
                kept[i] = Tensor.GatherRows(_tensors[i], rows);
            }

            Take(kept);
            Rows = rows.Length;
        }

        /// <summary>The outputs of <paramref name="rows"/>: the tensor itself when they are all of them in order.</summary>
        public Tensor Output(ReadOnlySpan<int> rows) => InOrder(rows) ? _tensors[0] : Tensor.GatherRows(_tensors[0], rows.ToArray());

        /// <summary>The states of <paramref name="rows"/>.</summary>
        public Tensor[] States(ReadOnlySpan<int> rows)
        {
            var states = new Tensor[_tensors.Length - 1];
            bool all = InOrder(rows);
            int[] index = all ? [] : rows.ToArray();
            for (int i = 0; i < states.Length; i++)
            {
                states[i] = all ? _tensors[i + 1] : Tensor.GatherRows(_tensors[i + 1], index);
            }

            return states;
        }

        private bool InOrder(ReadOnlySpan<int> rows)
        {
            if (rows.Length != Rows)
            {
                return false;
            }

            for (int i = 0; i < rows.Length; i++)
            {
                if (rows[i] != i)
                {
                    return false;
                }
            }

            return true;
        }

        // The new tensors outlive the pass's scope; the old ones are released, but for one the model handed back as it was.
        private void Take(Tensor[] tensors)
        {
            foreach (var tensor in tensors)
            {
                TensorScope.Untrack(tensor);
            }

            foreach (var old in _tensors)
            {
                if (Array.IndexOf(tensors, old) < 0)
                {
                    old.Dispose();
                }
            }

            _tensors = tensors;
        }

        public void Dispose()
        {
            foreach (var tensor in _tensors)
            {
                tensor.Dispose();
            }

            _tensors = [];
            Rows = 0;
        }
    }

    /// <summary>
    /// The most likely class at each step: a blank goes on one step (or its duration, at least one), a label is written and the
    /// prediction network reads it, staying at its step (or going on its duration) until
    /// <see cref="TransducerDecodeOptions.MaxSymbolsPerStep"/> labels were written there. Each run of the joint network scores
    /// some steps ahead of every sequence, since a blank leaves the prediction as it is.
    /// </summary>
    public static IReadOnlyList<TransducerHypothesis>[] Greedy(ITransducerModel model, Tensor encoded, IReadOnlyList<int> lengths, TransducerDecodeOptions options)
    {
        int batch = encoded.Shape[0], steps = encoded.Shape[1], features = encoded.Shape[2], blank = model.Blank;
        int[] durations = [.. model.Durations];
        var written = new Written[batch];
        var active = new List<int>(batch);
        for (int n = 0; n < batch; n++)
        {
            written[n] = new Written();
            if (lengths[n] > 0)
            {
                active.Add(n);
            }
        }

        if (active.Count > 0)
        {
            using var bank = new Bank();
            using var outer = new TensorScope();
            var rows = encoded.Reshape(batch * steps, features).Contiguous();
            var row = new int[batch];                                            // each sequence's row in the bank
            using (new TensorScope())
            {
                bank.Replace(model.Predict(Filled(active.Count, model.StartLabel), model.Start(active.Count)), active.Count);
            }

            for (int i = 0; i < active.Count; i++)
            {
                row[active[i]] = i;
            }

            var at = new int[batch];
            var symbols = new int[batch];
            var emitted = new List<int>(batch);                                  // the sequences that wrote a label in this run
            var labels = new List<int>(batch);
            var predicted = new List<int>(batch);
            long gone = 0, wrote = 0;
            int guess = FirstStepsAhead;
            while (active.Count > 0)
            {
                using var scope = new TensorScope();
                int ahead = options.StepsAtOnce > 0 ? options.StepsAtOnce : guess, most = 1;
                long before = wrote;
                predicted.Clear();
                foreach (int n in active)
                {
                    most = Math.Max(most, lengths[n] - at[n]);
                    predicted.Add(row[n]);
                }

                ahead = Math.Min(ahead, most);
                var index = new int[active.Count * ahead];
                for (int i = 0; i < active.Count; i++)
                {
                    int n = active[i];
                    for (int j = 0; j < ahead; j++)
                    {
                        index[i * ahead + j] = n * steps + Math.Min(at[n] + j, lengths[n] - 1);
                    }
                }

                var scores = Join(model, Tensor.GatherRows(rows, index).Reshape(active.Count, ahead, features), bank.Output(CollectionsMarshal.AsSpan(predicted)));
                var (best, bestLog) = Top(scores, 0, model.Classes);
                var (longest, longestLog) = durations.Length == 0 ? ([], []) : Top(scores, model.Classes, durations.Length);

                emitted.Clear();
                labels.Clear();
                int left = 0;
                for (int i = 0; i < active.Count; i++)
                {
                    int n = active[i], first = at[n];
                    var into = written[n];
                    while (at[n] < lengths[n] && at[n] - first < ahead)
                    {
                        int cell = i * ahead + at[n] - first, label = best[cell], on = durations.Length == 0 ? 0 : durations[longest[cell]];
                        into.Score += bestLog[cell] + (durations.Length == 0 ? 0f : longestLog[cell]);
                        if (label == blank)
                        {
                            on = Math.Max(1, on);
                            (at[n], symbols[n]) = (at[n] + on, 0);
                            gone += on;
                            continue;
                        }

                        into.Add(label, at[n], on, bestLog[cell]);
                        wrote++;
                        if (on == 0 && ++symbols[n] >= options.MaxSymbolsPerStep)
                        {
                            (at[n], symbols[n]) = (at[n] + 1, 0);                 // enough at one step: go on
                        }
                        else if (on > 0)
                        {
                            (at[n], symbols[n]) = (at[n] + on, 0);
                            gone += on;
                        }

                        if (at[n] < lengths[n])
                        {
                            emitted.Add(n);
                            labels.Add(label);
                        }

                        break;                                                   // the prediction changes: the steps after are scored again
                    }

                    if (at[n] < lengths[n])
                    {
                        active[left++] = n;
                    }
                }

                // Nothing written: a pause, more of it is read at once. Else the steps a label takes so far.
                guess = wrote == before ? Math.Min(2 * guess, MostStepsAhead) : (int)Math.Clamp(1 + gone / wrote, 1, MostStepsAhead);
                active.RemoveRange(left, active.Count - left);
                if (emitted.Count == 0)
                {
                    continue;
                }

                predicted.Clear();
                foreach (int n in emitted)
                {
                    predicted.Add(row[n]);
                }

                var made = model.Predict(CollectionsMarshal.AsSpan(labels), bank.States(CollectionsMarshal.AsSpan(predicted)));
                if (emitted.Count == active.Count)
                {
                    bank.Replace(made, emitted.Count);
                    for (int i = 0; i < emitted.Count; i++)
                    {
                        row[emitted[i]] = i;
                    }

                    continue;
                }

                // The sequences that wrote nothing keep their rows, in front of the new ones.
                var kept = new int[active.Count - emitted.Count];
                int k = 0, e = 0;
                foreach (int n in active)
                {
                    if (e < emitted.Count && emitted[e] == n)
                    {
                        row[n] = kept.Length + e++;
                    }
                    else
                    {
                        kept[k] = row[n];
                        row[n] = k++;
                    }
                }

                bank.Add(made, emitted.Count, kept);
            }
        }

        return [.. written.Select(w => (IReadOnlyList<TransducerHypothesis>)[w.Reading()])];
    }

    // What "greedy" wrote of a sequence so far.
    private sealed class Written
    {
        private readonly List<int> _labels = [], _steps = [], _durations = [];
        private readonly List<float> _scores = [];

        public double Score { get; set; }

        public void Add(int label, int step, int duration, float score)
        {
            _labels.Add(label);
            _steps.Add(step);
            _durations.Add(duration);
            _scores.Add(score);
        }

        public TransducerHypothesis Reading() => new([.. _labels], [.. _steps], [.. _durations], [.. _scores], (float)Score);
    }

    private static Tensor Join(ITransducerModel model, Tensor encoded, Tensor predicted)
    {
        var scores = model.Join(encoded, predicted);
        int classes = model.Classes + model.Durations.Count;
        return scores.Rank == 3 && scores.Shape[0] == encoded.Shape[0] && scores.Shape[1] == encoded.Shape[1] && scores.Shape[2] == classes ? scores
            : throw new InvalidOperationException($"The joint network gave {Tensor.FormatShape(scores.Shape)}; [{encoded.Shape[0]}, {encoded.Shape[1]}, {classes}] was asked for.");
    }

    // The most likely of `count` scores from `first` on in each row, and its log-probability among them.
    private static (int[] Index, float[] Log) Top(Tensor scores, int first, int count)
    {
        var part = count == scores.Shape[2] ? scores : scores.Narrow(2, first, count);
        var (values, indices) = part.LogSoftmaxTopK(1);
        var index = indices.ToInt32Array();
        foreach (int i in index)
        {
            if (i < 0)
            {
                throw new InvalidOperationException("The joint network gave a row of scores that are not finite numbers.");
            }
        }

        return (index, values.ToArray());
    }

    private static int[] Filled(int count, int value)
    {
        var values = new int[count];
        values.AsSpan().Fill(value);
        return values;
    }

    // ------------------------------------------------------------------------------------------------ beam search

    // The labels of a reading, as a chain from the last back; equal ones are told by their content (Same), so readings that
    // reach the same labels on different paths meet, and nothing keeps the chains of readings that were dropped.
    private sealed class Prefix(Prefix? parent, int label)
    {
        public Prefix? Parent { get; } = parent;

        public int Label { get; } = label;

        public int Length { get; } = parent is null ? 0 : parent.Length + 1;

        public int Hash { get; } = parent is null ? 17 : HashCode.Combine(parent.Hash, label);

        public int Row { get; set; } = -1;                                       // its prediction in the bank, or none yet
    }

    private sealed class Same : IEqualityComparer<Prefix>
    {
        public static readonly Same Labels = new();

        public bool Equals(Prefix? a, Prefix? b)
        {
            while (!ReferenceEquals(a, b))
            {
                if (a is null || b is null || a.Hash != b.Hash || a.Length != b.Length || a.Label != b.Label)
                {
                    return false;
                }

                (a, b) = (a.Parent, b.Parent);
            }

            return true;
        }

        public int GetHashCode(Prefix prefix) => prefix.Hash;
    }

    // Where the labels of a reading's best path were written, from the last back.
    private sealed record Place(Place? Before, int Step, int Duration, float Score);

    // A reading: its labels, the log-probability summed over its paths, and its best path's with where that wrote the labels.
    private readonly record struct Reading(Prefix Prefix, double Score, double Best, Place? Places);

    // One sequence's readings: those going on to a later step by how many steps on, and those past its end.
    private sealed class Search(int furthest)
    {
        public Dictionary<Prefix, Reading>[] Later { get; } = [.. Enumerable.Range(0, furthest + 1).Select(_ => new Dictionary<Prefix, Reading>(Same.Labels))];

        public Dictionary<Prefix, Reading> Staying { get; } = new(Same.Labels);

        public Dictionary<Prefix, Reading> Done { get; } = new(Same.Labels);

        public List<Reading> Active { get; } = [];
    }

    /// <summary>
    /// A beam search a step at a time: at each encoder step the readings that reached it (the
    /// <see cref="TransducerDecodeOptions.BeamWidth"/> most likely) are extended by the blank and their most likely labels, each
    /// with every duration; those that stay at the step are extended again, until none that could still matter stays or
    /// <see cref="TransducerDecodeOptions.MaxSymbolsPerStep"/> labels were written there. Paths that read the same and reach the
    /// same step are one reading, their probabilities summed. All sequences' readings share each run of the networks.
    /// </summary>
    public static IReadOnlyList<TransducerHypothesis>[] BeamSearch(ITransducerModel model, Tensor encoded, IReadOnlyList<int> lengths, TransducerDecodeOptions options)
    {
        int batch = encoded.Shape[0], steps = encoded.Shape[1], features = encoded.Shape[2], blank = model.Blank, beam = options.BeamWidth;
        int[] durations = [.. model.Durations];
        int furthest = Math.Max(1, durations.Length == 0 ? 1 : durations.Max()), ring = furthest + 1;
        int top = Math.Min(model.Classes, options.TopClasses ?? beam + 1);
        var searches = new Search[batch];
        var root = new Prefix(null, -1);
        for (int n = 0; n < batch; n++)
        {
            searches[n] = new Search(furthest);
            (lengths[n] > 0 ? searches[n].Later[0] : searches[n].Done).Add(root, new Reading(root, 0, 0, null));
        }

        using var bank = new Bank();
        using var outer = new TensorScope();
        var rows = encoded.Reshape(batch * steps, features).Contiguous();
        using (new TensorScope())
        {
            bank.Replace(model.Predict([model.StartLabel], model.Start(1)), 1);
        }

        root.Row = 0;
        var asked = new List<Prefix>();                                          // the readings whose labels are predicted next
        var labels = new List<int>();
        var index = new List<int>();
        var encoderRows = new List<int>();
        var scores = new List<double>();
        for (int t = 0; t < steps; t++)
        {
            bool any = false;
            for (int n = 0; n < batch; n++)
            {
                var search = searches[n];
                search.Active.Clear();
                if (t < lengths[n])
                {
                    var here = search.Later[t % ring];
                    Best(here, beam, search.Active);
                    here.Clear();
                    any |= search.Active.Count > 0;
                }
            }

            for (int round = 0; any; round++)
            {
                using var scope = new TensorScope();
                Predict();
                index.Clear();
                encoderRows.Clear();
                for (int n = 0; n < batch; n++)
                {
                    foreach (var reading in searches[n].Active)
                    {
                        index.Add(reading.Prefix.Row);
                        encoderRows.Add(n * steps + t);
                    }
                }

                var joined = Join(model, Tensor.GatherRows(rows, [.. encoderRows]).Reshape(encoderRows.Count, 1, features), bank.Output(CollectionsMarshal.AsSpan(index)));
                var classes = (durations.Length == 0 ? joined : joined.Narrow(2, 0, model.Classes)).LogSoftmax();
                var blanks = classes.Narrow(2, blank, 1).Reshape(encoderRows.Count).ToArray();
                var (likely, which) = classes.LogSoftmaxTopK(top);
                var (likelyLog, likelyLabel) = (likely.ToArray(), which.ToInt32Array());
                var durationLog = durations.Length == 0 ? [] : joined.Narrow(2, model.Classes, durations.Length).LogSoftmax().ToArray();

                any = false;
                int at = 0;
                for (int n = 0; n < batch; n++)
                {
                    var search = searches[n];
                    bool last = round + 1 >= options.MaxSymbolsPerStep;
                    foreach (var reading in search.Active)
                    {
                        Extend(search, reading, t, lengths[n], last, blanks[at], likelyLog.AsSpan(at * top, top), likelyLabel.AsSpan(at * top, top),
                            durationLog.AsSpan(at * durations.Length, durations.Length));
                        at++;
                    }

                    search.Active.Clear();
                    if (search.Staying.Count > 0)
                    {
                        // A reading that stays can only lose: below the beam's last of those already gone on it no longer matters.
                        Best(search.Staying, beam, search.Active);
                        search.Staying.Clear();
                        double floor = Floor(search);
                        search.Active.RemoveAll(r => r.Score < floor);
                        any |= search.Active.Count > 0;
                    }
                }
            }

            if (bank.Rows > Math.Max(64, BankSlack * beam * ring * batch))
            {
                Compact();
            }
        }

        return [.. searches.Select(Results)];

        void Predict()
        {
            asked.Clear();
            labels.Clear();
            index.Clear();
            foreach (var search in searches)
            {
                foreach (var reading in search.Active)
                {
                    if (reading.Prefix.Row < 0)
                    {
                        asked.Add(reading.Prefix);
                        labels.Add(reading.Prefix.Label);
                        index.Add(reading.Prefix.Parent!.Row);
                    }
                }
            }

            if (asked.Count == 0)
            {
                return;
            }

            var made = model.Predict(CollectionsMarshal.AsSpan(labels), bank.States(CollectionsMarshal.AsSpan(index)));
            int first = bank.Add(made, asked.Count);
            for (int i = 0; i < asked.Count; i++)
            {
                asked[i].Row = first + i;
            }
        }

        void Extend(Search search, in Reading reading, int t, int length, bool last, float blankLog, ReadOnlySpan<float> logs, ReadOnlySpan<int> classes, ReadOnlySpan<float> durationLogs)
        {
            if (durations.Length == 0)
            {
                Go(search, reading with { Score = reading.Score + blankLog, Best = reading.Best + blankLog }, t + 1, length);
            }

            for (int d = 0; d < durations.Length; d++)
            {
                double score = blankLog + durationLogs[d];
                Go(search, reading with { Score = reading.Score + score, Best = reading.Best + score }, t + Math.Max(1, durations[d]), length);
            }

            for (int c = 0; c < classes.Length; c++)
            {
                if (classes[c] == blank || classes[c] < 0)
                {
                    continue;                                                    // the blank is counted above; past the last finite score there is none
                }

                var prefix = new Prefix(reading.Prefix, classes[c]);
                for (int d = 0; d < Math.Max(1, durations.Length); d++)
                {
                    int on = durations.Length == 0 ? 0 : durations[d];
                    double score = logs[c] + (durations.Length == 0 ? 0f : durationLogs[d]);
                    var next = new Reading(prefix, reading.Score + score, reading.Best + score, new Place(reading.Places, t, on, logs[c]));
                    if (on == 0 && !last)
                    {
                        Join(search.Staying, next);
                    }
                    else
                    {
                        Go(search, next, t + Math.Max(1, on), length);
                    }
                }
            }
        }

        void Go(Search search, in Reading reading, int step, int length) => Join(step >= length ? search.Done : search.Later[step % ring], reading);

        // The beam's last score among the readings already gone on, or none while there are fewer.
        double Floor(Search search)
        {
            scores.Clear();
            foreach (var later in search.Later)
            {
                foreach (var reading in later.Values)
                {
                    scores.Add(reading.Score);
                }
            }

            foreach (var reading in search.Done.Values)
            {
                scores.Add(reading.Score);
            }

            if (scores.Count < beam)
            {
                return double.NegativeInfinity;
            }

            scores.Sort();
            return scores[^beam];
        }

        // Keeps the predictions the readings still need: their own, or their parent's until theirs is made.
        void Compact()
        {
            asked.Clear();
            foreach (var search in searches)
            {
                foreach (var later in search.Later)
                {
                    foreach (var reading in later.Values)
                    {
                        asked.Add(reading.Prefix.Row >= 0 ? reading.Prefix : reading.Prefix.Parent!);
                    }
                }
            }

            var kept = new int[asked.Count];
            int count = 0;
            foreach (var prefix in asked.Distinct())
            {
                kept[count] = prefix.Row;
                prefix.Row = count++;
            }

            if (count > 0)
            {
                using var scope = new TensorScope();
                bank.Keep(kept[..count]);
            }
        }

        IReadOnlyList<TransducerHypothesis> Results(Search search)
        {
            double Rank(in Reading reading) => options.LengthPenalty == 0f ? reading.Score
                : reading.Score / PortableMath.Pow(Math.Max(1, reading.Prefix.Length), options.LengthPenalty);
            var done = search.Done.Values.ToList();
            done.Sort((a, b) => Rank(b).CompareTo(Rank(a)) is var order && order != 0 ? order : a.Prefix.Length.CompareTo(b.Prefix.Length));
            return [.. done.Take(options.Results).Select(ToHypothesis)];
        }

        static TransducerHypothesis ToHypothesis(Reading reading)
        {
            int count = reading.Prefix.Length;
            var (labels, steps, durations, scores) = (new int[count], new int[count], new int[count], new float[count]);
            var place = reading.Places;
            var prefix = reading.Prefix;
            for (int i = count - 1; i >= 0; i--)
            {
                (labels[i], steps[i], durations[i], scores[i]) = (prefix.Label, place!.Step, place.Duration, place.Score);
                (prefix, place) = (prefix.Parent!, place.Before);
            }

            return new TransducerHypothesis(labels, steps, durations, scores, (float)reading.Score);
        }
    }

    // Adds a reading to those that read otherwise: with one that reads the same their probabilities add up, and the better path tells where the labels are.
    private static void Join(Dictionary<Prefix, Reading> readings, in Reading reading)
    {
        ref var known = ref CollectionsMarshal.GetValueRefOrAddDefault(readings, reading.Prefix, out bool found);
        if (!found)
        {
            known = reading;
            return;
        }

        double score = LogAdd(known.Score, reading.Score);
        var better = reading.Best > known.Best ? reading : known;
        // The prefix whose prediction is made stays, so it is not made again.
        known = better with { Prefix = known.Prefix.Row >= 0 || reading.Prefix.Row < 0 ? known.Prefix : reading.Prefix, Score = score };
    }

    // The most likely `count` readings, the most likely first (on a tie the shorter, then the smaller last label, so results are stable).
    private static void Best(Dictionary<Prefix, Reading> readings, int count, List<Reading> best)
    {
        best.Clear();
        best.AddRange(readings.Values);
        best.Sort(static (a, b) => a.Score != b.Score ? b.Score.CompareTo(a.Score) : a.Prefix.Length != b.Prefix.Length ? a.Prefix.Length.CompareTo(b.Prefix.Length)
            : a.Prefix.Label.CompareTo(b.Prefix.Label));
        if (best.Count > count)
        {
            best.RemoveRange(count, best.Count - count);
        }
    }

    private static double LogAdd(double a, double b) => double.IsNegativeInfinity(a) ? b : double.IsNegativeInfinity(b) ? a
        : a > b ? a + PortableMath.Log(1 + PortableMath.Exp(b - a)) : b + PortableMath.Log(1 + PortableMath.Exp(a - b));
}
