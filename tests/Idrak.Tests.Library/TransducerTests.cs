// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Generation;
using Idrak.Layers;
using Idrak.Models;

// Decoding with a prediction network: the greedy readings against transformers' (data/audio/speech-layers, small random
// weights), the beam against every path written out, and what both do at the edges.
internal abstract partial class Tests
{
    internal static (string Name, Action<Device> Run)[] TransducerGroup =>
    [
        ("transducers: greedy decoding writes transformers' labels at its steps, with and without durations, batched and alone, however many steps the joint network scores ahead", TransducerGreedyReference),
        ("transducers: a beam that keeps everything finds what every path written out gives: the labels, their summed probability within 1e-4, the best path's steps and durations, with and without durations and a cap on a step's labels", TransducerBeamExhaustive),
        ("transducers: a beam's readings are the same for a sequence alone and in a batch, the wider beam never less likely, the path's probability of greedy decoding the sum of its parts", TransducerBeamBatch),
        ("transducers: a network that would write for ever stops at the cap of a step, one that writes nothing gives an empty reading, no steps give none; wrong models, lengths and options refused", TransducerEdges),
        ("transducers: TransducerDecoders runs an app's decoder by name, replaces a built-in one until it is unregistered, and refuses an unknown name naming the registry", TransducerRegistry),
    ];

    // The networks of a reference file.
    private static RecurrentTransducer ReadTransducer(ITensorStore store, JsonObject facts, Device device)
    {
        int width = (int)facts["width"]!, layers = (int)facts["layers"]!, vocabulary = (int)facts["vocab"]!, blank = (int)facts["blank"]!;
        int[]? durations = facts["durations"] is JsonArray { Count: > 0 } d ? Ints(d) : null;
        var recurrent = new LSTM(width, width, returnSequences: true, bidirectional: false, layers, device);
        for (int k = 0; k < layers; k++)
        {
            recurrent.LoadGateWeights(k, false, store.Read($"decoder.lstm.weight_ih_l{k}"), store.Read($"decoder.lstm.weight_hh_l{k}"),
                store.Read($"decoder.lstm.bias_ih_l{k}"), store.Read($"decoder.lstm.bias_hh_l{k}"));
        }

        var stored = new StoredLayers(store, device);
        return new RecurrentTransducer(Embedding.FromWeights(Tensor.Persistent(store.Read("decoder.embedding.weight"), [vocabulary, width], device)), recurrent,
            stored.Linear("decoder.decoder_projector", width, width), stored.Linear("joint.head", width, vocabulary + (durations?.Length ?? 0)), blank, durations);
    }

    internal static void TransducerGreedyReference(Device device)
    {
        foreach (string name in new[] { "transducer", "transducer-durations" })
        {
            var facts = SpeechLayerCases(name);
            using var file = SafeTensorsReader.Open(SpeechLayerData(name + ".safetensors"));
            using var model = ReadTransducer(file, facts, device);
            int[] lengths = Ints(facts["lengths"]);
            int steps = lengths.Max(), width = (int)facts["width"]!;
            var values = ((ITensorStore)file).Read("encoded");
            var expected = facts["readings"]!.AsArray().Select(r => (Labels: Ints(r!["labels"]), Steps: Ints(r["steps"]), Durations: Ints(r["durations"]))).ToArray();
            using var encoded = Tensor.From(values, [lengths.Length, steps, width], device);
            foreach (int ahead in new[] { 0, 1, 2, 7, 100 })
            {
                var options = new TransducerDecodeOptions { MaxSymbolsPerStep = (int)facts["max_symbols"]!, StepsAtOnce = ahead };
                var readings = TransducerDecoders.Decode(model, encoded, lengths, options: options);
                for (int n = 0; n < lengths.Length; n++)
                {
                    Same(expected[n], readings[n].Single(), $"{name}, sequence {n} of the batch, {ahead} steps ahead");
                    using var alone = Tensor.From(RowSteps(values, n, steps, width, lengths[n]), [1, lengths[n], width], device);
                    var one = TransducerDecoders.Decode(model, alone, options: options)[0][0];
                    Same(expected[n], one, $"{name}, sequence {n} alone, {ahead} steps ahead");
                    Check(MathF.Abs(one.LogProbability - readings[n][0].LogProbability) <= 1e-3f * Math.Max(1, MathF.Abs(one.LogProbability)), $"{name}: the path's probability alone {one.LogProbability} and in the batch {readings[n][0].LogProbability}");
                }
            }

            void Same((int[] Labels, int[] Steps, int[] Durations) want, TransducerHypothesis got, string what)
            {
                Check(got.Labels.AsSpan().SequenceEqual(want.Labels), $"{what}: labels {string.Join(",", got.Labels)}, transformers wrote {string.Join(",", want.Labels)}");
                Check(got.Steps.AsSpan().SequenceEqual(want.Steps), $"{what}: steps {string.Join(",", got.Steps)}, transformers' {string.Join(",", want.Steps)}");
                Check(got.LabelLogProbabilities.Length == want.Labels.Length && got.LabelLogProbabilities.All(p => p <= 0), $"{what}: a log-probability a label");
                Check(model.Durations.Count == 0 ? got.Durations.All(d => d == 0) : got.Durations.AsSpan().SequenceEqual(want.Durations), $"{what}: durations {string.Join(",", got.Durations)}");
            }
        }
    }

    // Small networks of random weights: `classes` with the blank last.
    private static RecurrentTransducer RandomTransducer(Device device, int seed, int classes, int width, int[]? durations, bool gru = false, float scale = 1f)
    {
        var random = new Random(seed);
        var joint = new Linear(width, classes + (durations?.Length ?? 0), true, device, random);
        joint.Weight.Load(RandomArray(random, joint.Weight.Size, scale));
        joint.Bias!.Load(RandomArray(random, joint.Bias.Size, 0.5f));
        return new RecurrentTransducer(new Embedding(classes, width, device: device, random: random), RecurrentLayer(gru, width, width, true, false, 1, device, seed + 1),
            null, joint, classes - 1, durations, "tanh");
    }

    internal static void TransducerBeamExhaustive(Device device)
    {
        const int classes = 4, width = 6, steps = 4;
        foreach (var (durations, most, seed) in new (int[]?, int, int)[] { (null, 2, 1), (null, 1, 2), ([0, 1, 2], 2, 3), ([1, 2], 3, 4), ([0, 1, 2, 3], 1, 5) })
        {
            using var model = RandomTransducer(device, seed, classes, width, durations, gru: seed % 2 == 0, scale: 1.5f);
            var values = RandomArray(new Random(seed + 40), steps * width, 1.5f);
            var every = EveryPath(model, values, steps, width, most, device);
            using var encoded = Tensor.From(values, [1, steps, width], device);
            var options = new TransducerDecodeOptions { MaxSymbolsPerStep = most, BeamWidth = 100_000, TopClasses = classes, Results = 6 };
            var readings = TransducerDecoders.Decode(model, encoded, name: TransducerDecoders.Beam, options: options)[0];
            var expected = every.OrderByDescending(p => p.Value.Sum).Take(6).ToArray();
            string what = $"durations {(durations is null ? "none" : string.Join("/", durations))}, {most} labels a step ({every.Count} readings)";
            Check(readings.Count == expected.Length, $"{what}: {readings.Count} readings");
            for (int r = 0; r < expected.Length; r++)
            {
                string labels = string.Join(",", readings[r].Labels);
                Check(labels == expected[r].Key, $"{what}: reading {r} is [{labels}] {readings[r].LogProbability}, every path gives [{expected[r].Key}] {expected[r].Value.Sum}");
                Check(Math.Abs(readings[r].LogProbability - expected[r].Value.Sum) <= 1e-4, $"{what}: reading {r}'s probability {readings[r].LogProbability}, every path's {expected[r].Value.Sum}");
                Check(string.Join(",", readings[r].Steps) == expected[r].Value.Steps && string.Join(",", readings[r].Durations) == expected[r].Value.Durations,
                    $"{what}: reading {r} at steps {string.Join(",", readings[r].Steps)} for {string.Join(",", readings[r].Durations)}, its best path at {expected[r].Value.Steps} for {expected[r].Value.Durations}");
            }
        }
    }

    // Every way through the steps, one after another: the summed probability of each reading and its best path.
    private static Dictionary<string, (double Sum, double Best, string Steps, string Durations)> EveryPath(ITransducerModel model, float[] encoded, int steps, int width, int most, Device device)
    {
        using var noGrad = Autograd.NoGrad();
        using var scope = new TensorScope();
        var readings = new Dictionary<string, (double Sum, double Best, string Steps, string Durations)>();
        var rows = Enumerable.Range(0, steps).Select(t => Tensor.From(encoded.AsSpan(t * width, width), [1, 1, width], device)).ToArray();
        var predictions = new Dictionary<string, (TransducerPrediction Made, double[][] Logs, double[][] DurationLogs)>();
        Walk(0, 0, [], [], [], 0);
        return readings;

        (TransducerPrediction Made, double[][] Logs, double[][] DurationLogs) After(List<int> labels)
        {
            string key = string.Join(",", labels);
            if (predictions.TryGetValue(key, out var known))
            {
                return known;
            }

            var made = labels.Count == 0 ? model.Predict([model.StartLabel], model.Start(1)) : model.Predict([labels[^1]], After(labels[..^1]).Made.States);
            var scores = rows.Select(r => model.Join(r, made.Output).ToArray()).ToArray();
            return predictions[key] = (made, [.. scores.Select(s => Log(s[..model.Classes]))], [.. scores.Select(s => Log(s[model.Classes..]))]);
        }

        static double[] Log(float[] scores)
        {
            double sum = scores.Sum(s => Math.Exp(s));
            return [.. scores.Select(s => s - Math.Log(sum))];
        }

        void Walk(int t, int written, List<int> labels, List<int> at, List<int> on, double log)
        {
            if (t >= steps)
            {
                string key = string.Join(",", labels);
                var before = readings.TryGetValue(key, out var known) ? known : (Sum: double.NegativeInfinity, Best: double.NegativeInfinity, "", "");
                double sum = double.IsNegativeInfinity(before.Sum) ? log : Math.Max(before.Sum, log) + Math.Log(1 + Math.Exp(-Math.Abs(before.Sum - log)));
                readings[key] = log > before.Best ? (sum, log, string.Join(",", at), string.Join(",", on)) : (sum, before.Best, before.Item3, before.Item4);
                return;
            }

            var (_, logs, durationLogs) = After(labels);
            for (int c = 0; c < model.Classes; c++)
            {
                for (int d = 0; d < Math.Max(1, model.Durations.Count); d++)
                {
                    int forward = model.Durations.Count == 0 ? 0 : model.Durations[d];
                    double next = log + logs[t][c] + (model.Durations.Count == 0 ? 0 : durationLogs[t][d]);
                    if (c == model.Blank)
                    {
                        Walk(t + Math.Max(1, forward), 0, labels, at, on, next);
                    }
                    else if (forward > 0)
                    {
                        Walk(t + forward, 0, [.. labels, c], [.. at, t], [.. on, forward], next);
                    }
                    else
                    {
                        bool full = written + 1 >= most;
                        Walk(full ? t + 1 : t, full ? 0 : written + 1, [.. labels, c], [.. at, t], [.. on, 0], next);
                    }
                }
            }
        }
    }

    internal static void TransducerBeamBatch(Device device)
    {
        const int classes = 9, width = 8, steps = 17;
        int[] lengths = [17, 8, 0, 1];
        foreach (int[]? durations in new[] { null, new[] { 0, 1, 2, 4 } })
        {
            using var model = RandomTransducer(device, 71, classes, width, durations);
            var values = RandomArray(new Random(72), lengths.Length * steps * width, 1.5f);
            using var encoded = Tensor.From(values, [lengths.Length, steps, width], device);
            double[] before = [.. lengths.Select(_ => double.NegativeInfinity)];
            foreach (int beam in new[] { 1, 3, 12 })
            {
                var options = new TransducerDecodeOptions { BeamWidth = beam, Results = 3, MaxSymbolsPerStep = 4 };
                var batch = TransducerDecoders.Decode(model, encoded, lengths, TransducerDecoders.Beam, options);
                for (int n = 0; n < lengths.Length; n++)
                {
                    if (lengths[n] > 0)
                    {
                        using var one = Tensor.From(RowSteps(values, n, steps, width, lengths[n]), [1, lengths[n], width], device);
                        var alone = TransducerDecoders.Decode(model, one, name: TransducerDecoders.Beam, options: options)[0];
                        Check(alone.Count == batch[n].Count && alone.Zip(batch[n]).All(p => p.First.Labels.AsSpan().SequenceEqual(p.Second.Labels) && p.First.Steps.AsSpan().SequenceEqual(p.Second.Steps)),
                            $"beam {beam}: sequence {n} reads otherwise alone");
                    }

                    Check(batch[n].Count >= 1 && batch[n].Count <= 3 && batch[n].Zip(batch[n].Skip(1)).All(p => p.First.LogProbability >= p.Second.LogProbability), $"beam {beam}: the readings of {n} are in order");
                    Check(batch[n].Select(h => string.Join(",", h.Labels)).Distinct().Count() == batch[n].Count, $"beam {beam}: no reading twice");
                }
            }

            // With nothing pruned but the paths, more of them never lose probability: against greedy's one path.
            var greedy = TransducerDecoders.Decode(model, encoded, lengths, options: new() { MaxSymbolsPerStep = 4 });
            var wide = TransducerDecoders.Decode(model, encoded, lengths, TransducerDecoders.Beam, new() { BeamWidth = 64, TopClasses = classes, MaxSymbolsPerStep = 4 });
            for (int n = 0; n < lengths.Length; n++)
            {
                Check(wide[n][0].LogProbability >= greedy[n][0].LogProbability - 1e-3f, $"sequence {n}: a beam of 64 gives {wide[n][0].LogProbability}, greedy {greedy[n][0].LogProbability}");
                Check(greedy[n][0].LogProbability <= greedy[n][0].LabelLogProbabilities.Sum() + 1e-3f, "the path's probability holds its labels' and its blanks'");
            }
        }
    }

    // A transducer written out by hand: `scores` of a step and the last label.
    private sealed class WrittenTransducer(int classes, int blank, int[] durations, Func<float, int, float[]> scores, Device device) : ITransducerModel
    {
        public int Classes => classes;

        public int Blank => blank;

        public IReadOnlyList<int> Durations => durations;

        public int Joins { get; private set; }

        public IReadOnlyList<Tensor> Start(int rows) => [Tensor.Zeros([rows, 1], device)];

        public TransducerPrediction Predict(ReadOnlySpan<int> labels, IReadOnlyList<Tensor> states)
        {
            var last = new float[labels.Length];
            for (int i = 0; i < last.Length; i++)
            {
                last[i] = labels[i];
            }

            var output = Tensor.From(last, [labels.Length, 1], device);
            return new TransducerPrediction(output, [states[0] + 1f]);
        }

        public Tensor Join(Tensor encoded, Tensor predicted)
        {
            Joins++;
            var (step, label) = (encoded.ToArray(), predicted.ToArray());
            int rows = encoded.Shape[0], steps = encoded.Shape[1];
            return Tensor.From([.. Enumerable.Range(0, rows * steps).SelectMany(i => scores(step[i], (int)label[i / steps]))], [rows, steps, classes + durations.Length], device);
        }
    }

    internal static void TransducerEdges(Device device)
    {
        using var encoded = Tensor.From([0f, 1f, 2f, 3f, 4f], [1, 5, 1], device);
        foreach (string decoder in new[] { TransducerDecoders.Greedy, TransducerDecoders.Beam })
        {
            // Label 1 always wins: a step ends at its cap.
            var endless = new WrittenTransducer(3, 2, [], (_, _) => [0f, 20f, 0f], device);
            var reading = TransducerDecoders.Decode(endless, encoded, name: decoder, options: new() { MaxSymbolsPerStep = 3 })[0][0];
            Check(reading.Labels.Length == 15 && reading.Labels.All(l => l == 1) && reading.Steps.AsSpan().SequenceEqual([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]),
                $"{decoder}: three labels a step: {string.Join(",", reading.Steps)}");

            // The blank always wins: nothing is written, whatever the durations.
            foreach (int[] durations in new[] { Array.Empty<int>(), [0, 1, 3] })
            {
                var silent = new WrittenTransducer(3, 2, durations, (_, _) => [0f, 0f, 20f, .. durations.Select((_, i) => (float)i)], device);
                reading = TransducerDecoders.Decode(silent, encoded, name: decoder)[0][0];
                Check(reading.Labels.Length == 0 && reading.Steps.Length == 0 && reading.LogProbability <= 0, $"{decoder}: nothing written");
            }

            var none = TransducerDecoders.Decode(endless, encoded, [0], decoder)[0];
            Check(none is [{ Labels.Length: 0, LogProbability: 0 }], $"{decoder}: no steps give an empty reading");

            // One label a step by its number, with a duration that skips the next one.
            var skipping = new WrittenTransducer(6, 5, [1, 2], (t, _) => [.. Enumerable.Range(0, 5).Select(c => c == (int)t ? 20f : 0f), 0f, t == 1 ? 0f : 20f, t == 1 ? 20f : 0f], device);
            reading = TransducerDecoders.Decode(skipping, encoded, name: decoder)[0][0];
            Check(reading.Labels.AsSpan().SequenceEqual([0, 1, 3, 4]) && reading.Steps.AsSpan().SequenceEqual([0, 1, 3, 4]) && reading.Durations.AsSpan().SequenceEqual([1, 2, 1, 1]),
                $"{decoder}: a duration of two steps skips one: {string.Join(",", reading.Labels)}");
        }

        // A long silence costs few runs of the joint network: the steps ahead are scored together.
        using (var silence = Tensor.Zeros([1, 400, 1], device))
        {
            var silent = new WrittenTransducer(3, 2, [], (_, _) => [0f, 0f, 20f], device);
            TransducerDecoders.Decode(silent, silence);
            Check(silent.Joins <= 40, $"{silent.Joins} runs of the joint network for 400 blank steps");
        }

        var model = new WrittenTransducer(3, 2, [], (_, _) => [0f, 0f, 20f], device);
        ThrowsNaming<ArgumentException>(() => TransducerDecoders.Decode(model, encoded.Reshape(5, 1)), "an encoder's output without a batch", "[batch, steps, features]");
        ThrowsNaming<ArgumentException>(() => TransducerDecoders.Decode(model, encoded, [6]), "a length past the steps", "[0, 5]");
        ThrowsNaming<ArgumentException>(() => TransducerDecoders.Decode(model, encoded, options: new() { MaxSymbolsPerStep = 0 }), "no labels a step", "at least one label");
        ThrowsNaming<ArgumentException>(() => TransducerDecoders.Decode(new WrittenTransducer(3, 3, [], (_, _) => [], device), encoded), "a blank outside the classes", "blank 3");
        ThrowsNaming<ArgumentException>(() => TransducerDecoders.Decode(new WrittenTransducer(3, 2, [-1], (_, _) => [], device), encoded), "a duration backwards", "-1");
        ThrowsNaming<InvalidOperationException>(() => TransducerDecoders.Decode(new Narrowed(model), encoded),
            "a joint network of another width", "[1, ", "3]");
    }

    // A model whose joint network forgets a class.
    private sealed class Narrowed(ITransducerModel inner) : ITransducerModel
    {
        public int Classes => inner.Classes;

        public int Blank => inner.Blank;

        public IReadOnlyList<Tensor> Start(int rows) => inner.Start(rows);

        public TransducerPrediction Predict(ReadOnlySpan<int> labels, IReadOnlyList<Tensor> states) => inner.Predict(labels, states);

        public Tensor Join(Tensor encoded, Tensor predicted) => inner.Join(encoded, predicted).Narrow(2, 0, Classes - 1);
    }

    private sealed class FixedTransducerDecoder(string name) : ITransducerDecoder
    {
        public string Name => name;

        public string Summary => "always label 0 at step 0";

        public IReadOnlyList<TransducerHypothesis>[] Decode(ITransducerModel model, Tensor encoded, IReadOnlyList<int> lengths, TransducerDecodeOptions options) =>
            [.. lengths.Select(_ => (IReadOnlyList<TransducerHypothesis>)[new TransducerHypothesis([0], [0], [0], [0f], 0f)])];
    }

    internal static void TransducerRegistry(Device device)
    {
        using var encoded = Tensor.Zeros([2, 3, 1], device);
        var model = new WrittenTransducer(3, 2, [], (_, _) => [0f, 0f, 20f], device);
        Check(TransducerDecoders.Names.Contains(TransducerDecoders.Greedy) && TransducerDecoders.Names.Contains(TransducerDecoders.Beam), "the built-in decoders");
        ThrowsNaming<NotRegisteredException>(() => TransducerDecoders.Decode(model, encoded, name: "first"), "an unknown decoder", "'first'", "TransducerDecoders.Register", "greedy");
        TransducerDecoders.Register(new FixedTransducerDecoder("first"));
        TransducerDecoders.Register(new FixedTransducerDecoder(TransducerDecoders.Greedy));
        try
        {
            Check(TransducerDecoders.Decode(model, encoded, name: "first").All(r => r[0].Labels is [0]), "the app's decoder by its name");
            Check(TransducerDecoders.Decode(model, encoded).All(r => r[0].Labels is [0]), "the app's in the place of the library's");
            Check(TransducerDecoders.Origin(TransducerDecoders.Greedy) != Overrides.Library && TransducerDecoders.Default(TransducerDecoders.Greedy)!.Decode(model, encoded, [3, 3], new())[0][0].Labels.Length == 0,
                "the library's stays behind it");
        }
        finally
        {
            TransducerDecoders.Unregister("first");
            TransducerDecoders.Unregister(TransducerDecoders.Greedy);
        }

        Check(TransducerDecoders.Decode(model, encoded)[1][0].Labels.Length == 0 && TransducerDecoders.Origin(TransducerDecoders.Greedy) == Overrides.Library, "the library's back");
    }
}
