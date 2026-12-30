// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Optimizers;

// The parts of a decoder that registered kinds build (DecoderPart): a sequence mixer in the place of attention, residual
// connections of several streams, a memory of the last tokens read from a table by rows, and the choice of the positions a
// query reads; each against plain loops (DecoderPartTests.Reference.cs), a pass at a time and cached, with the states a
// decoding context keeps for them.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DecoderPartGroup =
    [
        ("decoder parts: the gated delta recurrence and the causal depthwise convolution: a run of steps equals the same steps in pieces over the carried state, and their gradients match finite differences", SequenceOperations),
        ("decoder parts: groups side by side in a row, each normalized with its own gain, their gated mean, a row added to each by its gate and a scaled SiLU give the element-wise operations' bits, recorded for a gradient or not; shapes that are not whole groups are refused", GroupOperations),
        ("decoder parts: a context keeps layers' states and rows by position: they grow with the caches, follow reordered rows, are put back when a step is withdrawn, go back to a saved position (SaveStates, RestorableTo, Truncate) and refuse one that was not saved", ContextStates),
        ("decoder parts: gated-delta, hyper, hashed-ngrams, compressed-top-k and the attention gate match plain loops (alone and together, the training path too); parameter counts and JSON round trip", PartsMatchReference),
        ("decoder parts: cached decoding gives the full pass's logits (one step at a time, in pieces, from a saved position again, two rows of different lengths, rows exchanged), below and past the key selector's budget", PartsCached),
        ("decoder parts: a recorded step takes a token memory's rows as an input written before each replay: replays give the logits of steps run as they are (rows of different lengths, the context used again), and need the token ids; a memory that does not say what a replay needs runs as it is; a generator records unless the context is past the key selector's budget", PartsRecorded),
        ("decoder parts: weights stored in packed formats, element types and a made-up type give the logits of the values they store", PartsStored),
        ("decoder parts: hashed n-grams name the rows the reference names, a run never reads across an end token, and pieces name the same rows as the whole", NgramRows),
        ("decoder parts: a table read by rows gives the same rows from its file and from memory, in the file's type, in a type named for it and in one whose blocks are longer than a row", RowTableKindsAgree),
        ("decoder parts: a generator with states goes on from the prompt's end or a saved position with a fresh generation's text, shares no pages, and refuses to draft or be drafted for", PartsGenerate),
        ("decoder parts: a kind nobody registered fails naming it; an app's kinds build its own layers, and replace the library's until removed", PartRegistries),
        ("decoder parts: a decoder with every part trains (each parameter moves, the loss falls)", PartsTrain),
    ];

    private static DecoderPart Part(string type, params (string Key, JsonNode Value)[] settings) =>
        new(type, new JsonObject(settings.Select(s => KeyValuePair.Create(s.Key, (JsonNode?)s.Value))));

    private static DecoderPart MixerPart(string gate) => Part("gated-delta", ("heads", 4), ("keyHeads", 2), ("keyDim", 5), ("valueDim", 6), ("kernel", 4), ("gate", gate));

    private static DecoderPart HyperPart => Part("hyper", ("streams", 3), ("rank", 5));

    private static DecoderPart NgramPart =>
        Part("hashed-ngrams", ("longest", 3), ("headsPerRun", 2), ("width", 12), ("rows", 40), ("multiple", 8), ("parts", 4), ("seed", 1234), ("end", 0), ("kernel", 4));

    private static DecoderPart SelectorPart => Part("compressed-top-k", ("heads", 2), ("dim", 8), ("budget", 6), ("ratio", 3));

    // Every part at once, as small as each allows.
    private static DecoderSpec EveryPart => SmallSpec with
    {
        Layers = 4, MaxPositions = 64, QkNorm = true, NormOffset = 1f, AttentionGate = true, Rope = new RopeSettings(500f, RotaryDim: 4),
        SequenceMixer = MixerPart("sigmoid"), SequenceMixerLayers = [true, false, true, false], Residual = HyperPart, TokenMemory = NgramPart,
        TokenMemoryLayers = [false, true, false, false], KeySelector = SelectorPart,
    };

    private static (string Name, DecoderSpec Spec)[] PartSpecs =>
    [
        ("gated delta mixers beside gated attention, plain connections", SmallSpec with
        {
            Layers = 3, MaxPositions = 64, QkNorm = true, AttentionGate = true, SequenceMixer = MixerPart("silu"), SequenceMixerLayers = [true, true, false],
        }),
        ("a mixer in every layer", SmallSpec with { MaxPositions = 64, SequenceMixer = MixerPart("sigmoid") }),
        ("streams with attention alone", SmallSpec with { MaxPositions = 64, Residual = HyperPart, NormOffset = 1f }),
        ("the plain connection by name", SmallSpec with { MaxPositions = 64, Residual = Part("add") }),
        ("a token memory over one stream", SmallSpec with { MaxPositions = 64, TokenMemory = NgramPart, TokenMemoryLayers = [true, false] }),
        ("chosen positions", SmallSpec with { MaxPositions = 64, KeySelector = SelectorPart }),
        ("every part", EveryPart),
    ];

    private static readonly int[] PartIds = [3, 17, 5, 5, 22, 0, 9, 4, 11, 8, 1, 14, 6, 20, 2, 2, 7, 19, 13, 10];

    // Random weights drawn by name (whatever the order they are asked in), read by rows too, as a checkpoint's are.
    internal sealed class PartWeights(int seed) : IWeightSource
    {
        public Dictionary<string, float[]> Values { get; } = [];

        public float[] Read(string name, IReadOnlyList<int> shape)
        {
            lock (Values)
            {
                if (!Values.TryGetValue(name, out var values))
                {
                    var random = new Random(name.Aggregate(seed, (hash, c) => unchecked(hash * 31 + c)));
                    bool gain = name.EndsWith("norm.weight", StringComparison.Ordinal) || name.EndsWith("norm", StringComparison.Ordinal);
                    values = RandomArray(random, shape.Aggregate(1, (a, b) => a * b), gain ? 0.2f : 0.5f);
                    Values[name] = values = gain ? [.. values.Select(v => 1f + v)] : values;
                }

                return values;
            }
        }

        public bool ReadRows(string name, IReadOnlyList<int> shape, int first, int count, Span<float> destination)
        {
            Read(name, shape).AsSpan(first * shape[1], count * shape[1]).CopyTo(destination);
            return true;
        }
    }

    private static Tensor PartInput(IReadOnlyList<int> ids, Device device, int rows = 1) => Tensor.From([.. ids.Select(i => (float)i)], [rows, ids.Count / rows], device);

    // ---------------------------------------------------------------------------------------------- the operations

    internal static void SequenceOperations(Device device)
    {
        var random = new Random(5);
        int batch = 2, steps = 7, keyHeads = 2, heads = 4, keyDim = 5, valueDim = 9;
        Tensor Of(int[] shape, float scale = 1f) => Tensor.From(RandomArray(random, shape.Aggregate(1, (a, b) => a * b), scale), shape, device);
        Tensor Positive(int[] shape) => Tensor.From([.. RandomArray(random, shape.Aggregate(1, (a, b) => a * b)).Select(v => 0.5f + 0.4f * v)], shape, device);
        Tensor Part(Tensor x, int first, int count) => x.Narrow(1, first, count).Contiguous();
        using var scope = new TensorScope();
        var (q, k, v) = (Of([batch, steps, keyHeads, keyDim]), Of([batch, steps, keyHeads, keyDim]), Of([batch, steps, heads, valueDim]));
        var (decay, rate) = (Positive([batch, steps, heads]), Positive([batch, steps, heads]));
        int memory = heads * keyDim * valueDim;
        float[] start = RandomArray(random, batch * memory, 0.3f);
        Tensor Start() => Tensor.From(start, [batch, memory], device);
        Tensor whole, pieces, wholeState = Start(), pieceState = Start();
        using (Autograd.NoGrad())
        {
            whole = Tensor.GatedDelta(q, k, v, decay, rate, wholeState);
            pieces = Tensor.Concat([.. new[] { (0, 3), (3, 1), (4, 3) }.Select(p => Tensor.GatedDelta(Part(q, p.Item1, p.Item2), Part(k, p.Item1, p.Item2), Part(v, p.Item1, p.Item2),
                Part(decay, p.Item1, p.Item2), Part(rate, p.Item1, p.Item2), pieceState))], 1);
        }

        AssertClose(whole.ToArray(), pieces.ToArray(), 1e-5f, "a run of steps in pieces");
        AssertClose(wholeState.ToArray(), pieceState.ToArray(), 1e-5f, "the memory after them");

        // The composed form a recorded pass takes gives the same values and memory.
        var composedState = Start();
        using (var recorded = Tensor.From(q.ToArray(), q.Shape, device, requiresGrad: true))
        {
            AssertClose(whole.ToArray(), Tensor.GatedDelta(recorded, k, v, decay, rate, composedState).ToArray(), 1e-5f, "the composed recurrence");
            AssertClose(wholeState.ToArray(), composedState.ToArray(), 1e-5f, "the composed recurrence's memory");
        }

        // Heads that take the key heads in turns: the same recurrence with its heads in another order, in both forms.
        int[] turned = [0, 2, 1, 3];                                             // heads 0, 1 of the first key head and 2, 3 of the second, in turns
        Tensor Turned(Tensor x) => Tensor.Concat([.. turned.Select(h => x.Narrow(2, h, 1).Contiguous())], 2);
        var grid = Tensor.From(start, [batch, 1, heads, keyDim * valueDim], device);
        var (turnedState, turnedComposed) = (Turned(grid).Reshape(batch, memory).Contiguous(), Turned(grid).Reshape(batch, memory).Contiguous());
        float[] expected = Turned(whole).ToArray(), expectedState = Turned(wholeState.Reshape(batch, 1, heads, keyDim * valueDim)).ToArray();
        using (Autograd.NoGrad())
        {
            AssertClose(expected, Tensor.GatedDelta(q, k, Turned(v), Turned(decay), Turned(rate), turnedState, keyRun: 1).ToArray(), 1e-5f, "heads that take the key heads in turns");
            AssertClose(expectedState, turnedState.ToArray(), 1e-5f, "their memory");
        }

        using (var recorded = Tensor.From(q.ToArray(), q.Shape, device, requiresGrad: true))
        {
            AssertClose(expected, Tensor.GatedDelta(recorded, k, Turned(v), Turned(decay), Turned(rate), turnedComposed, keyRun: 1).ToArray(), 1e-5f, "the composed recurrence, in turns");
            AssertClose(expectedState, turnedComposed.ToArray(), 1e-5f, "the composed recurrence's memory, in turns");
        }

        foreach (int wrong in new[] { 3, 4, -1 })
        {
            _ = Failure<ArgumentException>(() => Tensor.GatedDelta(q, k, v, decay, rate, Start(), keyRun: wrong));
        }

        var weights = Of([batch, steps, heads, valueDim]);
        Tensor Loss(Tensor y) => (y * weights).Sum();
        GradCheck(device, [batch, steps, keyHeads, keyDim], x => Loss(Tensor.GatedDelta(x, k, v, decay, rate, Start())));
        GradCheck(device, [batch, steps, keyHeads, keyDim], x => Loss(Tensor.GatedDelta(q, x, v, decay, rate, Start())), scale: 0.5f);
        GradCheck(device, [batch, steps, heads, valueDim], x => Loss(Tensor.GatedDelta(q, k, x, decay, rate, Start())));
        GradCheck(device, [batch, steps, heads], x => Loss(Tensor.GatedDelta(q, k, v, x, rate, Start())), scale: 0.5f);
        GradCheck(device, [batch, steps, heads], x => Loss(Tensor.GatedDelta(q, k, v, decay, x, Start())), scale: 0.5f);

        // What a step keeps: one pass gives the bits of the operations it is made of, which a recorded pass runs.
        foreach (int columns in new[] { 1, heads, 67 })
        {
            var (input, shift, logRate) = (Of([batch, steps, columns], 30f), Of([columns], 2f), Of([columns], 2f));
            Tensor kept;
            using (Autograd.NoGrad())
            {
                kept = input.SoftplusDecay(shift, logRate);
            }

            using (var recorded = Tensor.From(input.ToArray(), input.Shape, device, requiresGrad: true))
            {
                AssertClose(recorded.SoftplusDecay(shift, logRate).ToArray(), kept.ToArray(), 0f, $"the share {columns} columns keep, bit for bit");
            }

            var part = Of([batch, steps, columns]);
            GradCheck(device, [batch, steps, columns], x => (x.SoftplusDecay(shift, logRate) * part).Sum());
            GradCheck(device, [columns], x => (input.SoftplusDecay(x, logRate) * part).Sum());
            GradCheck(device, [columns], x => (input.SoftplusDecay(shift, x) * part).Sum());
            _ = Failure<ArgumentException>(() => input.SoftplusDecay(Of([columns + 1]), logRate));
        }

        foreach (var (kernel, dilation) in new[] { (4, 1), (3, 2), (1, 1) })
        {
            int channels = 11, before = (kernel - 1) * dilation;
            var (x, taps, shares) = (Of([batch, steps, channels]), Of([kernel, channels]), Of([batch, steps, channels]));
            float[] past = RandomArray(random, batch * before * channels);
            Tensor History() => Tensor.From(past, [batch, before * channels], device);
            foreach (bool silu in new[] { false, true })
            {
                var (a, b, c) = (History(), History(), History());
                Tensor full, cut;
                using (Autograd.NoGrad())
                {
                    full = x.CausalDepthwise(taps, a, dilation, silu);
                    cut = Tensor.Concat([.. new[] { (0, 1), (1, 2), (3, steps - 3) }.Select(p => Part(x, p.Item1, p.Item2).CausalDepthwise(taps, b, dilation, silu))], 1);
                }

                string what = $"convolution of {kernel} taps {dilation} apart{(silu ? " through SiLU" : "")}";
                AssertClose(full.ToArray(), cut.ToArray(), 1e-5f, $"{what} in pieces");
                using var recorded = Tensor.From(x.ToArray(), x.Shape, device, requiresGrad: true);
                AssertClose(full.ToArray(), recorded.CausalDepthwise(taps, c, dilation, silu).ToArray(), 1e-5f, $"{what}, composed");
                if (before > 0)
                {
                    AssertClose(a.ToArray(), b.ToArray(), 0f, $"{what}: the last inputs kept in pieces");
                    AssertClose(a.ToArray(), c.ToArray(), 0f, $"{what}: the last inputs kept, composed");
                }

                GradCheck(device, [batch, steps, channels], y => (y.CausalDepthwise(taps, History(), dilation, silu) * shares).Sum());
                GradCheck(device, [kernel, channels], y => (x.CausalDepthwise(y, History(), dilation, silu) * shares).Sum());
            }
        }
    }

    // ---------------------------------------------------------------------------------------------- the states

    internal static void GroupOperations(Device device)
    {
        var random = new Random(29);
        // The reductions of the row norms are measured choices on Vulkan (subgroups or workgroup memory): their sums differ in
        // the last bits from one kernel to another there, never by more than this.
        float normTolerance = device.Type == DeviceType.Vulkan ? 2e-6f : 0f;
        foreach (var (rows, steps, groups, size) in new[] { (1, 1, 4, 2048), (1, 7, 4, 640), (3, 2, 3, 5), (2, 1, 1, 33), (2, 3, 9, 300), (1, 40, 4, 64), (1, 1, 6, 1) })
        {
            int width = groups * size;
            string what = $"[{rows}, {steps}, {groups} x {size}]";
            Tensor Values(int last, float scale) => Tensor.From([.. Enumerable.Range(0, rows * steps * last).Select(i => i % 97 == 5 ? 0f : (float)(random.NextDouble() * 2 - 1) * scale)], [rows, steps, last], device);

            using var x = Values(width, 3f);
            using var gates = Values(width, 40f);
            using var shares = Values(groups, 30f);
            using var added = Values(size, 2f);
            using var gain = Tensor.From([.. Enumerable.Range(0, width).Select(_ => (float)random.NextDouble())], [width], device);
            foreach (float offset in new[] { 0f, 1f })
            {
                using var fused = x.RmsNormGroups(gain, groups, 1e-6f, offset);
                using var apart = x.Reshape(-1, size).RmsNormalize(1e-6f).Reshape(rows, steps, width).GroupAffine(offset == 0f ? gain : gain + offset, null, width, 1);
                Same(apart, fused, normTolerance, $"{what} normalized, gains + {offset}");
                x.RequiresGrad = true;
                using var recorded = x.RmsNormGroups(gain, groups, 1e-6f, offset);
                x.RequiresGrad = false;
                Same(recorded, fused, normTolerance, $"{what} normalized while recorded, gains + {offset}");
            }

            using var silu = gates.Silu(0.3f);
            using var siluApart = (gates * 0.3f).Silu();
            Same(siluApart, silu, 0f, $"{what} through the scaled SiLU");

            // A sum over groups of one value is a row sum elsewhere, in another order.
            using var mean = x.GatedGroupMean(gates, groups);
            using var meanApart = (gates.Sigmoid() * x).Reshape(rows, steps, groups, size).Mean(2);
            Same(meanApart, mean, size == 1 ? 1e-6f : 0f, $"{what}, the gated mean");

            using var grown = x.AddGatedGroups(added, shares, 1f / groups, 2f);
            using var share = (shares * (1f / groups)).Sigmoid() * 2f;
            using var grownApart = x + added.Reshape(rows, steps, 1, size).Expand(rows, steps, groups, size).GroupAffine(share.Reshape(rows * steps * groups), null, rows * steps * groups, size)
                .Reshape(rows, steps, width);
            Same(grownApart, grown, 0f, $"{what}, a row added to each group");
        }

        using var three = Tensor.From(new float[12], [1, 2, 6], device);
        using var four = Tensor.From(new float[4], [4], device);
        ThrowsNaming<ArgumentException>(() => three.RmsNormGroups(four, 4, 1e-6f), "6 values as 4 groups", "4 groups");
        ThrowsNaming<ArgumentException>(() => three.RmsNormGroups(four, 3, 1e-6f), "a gain of 4 values for 6", "gain of 4");
        ThrowsNaming<ArgumentException>(() => three.GatedGroupMean(four, 3), "gates of another shape", "Gates");
        ThrowsNaming<ArgumentException>(() => three.AddGatedGroups(three, three), "an added row as wide as every group together", "[.., size]");

        void Same(Tensor expected, Tensor actual, float tolerance, string what)
        {
            Check(expected.Shape.SequenceEqual(actual.Shape), $"{what}: {Tensor.FormatShape(actual.Shape)} for {Tensor.FormatShape(expected.Shape)}");
            float[] e = expected.ToArray(), a = actual.ToArray();
            for (int i = 0; i < e.Length; i++)
            {
                Check(tolerance == 0f ? BitConverter.SingleToInt32Bits(e[i]) == BitConverter.SingleToInt32Bits(a[i]) : MathF.Abs(e[i] - a[i]) <= tolerance * MathF.Max(1f, MathF.Abs(e[i])),
                    $"{what}, value {i}: {a[i]:R} for {e[i]:R} ({device.Type})");
            }
        }
    }

    internal static void ContextStates(Device device)
    {
        object layer = new(), other = new();
        using var context = new DecodingContext(device, 2, 32) { StateSaves = 2 };

        // Steps whose layer adds `value` to its state and writes a row for every fourth position.
        void Step(int steps, float value, CancellationToken cancellation = default, bool withdraw = false)
        {
            context.Cancellation = cancellation;
            context.BeginStep(steps);
            var state = context.StateFor(layer, "sum", 3);
            var rows = context.RowsFor(layer, "rows", 2, 4);
            state.AddInPlace(value);
            for (int p = context.Length; p < context.Length + steps; p++)
            {
                if (p % 4 == 3)
                {
                    using var row = Tensor.From([p, value, -p, value], [2, 2], device);
                    rows.Backend.Copy2D(row.Storage, 0, 2, rows.Storage, p / 4 * 2, rows.Shape[1] * 2, 2, 2, accumulate: false);
                }
            }

            if (withdraw)
            {
                context.CancelStep();
            }
            else
            {
                context.EndStep(steps);
            }

            context.Cancellation = CancellationToken.None;
        }

        // The state's values within a step that is withdrawn, announced so that nothing is lost.
        float[] State()
        {
            using var source = new CancellationTokenSource();
            context.Cancellation = source.Token;
            context.BeginStep(1);
            float[] values = context.StateFor(layer, "sum", 3).ToArray();
            context.CancelStep();
            context.Cancellation = CancellationToken.None;
            return values;
        }

        Check(!context.HasStates && context.RestorableTo(0) == 0, "a context without states");
        Step(5, 1f);
        Check(context.HasStates && context.Length == 5 && context.StateBytes > 0 && context.RestorableTo(4) == 0 && context.RestorableTo(5) == 5, "states kept; an unsaved position is not one to go back to");
        context.SaveStates();
        Step(3, 10f);
        context.SaveStates();
        Step(12, 100f);
        Check(context.Length == 20 && context.RestorableTo(19) == 8 && context.RestorableTo(8) == 8 && context.RestorableTo(7) == 5 && context.RestorableTo(4) == 0,
            $"saved positions: {context.RestorableTo(19)}, {context.RestorableTo(8)}, {context.RestorableTo(7)}, {context.RestorableTo(4)}");
        try
        {
            context.Truncate(10);
            Check(false, "going back to a position whose states were not saved should be refused");
        }
        catch (InvalidOperationException e)
        {
            Check(e.Message.Contains("go back to 8", StringComparison.Ordinal), e.Message);
        }

        context.Truncate(8);
        Check(context.Length == 8 && State().All(v => v == 11f), $"the saved state is back: {string.Join(", ", State())}");
        context.BeginStep(1);
        float[] kept = context.RowsFor(layer, "rows", 2, 4).ToArray();
        Check(kept[0] == 3f && kept[2] == 7f, $"the rows before it stay: {string.Join(", ", kept.Take(4))}");
        Check(Fails(() => context.StateFor(other, "late", 1)), "a layer that asks for its state after positions it did not see should be refused");
        context.CancelStep();

        // A step that may be withdrawn: the state from before it is put back. One that was not announced loses it.
        using (var source = new CancellationTokenSource())
        {
            Step(2, 1000f, source.Token, withdraw: true);
        }

        Check(context.Length == 8 && State().All(v => v == 11f), "a withdrawn step's change is taken back");
        Step(2, 1000f, withdraw: true);
        Check(Fails(() => context.BeginStep(1)), "a state lost with a withdrawn step should be refused");
        context.Truncate(8);
        Check(State().All(v => v == 11f), "going back to a saved position mends it");

        // Rows of the batch reordered: the states and their copies follow.
        context.BeginStep(1);
        context.StateFor(layer, "sum", 3).Load([1, 1, 1, 2, 2, 2]);
        context.EndStep(1);
        context.SaveStates();
        context.ReorderRows([1, 1]);
        Check(State().All(v => v == 2f), "the states follow the rows");
        Step(1, 5f);
        context.Truncate(9);
        Check(State().All(v => v == 2f), "their copies too");
        context.Reset();
        Check(!State().Any(v => v != 0f), "a reset empties them");
    }

    // ---------------------------------------------------------------------------------------------- against plain loops

    internal static void PartsMatchReference(Device device)
    {
        var faults = new FaultList();
        foreach (var (name, spec) in PartSpecs)
        {
            faults.Try(name, () =>
            {
                var back = DecoderSpec.FromJson(JsonNode.Parse(spec.ToJson().ToJsonString())!.AsObject());
                Check(back.ToJson().ToJsonString() == spec.ToJson().ToJsonString() && back.SequenceMixer == spec.SequenceMixer && back.Residual == spec.Residual
                    && back.TokenMemory == spec.TokenMemory && back.KeySelector == spec.KeySelector, $"{name}: JSON round trip: {spec.ToJson().ToJsonString()}");
                var weights = new PartWeights(61);
                using var model = spec.Build(weights, new DecoderBuildOptions { Device = device });
                long parameters = model.Parameters().Sum(p => (long)p.Size);
                Check(parameters == spec.ParameterCount - spec.TokenTableValues, $"{name}: {parameters} parameters; the spec counts {spec.ParameterCount}, {spec.TokenTableValues} of them a table's");
                using var input = PartInput(PartIds, device);
                using var logits = model.Predict(input);
                float[] reference = PartsReference(spec, weights, PartIds);
                AssertClose(reference, logits.ToArray(), 1e-3f, name);
                model.Train();
                using var scope = new TensorScope();
                AssertClose(reference, model.Forward(input).ToArray(), 1e-3f, $"{name} (training path)");
            });
        }

        faults.Throw();
    }

    // ---------------------------------------------------------------------------------------------- cached

    internal static void PartsCached(Device device)
    {
        var faults = new FaultList();
        foreach (var (name, spec) in PartSpecs)
        {
            faults.Try(name, () => PartsCached(name, spec, device, faults));
        }

        faults.Throw();
    }

    private static void PartsCached(string name, DecoderSpec spec, Device device, FaultList faults)
    {
        int length = PartIds.Length, vocabulary = spec.Vocabulary;
        using var model = spec.Build(new PartWeights(62), new DecoderBuildOptions { Device = device });
        model.Eval();
        using var sequence = PartInput(PartIds, device);
        float[] full = model.Predict(sequence).ToArray();
        using var noGrad = Autograd.NoGrad();

        // The logits of PartIds fed from where the context is, in these pieces.
        float[] Fed(DecodingContext context, params int[] pieces)
        {
            var logits = new List<float>();
            foreach (int piece in pieces)
            {
                using var scope = new TensorScope();
                logits.AddRange(model.ForwardCached(PartInput(PartIds.AsSpan(context.Length, piece).ToArray(), device), context).ToArray());
            }

            return [.. logits];
        }

        foreach (int[] pieces in new int[][] { [.. Enumerable.Repeat(1, length)], [length], [4, 1, 1, 7, 2, 1, 4], [11, 9] })
        {
            string what = $"{name}, cached in pieces of {string.Join(", ", pieces)}";
            faults.Try(what, () =>
            {
                using var context = new DecodingContext(device, 1, 64);
                AssertClose(full, Fed(context, pieces), 1e-3f, what);
            });
        }

        faults.Try($"{name}, from a saved position", () =>
        {
            using var context = new DecodingContext(device, 1, 64);
            Fed(context, 9);
            context.SaveStates();
            Fed(context, 1, 6);
            context.Truncate(9);
            AssertClose(full[(9 * vocabulary)..], Fed(context, 1, 3, 7), 1e-3f, $"{name}, from a saved position again");
        });

        faults.Try($"{name}, rows exchanged", () =>
        {
            int[] other = [.. PartIds.Reverse()];
            using var otherInput = PartInput(other, device);
            float[] otherFull = model.Predict(otherInput).ToArray();
            using var context = new DecodingContext(device, 2, 64);
            using var scope = new TensorScope();
            model.ForwardCached(PartInput([.. PartIds[..10], .. other[..10]], device, 2), context);
            context.ReorderRows([1, 0]);
            float[] rest = model.ForwardCached(PartInput([.. other[10..], .. PartIds[10..]], device, 2), context).ToArray();
            AssertClose([.. otherFull[(10 * vocabulary)..], .. full[(10 * vocabulary)..]], rest, 1e-3f, $"{name}, rows exchanged");
        });

        // Rows of different lengths: the shorter one's first positions are filling.
        const int Padding = 5;
        faults.Try($"{name}, rows of different lengths", () =>
        {
            int[] shorter = PartIds[..(length - Padding)], rows = [.. PartIds, .. Enumerable.Repeat(1, Padding), .. shorter];
            using var context = new DecodingContext(device, 2, 64);
            context.SetRowStarts([0, Padding]);
            using var scope = new TensorScope();
            var logits = new List<float[]>();
            try
            {
                foreach (var (from, count) in new[] { (0, 3), (3, 8), (11, 1), (12, 8) })
                {
                    logits.Add(model.ForwardCached(PartInput([.. rows[from..(from + count)], .. rows[(length + from)..(length + from + count)]], device, 2), context).ToArray());
                }
            }
            catch (NotSupportedException e) when (spec.KeySelector is not null)
            {
                Check(e.Message.Contains("different lengths", StringComparison.Ordinal), e.Message);
                return;
            }

            Check(spec.KeySelector is null, $"{name}: rows of different lengths past the selector's budget should be refused");
            float[] Row(int row) => [.. logits.SelectMany(l => l.Skip(row * l.Length / 2).Take(l.Length / 2))];
            AssertClose(full, Row(0), 1e-3f, $"{name}, the longer of two rows");
            AssertClose(full[..(shorter.Length * vocabulary)], Row(1)[(Padding * vocabulary)..], 1e-3f, $"{name}, the shorter of two rows");
        });
    }

    // ---------------------------------------------------------------------------------------------- stored weights

    // A type no format has: 16 codes of 5 bits into a table of 32 levels, scaled by a float16 (12 bytes a block), known by its
    // decoder alone.
    internal static ElementType MadeUpTableType()
    {
        var levels = new BlockTable([.. Enumerable.Range(0, 32).Select(i => MathF.Sinh((i - 15.5f) / 6f))]);
        return new ElementType
        {
            Name = "made_up_levels", Summary = "16 codes of 5 bits into 32 levels, a float16 scale", BlockSize = 16, BlockBits = 96, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(16, 12, (b, i) => b.Half(0) * b.Table(levels, ((b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15) | (((b.UInt16(10) >> i) & 1) << 4))),
        };
    }

    // Every linear layer below a module with the name its weights are stored under.
    private static IEnumerable<(string Path, Linear Layer)> NamedLinears(Module module, string path = "")
    {
        foreach (var child in module.Children())
        {
            string own = child.Name ?? "", name = path.Length == 0 ? own : $"{path}.{own}";
            if (child is Linear linear)
            {
                yield return (name, linear);
            }

            foreach (var inner in NamedLinears(child, name))
            {
                yield return inner;
            }
        }
    }

    internal static void PartsStored(Device device)
    {
        var madeUp = MadeUpTableType();
        ElementTypes.Register(madeUp);
        try
        {
            var faults = new FaultList();
            using var input = PartInput(PartIds, device);
            foreach (var (name, small) in PartSpecs)
            {
                var spec = small with { Dim = 32, FfDim = 32 };
                foreach (string type in new[] { "bfloat16", "q8_0", "q4_k", "int4", madeUp.Name })
                {
                    faults.Try($"{name}, {type}", () =>
                    {
                        using var stored = spec.Build(new PartWeights(63), new DecoderBuildOptions { Device = device, PackedFormatName = type });

                        // The same model over the values these weights store.
                        var values = new PartWeights(63);
                        int held = 0;
                        foreach (var (path, layer) in NamedLinears(stored))
                        {
                            if (layer.PackedWeight is { } packed)
                            {
                                using var expanded = packed.Dequantize();
                                values.Values[$"{path}.weight"] = expanded.ToArray();
                                held++;
                            }
                        }

                        Check(held > 5, $"{held} projections are stored in it");
                        using (var ids = Tensor.From([.. Enumerable.Range(0, spec.Vocabulary).Select(i => (float)i)], [1, spec.Vocabulary], device))
                        using (Autograd.NoGrad())
                        using (var rows = stored.Descendants().OfType<Embedding>().First().Forward(ids))
                        {
                            values.Values["embed.weight"] = rows.ToArray();
                        }

                        foreach (var (layer, memory) in stored.Descendants().OfType<HashedNgramMemory>().Select((m, i) => (Enumerable.Range(0, spec.Layers).Where(spec.HasTokenMemory).ElementAt(i), m)))
                        {
                            var all = new float[memory.Table.Rows * memory.Table.Width];
                            memory.Table.Read([.. Enumerable.Range(0, (int)memory.Table.Rows).Select(r => (long)r)], all);
                            int parts = spec.TokenMemory!.Int("parts"), part = all.Length / parts;
                            for (int i = 0; i < parts; i++)
                            {
                                values.Values[$"layers.{layer}.memory.table.{i}.weight"] = all[(i * part)..((i + 1) * part)];
                            }
                        }

                        using var original = spec.Build(values, new DecoderBuildOptions { Device = device });
                        float[] expected = original.Predict(input).ToArray(), actual = stored.Predict(input).ToArray();
                        AssertClose(expected, actual, 5e-3f * Math.Max(1f, expected.Max(MathF.Abs)), $"{name}, {type}: {held} projections, the embedding and the token table against their values in float32");
                    });
                }
            }

            faults.Throw();
        }
        finally
        {
            ElementTypes.Unregister(madeUp.Name);
        }
    }

    // ---------------------------------------------------------------------------------------------- the token table

    internal static void NgramRows(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(NgramRows)))
        {
            return;
        }

        var ngrams = new HashedNgrams(23, 3, 2, 40, 8, 1234, 0, 0);
        Check(ngrams.Heads == 4 && ngrams.Rows == 184, $"{ngrams.Heads} heads over {ngrams.Rows} rows (primes 41, 43, 47 and 53)");
        long[] Rows(HashedNgrams of, params int[] tokens)
        {
            var rows = new long[(tokens.Length - of.Longest + 1) * of.Heads];
            of.RowsOf(tokens, rows);
            return rows;
        }

        // The hashes given as they are name the rows those computed do; ones that do not agree are refused.
        var (multipliers, sizes, offsets) = ngrams.Hashes;
        var given = new HashedNgrams(2, 0, multipliers, sizes, offsets, ngrams.Rows);
        Check(given is { Longest: 3, HeadsPerRun: 2, Heads: 4, Rows: 184, End: 0 } && Rows(given, 3, 17, 5, 0, 22, 9).SequenceEqual(Rows(ngrams, 3, 17, 5, 0, 22, 9)), "the rows of given hashes");
        Check(Failure<ArgumentException>(() => new HashedNgrams(3, 0, ngrams.Hashes.Multipliers, ngrams.Hashes.Sizes, ngrams.Hashes.Offsets, 184)).Message.Contains("6 heads", StringComparison.Ordinal), "sizes of other heads");
        Check(Failure<ArgumentException>(() => new HashedNgrams(2, 0, ngrams.Hashes.Multipliers, ngrams.Hashes.Sizes, ngrams.Hashes.Offsets, 183)).Message.Contains("Head 3", StringComparison.Ordinal), "a head past the table");

        // A run at the start of a text reads the end token, not what is before it.
        Check(Rows(ngrams, 5, 0, 7, 9).SequenceEqual(Rows(ngrams, 0, 0, 7, 9)), "a run read across an end token");
        Check(!Rows(ngrams, 5, 6, 7).SequenceEqual(Rows(ngrams, 4, 6, 7)) && Rows(ngrams, 5, 6, 7)[..2].SequenceEqual(Rows(ngrams, 4, 6, 7)[..2]), "the runs of two read two tokens, those of three all three");
        Check(Rows(ngrams, 1, 2, 3, 4, 5).AsSpan(8).SequenceEqual(Rows(ngrams, 3, 4, 5)), "a piece names the rows the whole does");
        Check(Rows(ngrams, 9, 8, 7).Select((r, i) => r >= new[] { 0, 41, 84, 131 }[i] && r < new[] { 41, 84, 131, 184 }[i]).All(x => x), "each head has rows of its own");

        // What transformers' model of this embedding names (5.27.1), a text's start before the first token.
        foreach (var (of, tokens, expected) in new (HashedNgrams, int[], long[])[]
        {
            (ngrams, [3, 17, 5, 0, 22, 9, 0, 0, 4],
                [25, 66, 122, 167, 20, 56, 110, 132, 4, 72, 94, 160, 0, 49, 128, 166, 33, 81, 112, 183, 1, 55, 111, 152, 0, 64, 130, 158, 0, 41, 84, 131, 6, 60, 119, 179]),
            (new HashedNgrams(23, 3, 2, 40, 8, 1234, 1, 0), [3, 17, 5, 0, 22, 9, 0, 0, 4],
                [30, 94, 148, 234, 47, 117, 142, 222, 19, 68, 152, 255, 52, 93, 130, 226, 43, 92, 169, 224, 50, 91, 151, 211, 11, 108, 152, 188, 0, 59, 120, 187, 40, 65, 135, 226]),
            (new HashedNgrams(248320, 3, 8, 10007, 512, 1234, 1, 248044), [5, 248319, 100000, 248044, 77, 200001],
                [4995, 14508, 25781, 34045, 45996, 51533, 69360, 71667, 87479, 98088, 108571, 118291, 130487, 133190, 151632, 155557, 5073, 18773, 29228, 38636, 48672, 60609, 67711, 72933,
                 85143, 100215, 108756, 116985, 130619, 135597, 150615, 162714, 1894, 17767, 25602, 37707, 50323, 56553, 64105, 74886, 81566, 94080, 102528, 113348, 124194, 136779, 151157, 160741,
                 5720, 12083, 23450, 35765, 46670, 54367, 67420, 76747, 88455, 95457, 111431, 119840, 127402, 139582, 144164, 155384, 8906, 11478, 29095, 40556, 43287, 54361, 70918, 80762,
                 88626, 97916, 109068, 119418, 126939, 133950, 146420, 153192, 2335, 17842, 30393, 39807, 48545, 55190, 61322, 71989, 81998, 101596, 110768, 120528, 125612, 136785, 148634, 155423]),
            (new HashedNgrams(1000, 4, 1, 100, 1, 99, 0, 7), [1, 2, 3, 7, 4, 999], [98, 137, 302, 69, 138, 246, 75, 160, 290, 64, 133, 230, 17, 109, 306, 16, 113, 279]),
        })
        {
            long[] rows = Rows(of, [.. Enumerable.Repeat(of.End, of.Longest - 1), .. tokens]);
            Check(rows.SequenceEqual(expected), $"{of}: rows {string.Join(", ", rows)}, expected {string.Join(", ", expected)}");
        }
    }

    internal static void RowTableKindsAgree(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(RowTableKindsAgree)))
        {
            return;
        }

        const int Width = 12;
        var weights = new PartWeights(7);
        int[] partRows = [5, 9, 1];
        long[] rows = [0, 14, 4, 5, 13, 5, 2];
        float[] Read(string kind, string? type)
        {
            using var table = RowTables.Get(kind).Open(new RowTableRequest(weights, "table", partRows, Width, type));
            Check(table.Rows == 15 && table.Width == Width && table.HeldBytes > 0 == (kind == RowTables.Memory || type is not null),
                $"{kind} {type}: {table.Rows} rows of {table.Width}, {table.HeldBytes} bytes held, {table.Format}");
            Check(Fails(() => table.Read([15], new float[Width])), $"{kind}: a row past the table should be refused");
            var values = new float[rows.Length * Width];
            table.Read(rows, values);
            return values;
        }

        float[] file = Read(RowTables.File, null);
        float[] all = [.. Enumerable.Range(0, 3).SelectMany(i => weights.Values[$"table.{i}.weight"])];
        AssertClose([.. rows.SelectMany(r => all.Skip((int)r * Width).Take(Width))], file, 0f, "rows from the file");
        AssertClose(file, Read(RowTables.Auto, null), 0f, "auto without a type");
        AssertClose(file, Read(RowTables.Memory, null), 2e-3f, "in memory, bfloat16");
        AssertClose(file, Read(RowTables.Memory, "float32"), 0f, "in memory, float32");
        AssertClose(file, Read(RowTables.Auto, "q8_0"), 1e-2f, "in memory, q8_0 (blocks of 32 values over rows of 12)");
        AssertClose(file, Read(RowTables.Auto, "q4_k"), 0.1f, "in memory, q4_k (blocks of 256)");
        Check(Fails(() => Read(RowTables.File, "q8_0")), "a type for a table read from its file should be refused");
        Check(Fails(() => RowTables.Get("nowhere")), "a kind nobody registered should be refused");
    }

    // ---------------------------------------------------------------------------------------------- generation

    internal static void PartsGenerate(Device device)
    {
        var tokenizer = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,<>|/_{}\":\n");
        using var model = (EveryPart with { Vocabulary = tokenizer.VocabularySize }).Build(null, new DecoderBuildOptions { Device = device, Seed = 3 });
        var options = new GenerationOptions { Seed = 5, NumPredict = 10, Temperature = 0.8f, TopK = 5, RepeatPenalty = 1.1f, ChunkSize = 3, NumCtx = 64 };
        var kept = new TextGenerator(model, tokenizer, 64) { SharePrefix = true };
        string last = "";

        // The tokens read from the cache at least: none, a prompt again (its states are saved at its end, past the last id fed
        // again), one that starts as the last, another, and one that goes on from the last reply's end.
        foreach (var (prompt, least) in new[] { ("the quick brown fox", 0), ("the quick brown fox jumps over", 19), ("the quick brown fox jumps over", 19), ("the lazy dog", 0), ("", 12) })
        {
            string text = prompt.Length > 0 ? prompt : "the lazy dog" + last;
            string expected = new TextGenerator(model, tokenizer, 64) { KeepCache = false }.Generate(text, options).Text;
            var (actual, _, stats) = kept.Generate(text, options);
            Check(actual == expected, $"'{text}' → '{actual}' with the kept cache, '{expected}' without");
            Check(stats.CachedTokens >= least && kept.PageStats is null, $"'{text}': {stats.CachedTokens} tokens read from the cache, at least {least}; no pages");
            last = actual;
        }

        Check(Fails(() => kept.Generate("the", options with { Draft = new TextGenerator(model, tokenizer, 64) })) && Fails(() => kept.StartDraft([1, 2], options)),
            "a model with states takes no draft and drafts for none");
        kept.ReleaseCache();
    }

    // ---------------------------------------------------------------------------------------------- recorded steps

    // The logits [step, row, vocabulary] of ids [rows, length] after the first `prompt` positions, fed a token a row at a time:
    // each step run as it is, or, after the first, a recorded one replayed. The whole twice over one context, the second time
    // with what the first recorded.
    private static float[] SteppedLogits(Sequential network, int vocabulary, int[] ids, int rows, int prompt, int capacity, Device device, bool record, out ComputeGraph? step, int[]? starts = null)
    {
        int length = ids.Length / rows;
        using var noGrad = Autograd.NoGrad();
        using var context = new DecodingContext(device, rows, capacity) { GrowCaches = false };
        using var next = Tensor.Zeros([rows], device);
        using var logits = Tensor.Zeros([rows, vocabulary], device);
        var all = new List<float>();
        ComputeGraph? graph = null;
        void Step() => logits.CopyFrom(network.ForwardCached(next.Reshape(rows, 1), context).Reshape(rows, vocabulary));
        for (int run = 0; run < 2; run++)
        {
            context.Reset();
            if (starts is not null && run == 0)                            // kept by a reset
            {
                context.SetRowStarts(starts);
            }

            using (new TensorScope())
            {
                network.ForwardCached(PartInput([.. Enumerable.Range(0, rows).SelectMany(r => ids.Skip(r * length).Take(prompt))], device, rows), context);
            }

            for (int t = prompt; t < length; t++)
            {
                next.Load([.. Enumerable.Range(0, rows).Select(r => (float)ids[r * length + t])]);
                if (record && (run > 0 || t > prompt))
                {
                    graph ??= context.CaptureStep(Step);
                    if (graph.IsRecorded && network.Descendants().Any(m => m is IStepInput))
                    {
                        ThrowsNaming<InvalidOperationException>(() => context.ReplayStep(graph), "a replay without the token ids", "token ids");
                    }

                    context.ReplayStep(graph, next);
                }
                else
                {
                    using var scope = new TensorScope();
                    Step();
                }

                Check(context.Length == t + 1, $"after position {t} the context is at {context.Length}");
                all.AddRange(logits.ToArray());
            }
        }

        graph?.Dispose();
        step = graph;
        return [.. all];
    }

    // A memory of an app that adds a part of each token's id, and does not say what a replay needs of them; it keeps a state.
    private sealed class EchoMemory : TokenMemory
    {
        public override Tensor Recall(Tensor flow, ReadOnlySpan<int> tokens, DecodingContext? context)
        {
            int n = flow.Shape[0], t = flow.Shape[1], width = flow.Shape[2];
            var values = new float[n * t * width];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = 0.01f * tokens[i / width] * (i % 3);
            }

            context?.StateFor(this, "seen", 1).AddInPlace(t);
            return Tensor.From(values, [n, t, width], flow.Device);
        }
    }

    private sealed class EchoMemoryKind : ITokenMemoryKind
    {
        public string Name => "tests.echo";

        public string Summary => "adds a part of each token's id (the tests')";

        public long ParameterCount(DecoderSpec spec, DecoderPart part, int layer) => 0;

        public long TableValues(DecoderSpec spec, DecoderPart part, int layer) => 0;

        public TokenMemory Build(IDecoderPartBuilder build) => new EchoMemory();
    }

    internal static void PartsRecorded(Device device)
    {
        const int Prompt = 4, Capacity = 24;
        var faults = new FaultList();
        bool records = device.Backend.SupportsGraphs;
        var whole = Part("compressed-top-k", ("heads", 2), ("dim", 8), ("budget", Capacity), ("ratio", 3));   // a context of its budget chooses nothing
        TokenMemories.Register(new EchoMemoryKind());
        try
        {
            foreach (var (name, spec) in new[]
            {
                ("a token memory over one stream", SmallSpec with { MaxPositions = 64, TokenMemory = NgramPart, TokenMemoryLayers = [true, false] }),
                ("every part, two memories", EveryPart with { KeySelector = whole, TokenMemoryLayers = [false, true, false, true] }),
                ("an app's memory", SmallSpec with { MaxPositions = 64, TokenMemory = Part("tests.echo"), TokenMemoryLayers = [true, false] }),
            })
            {
                bool own = spec.TokenMemory!.Type == "tests.echo";
                using var model = spec.Build(new PartWeights(64), new DecoderBuildOptions { Device = device });
                model.Eval();
                int[] other = [.. PartIds.Reverse()];
                foreach (var (what, ids, rows, starts) in new[]
                {
                    ("one row", PartIds, 1, (int[]?)null), ("two rows", [.. PartIds, .. other], 2, null),
                    ("rows of different lengths", [.. PartIds, .. Enumerable.Repeat(1, 3), .. other[..^3]], 2, new[] { 0, 3 }),
                })
                {
                    faults.Try($"{name}, {what}", () =>
                    {
                        float[] direct = SteppedLogits(model, spec.Vocabulary, ids, rows, Prompt, Capacity, device, record: false, out _, starts);
                        float[] replayed = SteppedLogits(model, spec.Vocabulary, ids, rows, Prompt, Capacity, device, record: true, out var step, starts);
                        AssertClose(direct, replayed, 1e-4f, $"{name}, {what}: replayed steps");
                        Check(step!.IsRecorded == (records && !own), $"{name}, {what}: the step is {(step.IsRecorded ? "" : "not ")}recorded ({step.FailureReason})");
                        Check(!own || !records || step.FailureReason!.Contains(nameof(IStepInput), StringComparison.Ordinal), $"{name}, {what}: {step.FailureReason}");
                    });
                }
            }
        }
        finally
        {
            TokenMemories.Unregister("tests.echo");
        }

        faults.Try("a generator", () =>
        {
            var tokenizer = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,<>|/_{}\":\n");
            using var model = (EveryPart with { Vocabulary = tokenizer.VocabularySize, KeySelector = whole }).Build(null, new DecoderBuildOptions { Device = device, Seed = 3 });
            foreach (int window in new[] { Capacity, Capacity + 8 })
            {
                var options = new GenerationOptions { Seed = 5, NumPredict = window - 10, Temperature = 0.8f, TopK = 5, RepeatPenalty = 1.1f, ChunkSize = 3, NumCtx = window };
                string expected = new TextGenerator(model, tokenizer, window) { KeepCache = false }.Generate("the quick", options with { UseGraph = false }).Text;
                var generator = new TextGenerator(model, tokenizer, window) { KeepCache = false, ReuseDecoding = true };
                foreach (string which in new[] { "a first reply", "a second one with what the first kept" })
                {
                    string text = generator.Generate("the quick", options).Text;
                    Check(text == expected, $"a window of {window}, {which}: '{text}', '{expected}' without a graph");
                }

                var step = generator.HeldDecoding.Step;
                Check(window <= Capacity ? step is not null && step.IsRecorded == records : step is null,
                    $"a window of {window} with a budget of {Capacity}: the step is {(step is null ? "run as it is" : step.IsRecorded ? "recorded" : $"replayed as it is ({step.FailureReason})")}");
                generator.ReleaseCache();
                if (window <= Capacity)                                    // past the budget the selector takes no rows of different lengths
                {
                    string[] Batch(bool graph) => [.. new TextGenerator(model, tokenizer, window).GenerateBatch(["the quick", "a dog"], options with { UseGraph = graph }).Select(r => r.Text)];
                    string[] batch = Batch(graph: true), plain = Batch(graph: false);
                    Check(batch.SequenceEqual(plain), $"a batch: '{string.Join("', '", batch)}', '{string.Join("', '", plain)}' without a graph");
                }
            }
        });
        faults.Throw();
    }

    // ---------------------------------------------------------------------------------------------- registries

    // A mixer of an app: half its input.
    private sealed class HalvingMixer : SequenceMixer
    {
        public override Tensor Mix(Tensor input, DecodingContext? context) => input * 0.5f;
    }

    private sealed class HalvingMixerKind(string name) : ISequenceMixerKind
    {
        public string Name => name;

        public string Summary => "halves its input (the tests')";

        public long ParameterCount(DecoderSpec spec, DecoderPart part) => 0;

        public long StateValues(DecoderSpec spec, DecoderPart part) => 0;

        public SequenceMixer Build(IDecoderPartBuilder build) => new HalvingMixer();
    }

    internal static void PartRegistries(Device device)
    {
        var plain = SmallSpec with { MaxPositions = 64 };
        foreach (var (registry, spec) in new[]
        {
            (nameof(SequenceMixers), plain with { SequenceMixer = Part("nobodys") }), (nameof(ResidualConnections), plain with { Residual = Part("nobodys") }),
            (nameof(TokenMemories), plain with { TokenMemory = Part("nobodys") }), (nameof(KeySelectors), plain with { KeySelector = Part("nobodys") }),
        })
        {
            try
            {
                using var _ = spec.Build(null, new DecoderBuildOptions { Device = device });
                Check(false, $"{registry}: a kind nobody registered should be refused");
            }
            catch (NotRegisteredException e)
            {
                Check(e.Message.Contains("nobodys", StringComparison.Ordinal) && e.Message.Contains(registry, StringComparison.Ordinal), e.Message);
            }
        }

        SequenceMixers.Register(new HalvingMixerKind("tests.half"));
        SequenceMixers.Register(new HalvingMixerKind("gated-delta"));
        try
        {
            foreach (var part in new[] { Part("tests.half"), MixerPart("silu") })
            {
                using var model = (plain with { SequenceMixer = part }).Build(null, new DecoderBuildOptions { Device = device });
                Check(model.Descendants().OfType<HalvingMixer>().Count() == 2, $"{part.Type}: the app's layer is built");
                using var input = PartInput(PartIds, device);
                Check(model.Predict(input).ToArray().All(float.IsFinite), "and runs");
            }

            Check(SequenceMixers.Default("gated-delta") is not HalvingMixerKind && SequenceMixers.Find("gated-delta") is HalvingMixerKind, "the library's stays behind the app's");
        }
        finally
        {
            SequenceMixers.Unregister("tests.half");
            SequenceMixers.Unregister("gated-delta");
        }

        Check(SequenceMixers.Find("gated-delta") is not null and not HalvingMixerKind && SequenceMixers.Find("tests.half") is null, "removed, the library's is back");
    }

    // ---------------------------------------------------------------------------------------------- training

    internal static void PartsTrain(Device device)
    {
        // No gradient goes through the choice of the positions a query reads: the key selectors' own weights stay.
        using var model = EveryPart.Build(null, new DecoderBuildOptions { Device = device, Seed = 9 });
        model.Train();
        var parameters = model.Parameters().ToList();
        var before = parameters.Select(p => p.ToArray()).ToList();
        var optimizer = new Adam(parameters, 0.01f);
        using var input = PartInput(PartIds[..^1], device);
        using var targets = Tensor.From([.. PartIds[1..].Select(i => (float)i)], [PartIds.Length - 1], device);
        var losses = new List<float>();
        for (int step = 0; step < 8; step++)
        {
            using var scope = new TensorScope();
            var loss = Losses.SparseCrossEntropy(model.Forward(input).Reshape(PartIds.Length - 1, SmallSpec.Vocabulary), targets);
            losses.Add(loss.Item());
            optimizer.ZeroGrad();
            loss.Backward();
            optimizer.Step();
        }

        Check(losses[^1] < 0.7f * losses[0], $"the loss falls: {string.Join(", ", losses)}");
        int still = parameters.Zip(before, (p, b) => p.ToArray().SequenceEqual(b)).Count(same => same);
        int selectors = model.Descendants().OfType<CompressedKeySelector>().Sum(s => s.Parameters().Count());
        Check(still == selectors, $"{still} of {parameters.Count} parameters did not move; {selectors} are the key selectors'");
    }
}
