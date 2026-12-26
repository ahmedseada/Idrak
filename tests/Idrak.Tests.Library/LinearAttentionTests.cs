// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;

// Linear attention over a per-sequence state (Tensor.LinearAttention, its forms and the CPU's fused kernels), the short
// causal convolution with its carry (Tensor.CausalConv), and the per-sequence state a decoding context keeps for them
// (DecodingContext.StateFor): every way against a float64 reference run token by token as the formulas define it.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] LinearAttentionGroup =
    [
        ("linear attention: a decoding context's per-sequence state: made [batch, ..shape] as its kind starts (the built-ins and a plug-in's), reset, gathered with the rows, counted in StateBytes, rewound only to a snapshot (CanTruncate, Truncate's refusal), moved between devices with its snapshots", LinearStateContract),
        ("linear attention: the device's fused kernels (rule additive and delta, gate none, per-head and per-key-channel) and the forms' composed path against the float64 reference over random configurations (heads grouped either way, fewer key heads read grouped or tiled, key and value dims off the vector width, beta or none, L2 norm or none, scale, sequences with their own starts, chunk lengths that do not divide the prompt), a prompt at once and then token by token, within the bound float32 arithmetic gives", LinearAttentionAgainstReference),
        ("linear attention: a plug-in's own forms (a rule reading before its write with a bonus for the current token, and a gate of its own) run by the composed path and match their own float64 reference; a plug-in's fused kernel for its pair is asked first; an unregistered form names the registered ones", LinearAttentionPluginForms),
        ("linear attention: the short causal convolution with its carry against the float64 reference (widths 1 to 5, bias or none, every activation, sequences with their own starts), a prompt at once equal to it in pieces and token by token", CausalConvAgainstReference),
    ];

    // ------------------------------------------------------------------ the state contract

    internal static void LinearStateContract(Device device)
    {
        var owner = new object();
        var other = new object();
        var filled = new FilledKind("filled-minus-one", -1f);
        SequenceStateSpec[] specs = [new("matrix", [2, 3, 4]), new("carry", [3, 5], SequenceStateKinds.CarryName), new("running", [2], "filled-minus-one")];
        using var context = new DecodingContext(device, 3, 64);
        var state = context.StateFor(owner, specs, [filled]);
        Check(state.Count == 3 && state[0].Shape.SequenceEqual([3, 2, 3, 4]) && state["carry"].Shape.SequenceEqual([3, 3, 5]), "the state's tensors are [batch, ..shape]");
        Check(state[0].ToArray().All(x => x == 0f) && state["running"].ToArray().All(x => x == -1f), "each tensor starts as its kind does (zeros; the plug-in's -1)");
        Check(ReferenceEquals(context.StateFor(owner, specs, [filled]), state), "the same owner gets the same state");
        Check(Throws<ArgumentException>(() => context.StateFor(owner, [new("matrix", [2, 3, 5])])), "other specs for the same owner are refused");
        Check(Throws<ArgumentException>(() => context.StateFor(other, [new("x", [2], "no-such-kind")])), "an unregistered kind is refused");
        Check(Throws<NotSupportedException>(() => context.StateFor(other, [new("x", [2], Type: Idrak.Abstraction.Types.BF16.Type)])), "a narrower element type is refused for now");
        long bytes = 4L * (3 * 24 + 3 * 15 + 3 * 2);
        Check(context.StateBytes == bytes, $"StateBytes counts the tensors ({context.StateBytes}, expected {bytes})");

        // Rows gathered (a beam's reorder), then reset.
        var values = Enumerable.Range(0, 3 * 24).Select(i => (float)i).ToArray();
        state[0].CopyFrom(values);
        context.ReorderRows([2, 2, 0]);
        var gathered = state[0].ToArray();
        Check(gathered.Take(24).SequenceEqual(values.Skip(48).Take(24)) && gathered.Skip(24).Take(24).SequenceEqual(values.Skip(48).Take(24))
            && gathered.Skip(48).SequenceEqual(values.Take(24)), "ReorderRows gathers each sequence's state rows");
        context.Reset();
        Check(state[0].ToArray().All(x => x == 0f) && state["running"].ToArray().All(x => x == -1f), "Reset sets every tensor back to its kind's start");

        // Rewinding: only to a snapshot.
        AdvanceLength(context, 4);
        state[0].FillInPlace(1f);
        Check(context.Snapshot(), "a snapshot is kept");
        Check(context.StateBytes == 2 * bytes, "a snapshot counts in StateBytes");
        AdvanceLength(context, 3);
        state[0].FillInPlace(2f);
        Check(!context.CanTruncate(5) && context.CanTruncate(4) && context.CanTruncate(7), "CanTruncate: the current length and the snapshots' only");
        Check(Throws<InvalidOperationException>(() => context.Truncate(5)), "Truncate refuses a length with no snapshot");
        Check(context.Length == 7 && state[0].ToArray().All(x => x == 2f), "a refused Truncate changes nothing");
        context.Truncate(4);
        Check(context.Length == 4 && state[0].ToArray().All(x => x == 1f), "Truncate to a snapshot restores the state there");

        // Moved with its snapshot to another device, when there is one.
        Check(context.MoveState(owner, device) == 0, "moving to the device it is on moves nothing");
        var elsewhere = device == Device.Cpu ? null : Device.Cpu;           // on another device's run: moved to the CPU
        if (elsewhere is not null)
        {
            long moved = context.MoveState(owner, elsewhere);
            var found = context.FindState(owner);
            Check(moved == 2 * state.Bytes && found is not null && found.Device == elsewhere && found[0].ToArray().All(x => x == 1f),
                $"MoveState moves the state and its snapshot to {elsewhere} ({moved} bytes)");
        }
    }

    // Moves a context's length on without a model (positions only): what a pass would leave.
    private static void AdvanceLength(DecodingContext context, int steps)
    {
        context.BeginStep(steps);
        context.EndStep(steps);
    }

    private sealed class FilledKind(string name, float value) : ISequenceStateKind
    {
        public string Name => name;

        public void Initialize(Tensor state) => state.FillInPlace(value);
    }

    // ------------------------------------------------------------------ linear attention against the reference

    // One configuration's operands (float32 for the device, the same values for the reference).
    private sealed record LinearCase(LinearAttentionShape Shape, int Sequences, int Tokens, float[] Q, float[] K, float[] V, float[]? Gate, float[]? Beta, float[] State,
        int[]? Starts, int Chunk);

    // A random configuration: head dims within [dimsFrom, dimsTo], up to `tokensTo` tokens a sequence.
    private static LinearCase RandomLinearCase(Random random, string rule, string gate, int dimsFrom = 1, int dimsTo = 36, int tokensTo = 40)
    {
        int keyHeads = random.Next(1, 4), valueHeads = random.Next(1, 4);
        int heads = keyHeads * valueHeads / Gcd(keyHeads, valueHeads) * random.Next(1, 3);
        int dk = random.Next(dimsFrom, dimsTo + 1), dv = random.Next(dimsFrom, dimsTo + 1);
        bool norm = random.Next(4) != 0 || rule == "delta";
        float scale = norm ? 1f / MathF.Sqrt(dk) : random.Next(2) == 0 ? 1f : 0.5f;
        var shape = new LinearAttentionShape(heads, keyHeads, valueHeads, dk, dv, rule, gate, norm ? LinearQueryKeyNorm.L2 : LinearQueryKeyNorm.None, 1e-6f, scale)
        {
            KeySharing = keyHeads < heads && random.Next(2) == 0 ? LinearHeadSharing.Tiled : LinearHeadSharing.Grouped,   // fewer key heads shared either way
        };
        int sequences = random.Next(1, 4), tokens = random.Next(1, tokensTo + 1);
        float keyRange = norm ? 1f : 1f / MathF.Sqrt(dk);
        float[] Values(int count, float lo, float hi) => [.. Enumerable.Range(0, count).Select(_ => lo + (hi - lo) * random.NextSingle())];
        var q = Values(sequences * tokens * keyHeads * dk, -1, 1);
        var k = Values(sequences * tokens * keyHeads * dk, -keyRange, keyRange);
        var v = Values(sequences * tokens * valueHeads * dv, -1, 1);
        float[]? g = gate switch
        {
            "per-head" => Values(sequences * tokens * heads, -1.5f, 0f),
            "per-key-channel" => Values(sequences * tokens * heads * dk, -1.5f, 0f),
            _ => null,
        };
        float[]? beta = random.Next(3) == 0 && rule != "delta" ? null : Values(sequences * tokens * heads, 0f, 1f);
        var state = Values(sequences * heads * dk * dv, -0.5f, 0.5f);
        int[]? starts = random.Next(3) == 0 ? [.. Enumerable.Range(0, sequences).Select(_ => random.Next(0, tokens))] : null;
        int[] chunks = [1, 2, 3, 5, 7, 16, tokens, tokens + 3];
        return new LinearCase(shape, sequences, tokens, q, k, v, g, beta, state, starts, chunks[random.Next(chunks.Length)]);
    }

    private static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);

    // The float64 reference: each sequence and state head token by token as the forms define it (their Reference), q and
    // k normalized and scaled here. Returns the outputs [sequences, tokens, heads, dv], the final state, and each output's
    // bound from float32 arithmetic (BoundOf).
    private static (double[] Y, double[] State, double[] Bound) LinearReference(LinearCase c, ILinearAttentionRule rule, ILinearAttentionGate gate, int chunk)
    {
        var s = c.Shape;
        int heads = s.Heads, dk = s.KeyDim, dv = s.ValueDim, tokens = c.Tokens;
        var y = new double[c.Sequences * tokens * heads * dv];
        var bound = new double[y.Length];
        var state = c.State.Select(x => (double)x).ToArray();
        var gateInput = gate.Input(s);
        int gatePer = gateInput?.Values ?? 0;
        for (int seq = 0; seq < c.Sequences; seq++)
        {
            int start = c.Starts?[seq] ?? 0;
            for (int h = 0; h < heads; h++)
            {
                int kh = s.KeyHeadOf(h), vh = s.ValueHeadOf(h);
                var head = state.AsSpan((seq * heads + h) * dk * dv, dk * dv);
                double largest = Frobenius(head);
                for (int t = start; t < tokens; t++)
                {
                    var q = Row(c.Q, ((seq * tokens + t) * s.KeyHeads + kh) * dk, dk, s.QueryKeyNorm, s.NormEps, s.Scale);
                    var k = Row(c.K, ((seq * tokens + t) * s.KeyHeads + kh) * dk, dk, s.QueryKeyNorm, s.NormEps, 1f);
                    var v = c.V.AsSpan(((seq * tokens + t) * s.ValueHeads + vh) * dv, dv).ToArray().Select(x => (double)x).ToArray();
                    var g = c.Gate is null ? [] : c.Gate.AsSpan(((seq * tokens + t) * heads + h) * gatePer, gatePer).ToArray().Select(x => (double)x).ToArray();
                    double[] inputs = c.Beta is null ? [] : [c.Beta[(seq * tokens + t) * heads + h]];
                    var output = new double[dv];
                    var gateValues = g;
                    rule.Reference(head, st => gate.Reference(st, dk, dv, gateValues), q, k, v, inputs, output);
                    largest = Math.Max(largest, Frobenius(head));
                    int at = ((seq * tokens + t) * heads + h) * dv;
                    double qNorm = Math.Sqrt(q.Sum(x => x * x));
                    double kNorm = Math.Sqrt(k.Sum(x => x * x));
                    double vNorm = Math.Sqrt(v.Sum(x => x * x));
                    for (int b = 0; b < dv; b++)
                    {
                        y[at + b] = output[b];
                        bound[at + b] = BoundOf(dk + dv + chunk + (t - start), qNorm * largest + qNorm * kNorm * vNorm * Math.Min(chunk, t - start + 1) + Math.Abs(output[b]));
                    }
                }
            }
        }

        return (y, state, bound);
    }

    // The bound float32 arithmetic gives an output: |error| ≤ 8 · γ_n · M with γ_n = n·u / (1 − n·u), u = 2⁻²⁴, n the
    // longest chain of float32 operations one output's value goes through (the dot products over the key and value dims,
    // the chunk's terms and the tokens the state carries) and M the sum of the magnitudes of its terms (the query against
    // the largest state so far, the chunk's terms and the value itself); 8 covers the operations around them (the norm,
    // the exponentials, the β and the gate's factors, each within a few units of the last place).
    private static double BoundOf(int n, double magnitude)
    {
        const double U = 1.0 / (1 << 24);
        double gamma = n * U / (1 - n * U);
        return 8 * gamma * magnitude + 1e-30;
    }

    private static double Frobenius(ReadOnlySpan<double> m)
    {
        double sum = 0;
        foreach (double x in m)
        {
            sum += x * x;
        }

        return Math.Sqrt(sum);
    }

    // A q or k row in float64: normalized (L2) and scaled as the operation does.
    private static double[] Row(float[] values, int at, int dim, LinearQueryKeyNorm norm, float eps, float scale)
    {
        var row = values.AsSpan(at, dim).ToArray().Select(x => (double)x).ToArray();
        double f = scale;
        if (norm == LinearQueryKeyNorm.L2)
        {
            f = scale / Math.Sqrt(row.Sum(x => x * x) + eps);
        }

        return [.. row.Select(x => x * f)];
    }

    // Runs a case on the device: the prompt at once (`split` 0), or the first `split` tokens at once and the rest token by
    // token, by the forms `rule` and `gate` resolve to among `provided`.
    private static (float[] Y, float[] State) LinearOnDevice(LinearCase c, Device device, int split, IEnumerable<object>? provided, string? rule = null, string? gate = null)
    {
        var s = c.Shape with { Rule = rule ?? c.Shape.Rule, Gate = gate ?? c.Shape.Gate };
        using var scope = new TensorScope();
        int heads = s.Heads, n = c.Tokens;
        using var state = Tensor.From(c.State, [c.Sequences, heads, s.KeyDim, s.ValueDim], device);
        var y = new float[c.Sequences * n * heads * s.ValueDim];
        int done = 0;
        while (done < n)
        {
            int count = split > 0 && done == 0 ? Math.Min(split, n) : split > 0 ? 1 : n;
            Tensor Part(float[] all, int perToken) => Tensor.From(Slice(all, c.Sequences, n, perToken, done, count), [c.Sequences, count, perToken], device);
            var q = Part(c.Q, s.KeyHeads * s.KeyDim).Reshape(c.Sequences, count, s.KeyHeads, s.KeyDim);
            var k = Part(c.K, s.KeyHeads * s.KeyDim).Reshape(c.Sequences, count, s.KeyHeads, s.KeyDim);
            var v = Part(c.V, s.ValueHeads * s.ValueDim).Reshape(c.Sequences, count, s.ValueHeads, s.ValueDim);
            var gateTensor = c.Gate is null ? null
                : c.Shape.Gate == "per-key-channel" ? Part(c.Gate, heads * s.KeyDim).Reshape(c.Sequences, count, heads, s.KeyDim)
                : Part(c.Gate, heads).Reshape(c.Sequences, count, heads);
            Tensor[] inputs = c.Beta is null ? [] : [Part(c.Beta, heads).Reshape(c.Sequences, count, heads)];
            int[]? starts = c.Starts?.Select(st => Math.Clamp(st - done, 0, count)).ToArray();
            var output = Tensor.LinearAttention(q, k, v, gateTensor, inputs, state, s, starts, provided, c.Chunk).ToArray();
            Place(output, y, c.Sequences, n, heads * s.ValueDim, done, count);
            done += count;
        }

        return (y, state.ToArray());
    }

    // Tokens [from, from + count) of each sequence of [sequences, tokens, per] values.
    private static float[] Slice(float[] all, int sequences, int tokens, int per, int from, int count)
    {
        var part = new float[sequences * count * per];
        for (int s = 0; s < sequences; s++)
        {
            Array.Copy(all, (s * tokens + from) * per, part, s * count * per, count * per);
        }

        return part;
    }

    private static void Place(float[] part, float[] all, int sequences, int tokens, int per, int from, int count)
    {
        for (int s = 0; s < sequences; s++)
        {
            Array.Copy(part, s * count * per, all, (s * tokens + from) * per, count * per);
        }
    }

    internal static void LinearAttentionAgainstReference(Device device)
    {
        var random = new Random(20261225);
        int runs = 0;
        double worst = 0;
        string[] rules = ["additive", "delta"], gates = ["none", "per-head", "per-key-channel"];
        foreach (string rule in rules)
        {
            foreach (string gate in gates)
            {
                for (int trial = 0; trial < 12; trial++)
                {
                    var c = RandomLinearCase(random, rule, gate);
                    if (trial == 0)
                    {
                        c = c with { Chunk = 0 };                                   // the device's measured chunk length
                    }

                    var ruleForm = LinearAttentionRules.Of(rule);
                    var gateForm = LinearAttentionGates.Of(gate);
                    var (yRef, stateRef, bound) = LinearReference(c, ruleForm, gateForm, c.Chunk > 0 ? c.Chunk : 128);
                    // The fused kernel, then the composed path (the same forms under other names: no device kernel takes them).
                    object[] composed = [new RenamedRule(ruleForm), new RenamedGate(gateForm)];
                    foreach (var (way, provided, split, r, g) in new (string, object[]?, int, string?, string?)[]
                             {
                                 ("fused, the prompt at once", null, 0, null, null),
                                 ("fused, a prompt then token by token", null, Math.Max(1, c.Tokens / 2), null, null),
                                 ("composed, the prompt at once", composed, 0, "composed-" + rule, "composed-" + gate),
                                 ("composed, token by token", composed, 1, "composed-" + rule, "composed-" + gate),
                             })
                    {
                        var (y, state) = LinearOnDevice(c, device, split, provided, r, g);
                        for (int i = 0; i < y.Length; i++)
                        {
                            double error = Math.Abs(y[i] - yRef[i]);
                            if (bound[i] > 0)
                            {
                                worst = Math.Max(worst, error / bound[i]);          // a token before its start: exactly 0, no ratio
                            }
                            if (!(error <= bound[i]))
                            {
                                Check(false, $"{rule}/{gate}, {way}: {Describe(c)}: output {i} is {y[i]}, the reference {yRef[i]:R} (error {error:G3}, bound {bound[i]:G3})");
                            }
                        }

                        for (int i = 0; i < state.Length; i++)
                        {
                            double stateBound = BoundOf(c.Shape.KeyDim + c.Shape.ValueDim + (c.Chunk > 0 ? c.Chunk : 128) + c.Tokens, Math.Abs(stateRef[i]) + 4);
                            if (!(Math.Abs(state[i] - stateRef[i]) <= stateBound))
                            {
                                Check(false, $"{rule}/{gate}, {way}: {Describe(c)}: state {i} is {state[i]}, the reference {stateRef[i]:R} (bound {stateBound:G3})");
                            }
                        }

                        runs++;
                    }
                }
            }
        }

        Console.WriteLine($"    {runs} runs within their bounds (the largest error {worst:P1} of its bound)");
    }

    private static string Describe(LinearCase c) =>
        $"heads {c.Shape.Heads} (key {c.Shape.KeyHeads} {c.Shape.KeySharing}, value {c.Shape.ValueHeads}), dk {c.Shape.KeyDim}, dv {c.Shape.ValueDim}, {c.Sequences} sequences of {c.Tokens} tokens, chunk {c.Chunk}, "
        + $"{c.Shape.QueryKeyNorm} norm, scale {c.Shape.Scale}, beta {(c.Beta is null ? "none" : "given")}, starts {(c.Starts is null ? "none" : string.Join(",", c.Starts))}";

    // A built-in form under another name: what a plug-in's form is to the library (no device kernel knows it), so the
    // composed path runs it.
    private sealed class RenamedRule(ILinearAttentionRule rule) : ILinearAttentionRule
    {
        public string Name => "composed-" + rule.Name;

        public IReadOnlyList<LinearInput> Inputs(in LinearAttentionShape shape) => rule.Inputs(shape);

        public void Reference(Span<double> state, LinearDecay decay, ReadOnlySpan<double> q, ReadOnlySpan<double> k, ReadOnlySpan<double> v, ReadOnlySpan<double> inputs,
            Span<double> output) => rule.Reference(state, decay, q, k, v, inputs, output);

        public (Tensor Output, Tensor State) Composed(Tensor state, Func<Tensor, Tensor> decay, Tensor q, Tensor k, Tensor v, IReadOnlyList<Tensor> inputs) =>
            rule.Composed(state, decay, q, k, v, inputs);
    }

    private sealed class RenamedGate(ILinearAttentionGate gate) : ILinearAttentionGate
    {
        public string Name => "composed-" + gate.Name;

        public LinearInput? Input(in LinearAttentionShape shape) => gate.Input(shape);

        public bool RowScaling => gate.RowScaling;

        public void Reference(Span<double> state, int keyDim, int valueDim, ReadOnlySpan<double> values) => gate.Reference(state, keyDim, valueDim, values);

        public Tensor Composed(Tensor state, Tensor? values) => gate.Composed(state, values);
    }

    // ------------------------------------------------------------------ a plug-in's forms

    internal static void LinearAttentionPluginForms(Device device)
    {
        var random = new Random(7);
        var bonus = new BonusRule();
        var halving = new HalvingGate();
        object[] provided = [bonus, halving];
        int runs = 0;
        for (int trial = 0; trial < 6; trial++)
        {
            var c = RandomLinearCase(random, "additive", "none") with { Beta = null };
            var shape = c.Shape with { Rule = bonus.Name, Gate = halving.Name };
            var bonusValues = Enumerable.Range(0, shape.Heads * shape.KeyDim).Select(_ => random.NextSingle()).ToArray();
            var gateValues = Enumerable.Range(0, c.Sequences * c.Tokens * shape.Heads).Select(_ => random.NextSingle()).ToArray();
            var cased = c with { Shape = shape };

            // Reference: the plug-in's own Reference through the same driver (its per-layer input as the inputs' values).
            var reference = PluginReference(cased, bonus, halving, bonusValues, gateValues);
            using var scope = new TensorScope();
            using var state = Tensor.From(c.State, [c.Sequences, shape.Heads, shape.KeyDim, shape.ValueDim], device);
            var q = Tensor.From(c.Q, [c.Sequences, c.Tokens, shape.KeyHeads, shape.KeyDim], device);
            var k = Tensor.From(c.K, [c.Sequences, c.Tokens, shape.KeyHeads, shape.KeyDim], device);
            var v = Tensor.From(c.V, [c.Sequences, c.Tokens, shape.ValueHeads, shape.ValueDim], device);
            var g = Tensor.From(gateValues, [c.Sequences, c.Tokens, shape.Heads], device);
            var u = Tensor.From(bonusValues, [shape.Heads, shape.KeyDim], device);
            var y = Tensor.LinearAttention(q, k, v, g, [u], state, shape, c.Starts, provided).ToArray();
            for (int i = 0; i < y.Length; i++)
            {
                double b = BoundOf(shape.KeyDim + shape.ValueDim + c.Tokens, Math.Abs(reference.Y[i]) + 8);
                Check(Math.Abs(y[i] - reference.Y[i]) <= b, $"the plug-in's rule and gate: {Describe(cased)}: output {i} is {y[i]}, its reference {reference.Y[i]:R}");
            }

            runs++;
        }

        // A plug-in's fused kernel for its pair is asked first.
        var fused = new CountingKernel(device.Kind, bonus.Name, halving.Name);
        {
            var c = RandomLinearCase(new Random(3), "additive", "none") with { Beta = null };
            var shape = c.Shape with { Rule = bonus.Name, Gate = halving.Name };
            using var scope = new TensorScope();
            using var state = Tensor.From(c.State, [c.Sequences, shape.Heads, shape.KeyDim, shape.ValueDim], device);
            Tensor.LinearAttention(Tensor.From(c.Q, [c.Sequences, c.Tokens, shape.KeyHeads, shape.KeyDim], device), Tensor.From(c.K, [c.Sequences, c.Tokens, shape.KeyHeads, shape.KeyDim], device),
                Tensor.From(c.V, [c.Sequences, c.Tokens, shape.ValueHeads, shape.ValueDim], device), Tensor.Zeros([c.Sequences, c.Tokens, shape.Heads], device),
                [Tensor.Zeros([shape.Heads, shape.KeyDim], device)], state, shape, null, [bonus, halving, fused]);
            Check(fused.Calls == 1, "a plug-in's fused kernel for its pair and device is asked first");
        }

        try
        {
            LinearAttentionRules.Of("no-such-rule", provided);
            Check(false, "an unregistered rule is refused");
        }
        catch (NotSupportedException e)
        {
            Check(e.Message.Contains("additive", StringComparison.Ordinal) && e.Message.Contains("delta", StringComparison.Ordinal) && e.Message.Contains(bonus.Name, StringComparison.Ordinal),
                $"an unregistered rule's message names the registered ones: {e.Message}");
        }

        Console.WriteLine($"    {runs} runs of a plug-in's forms within their bounds");
    }

    private static (double[] Y, double[] State) PluginReference(LinearCase c, ILinearAttentionRule rule, ILinearAttentionGate gate, float[] bonus, float[] gateValues)
    {
        var s = c.Shape;
        int heads = s.Heads, dk = s.KeyDim, dv = s.ValueDim, tokens = c.Tokens;
        var y = new double[c.Sequences * tokens * heads * dv];
        var state = c.State.Select(x => (double)x).ToArray();
        for (int seq = 0; seq < c.Sequences; seq++)
        {
            int start = c.Starts?[seq] ?? 0;
            for (int h = 0; h < heads; h++)
            {
                int kh = s.KeyHeadOf(h), vh = s.ValueHeadOf(h);
                var head = state.AsSpan((seq * heads + h) * dk * dv, dk * dv);
                var u = bonus.AsSpan(h * dk, dk).ToArray().Select(x => (double)x).ToArray();
                for (int t = start; t < tokens; t++)
                {
                    var q = Row(c.Q, ((seq * tokens + t) * s.KeyHeads + kh) * dk, dk, s.QueryKeyNorm, s.NormEps, s.Scale);
                    var k = Row(c.K, ((seq * tokens + t) * s.KeyHeads + kh) * dk, dk, s.QueryKeyNorm, s.NormEps, 1f);
                    var v = c.V.AsSpan(((seq * tokens + t) * s.ValueHeads + vh) * dv, dv).ToArray().Select(x => (double)x).ToArray();
                    double[] g = [gateValues[(seq * tokens + t) * heads + h]];
                    var output = new double[dv];
                    rule.Reference(head, st => gate.Reference(st, dk, dv, g), q, k, v, u, output);
                    output.CopyTo(y.AsSpan(((seq * tokens + t) * heads + h) * dv, dv));
                }
            }
        }

        return (y, state);
    }

    // A plug-in's rule: reads before its write, with a bonus for the current token (output = Sᵀq + (q · (u ⊙ k)) v, then
    // S ← decay(S) + k ⊗ v), u a per-layer input [Heads, KeyDim].
    private sealed class BonusRule : ILinearAttentionRule
    {
        public string Name => "test-bonus";

        public IReadOnlyList<LinearInput> Inputs(in LinearAttentionShape shape) => [new("bonus", [shape.KeyDim], PerToken: false)];

        public void Reference(Span<double> state, LinearDecay decay, ReadOnlySpan<double> q, ReadOnlySpan<double> k, ReadOnlySpan<double> v, ReadOnlySpan<double> inputs,
            Span<double> output)
        {
            int dk = k.Length, dv = v.Length;
            double bonus = 0;
            for (int a = 0; a < dk; a++)
            {
                bonus += q[a] * inputs[a] * k[a];
            }

            for (int b = 0; b < dv; b++)
            {
                double sum = 0;
                for (int a = 0; a < dk; a++)
                {
                    sum += state[a * dv + b] * q[a];
                }

                output[b] = sum + bonus * v[b];
            }

            decay(state);
            for (int a = 0; a < dk; a++)
            {
                for (int b = 0; b < dv; b++)
                {
                    state[a * dv + b] += k[a] * v[b];
                }
            }
        }

        public (Tensor Output, Tensor State) Composed(Tensor state, Func<Tensor, Tensor> decay, Tensor q, Tensor k, Tensor v, IReadOnlyList<Tensor> inputs)
        {
            int rows = state.Shape[0], dk = state.Shape[1], dv = state.Shape[2];
            var read = q.Reshape(rows, 1, dk).MatMul(state).Reshape(rows, dv);
            var bonus = (q * inputs[0] * k).Sum(1, keepDim: true);
            var output = read + v * bonus.Expand(rows, dv);
            var written = decay(state) + k.Reshape(rows, dk, 1).MatMul(v.Reshape(rows, 1, dv));
            return (output, written);
        }
    }

    // A plug-in's gate: S ← S / (1 + x), x ≥ 0 a head and token.
    private sealed class HalvingGate : ILinearAttentionGate
    {
        public string Name => "test-halving";

        public LinearInput? Input(in LinearAttentionShape shape) => new("x", []);

        public bool RowScaling => true;

        public void Reference(Span<double> state, int keyDim, int valueDim, ReadOnlySpan<double> gate)
        {
            double f = 1 / (1 + gate[0]);
            for (int i = 0; i < keyDim * valueDim; i++)
            {
                state[i] *= f;
            }
        }

        public Tensor Composed(Tensor state, Tensor? gate)
        {
            int rows = state.Shape[0], dk = state.Shape[1], dv = state.Shape[2];
            return state * (gate! + 1f).Pow(-1f).Reshape(rows, 1, 1).Expand(rows, dk, dv);
        }
    }

    private sealed class CountingKernel(string device, string rule, string gate) : ILinearAttentionKernel
    {
        public int Calls { get; private set; }

        public string DeviceKind => device;

        public string Rule => rule;

        public string Gate => gate;

        public bool Run(LinearAttentionCall call)
        {
            Calls++;
            call.Output.FillInPlace(0f);
            return true;
        }
    }

    // ------------------------------------------------------------------ the causal convolution with its carry

    internal static void CausalConvAgainstReference(Device device)
    {
        var random = new Random(11);
        int runs = 0;
        foreach (var activation in Enum.GetValues<ConvActivation>())
        {
            for (int trial = 0; trial < 6; trial++)
            {
                int width = random.Next(1, 6), channels = random.Next(1, 23), sequences = random.Next(1, 4), tokens = random.Next(1, 30);
                float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
                var x = Values(sequences * tokens * channels);
                var w = Values(channels * width);
                var bias = random.Next(2) == 0 ? null : Values(channels);
                var carry = Values(sequences * Math.Max(1, width - 1) * channels);
                int[]? starts = random.Next(3) == 0 ? [.. Enumerable.Range(0, sequences).Select(_ => random.Next(0, tokens))] : null;
                var (yRef, carryRef) = ConvReference(x, w, bias, carry, sequences, tokens, channels, width, activation, starts);
                foreach (int split in new[] { 0, Math.Max(1, tokens / 3), 1 })
                {
                    using var scope = new TensorScope();
                    using var carryTensor = Tensor.From(carry, [sequences, Math.Max(1, width - 1), channels], device);
                    var y = new float[x.Length];
                    int done = 0;
                    using var weight = Tensor.From(w, [channels, width], device);
                    using var biasTensor = bias is null ? null : Tensor.From(bias, [channels], device);
                    while (done < tokens)
                    {
                        int count = split == 0 ? tokens : Math.Min(split, tokens - done);
                        var part = Tensor.From(Slice(x, sequences, tokens, channels, done, count), [sequences, count, channels], device);
                        int[]? partStarts = starts?.Select(s => Math.Clamp(s - done, 0, count)).ToArray();
                        Place(Tensor.CausalConv(part, weight, biasTensor, carryTensor, activation, partStarts).ToArray(), y, sequences, tokens, channels, done, count);
                        done += count;
                    }

                    var carried = carryTensor.ToArray();
                    for (int i = 0; i < y.Length; i++)
                    {
                        double b = BoundOf(width + 2, Math.Abs(yRef[i]) + width + 1);
                        Check(Math.Abs(y[i] - yRef[i]) <= b, $"causal conv ({activation}, width {width}, {channels} channels, {sequences}x{tokens}, pieces of {split}): output {i} is {y[i]}, the reference {yRef[i]:R}");
                    }

                    if (width > 1)
                    {
                        for (int i = 0; i < carried.Length; i++)
                        {
                            Check(carried[i] == (float)carryRef[i], $"causal conv (width {width}, pieces of {split}): carry {i} is {carried[i]}, the reference {carryRef[i]}");
                        }
                    }

                    runs++;
                }
            }
        }

        Console.WriteLine($"    {runs} runs within their bounds, the carries exact");
    }

    private static (double[] Y, double[] Carry) ConvReference(float[] x, float[] w, float[]? bias, float[] carry, int sequences, int tokens, int channels, int width,
        ConvActivation activation, int[]? starts)
    {
        int keep = width - 1;
        var y = new double[x.Length];
        var outCarry = carry.Select(v => (double)v).ToArray();
        for (int s = 0; s < sequences; s++)
        {
            int start = starts?[s] ?? 0;
            var window = new List<double[]>();
            for (int r = 0; r < keep; r++)
            {
                window.Add([.. Enumerable.Range(0, channels).Select(c => (double)carry[(s * keep + r) * channels + c])]);
            }

            for (int t = start; t < tokens; t++)
            {
                window.Add([.. Enumerable.Range(0, channels).Select(c => (double)x[(s * tokens + t) * channels + c])]);
                for (int c = 0; c < channels; c++)
                {
                    double sum = bias?[c] ?? 0;
                    for (int j = 0; j < width; j++)
                    {
                        sum += w[c * width + j] * window[window.Count - width + j][c];
                    }

                    y[(s * tokens + t) * channels + c] = activation switch
                    {
                        ConvActivation.Relu => Math.Max(sum, 0),
                        ConvActivation.Sigmoid => 1 / (1 + Math.Exp(-sum)),
                        ConvActivation.Tanh => Math.Tanh(sum),
                        ConvActivation.Gelu => 0.5 * sum * (1 + Math.Tanh(0.7978845608028654 * (sum + 0.044715 * sum * sum * sum))),
                        ConvActivation.Silu => sum / (1 + Math.Exp(-sum)),
                        _ => sum,
                    };
                }
            }

            for (int r = 0; r < keep; r++)
            {
                var row = window[window.Count - keep + r];
                for (int c = 0; c < channels; c++)
                {
                    outCarry[(s * keep + r) * channels + c] = row[c];
                }
            }
        }

        return (y, outCarry);
    }
}
