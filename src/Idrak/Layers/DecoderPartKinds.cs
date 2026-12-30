// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;

namespace Idrak.Layers;

// The library's kinds of decoder parts (SequenceMixers, ResidualConnections, TokenMemories, KeySelectors): what each reads
// from its settings and the layer it builds. Registered by LibraryRegistrations.
internal static class DecoderPartKinds
{
    public static void RegisterMixers() => SequenceMixers.Register(new GatedDelta());

    public static void RegisterConnections()
    {
        ResidualConnections.Register(new Added());
        ResidualConnections.Register(new Hyper());
    }

    public static void RegisterMemories() => TokenMemories.Register(new Ngrams());

    public static void RegisterSelectors() => KeySelectors.Register(new CompressedTopK());

    // The gain a new model's RMS normalization starts with: one, the offset it is added to counted.
    private static Tensor Gain(IDecoderPartBuilder build, string name, int size) =>
        build.Parameter(name, [size], () => Enumerable.Repeat(1f - build.Spec.NormOffset, size).ToArray());

    private static float[] Filled(int count, float value)
    {
        var values = new float[count];
        values.AsSpan().Fill(value);
        return values;
    }

    // "gated-delta": heads, keyHeads, keyDim, valueDim, keyRun (heads / keyHeads), kernel (4), gate ("silu" or "sigmoid").
    private sealed class GatedDelta : ISequenceMixerKind
    {
        public string Name => "gated-delta";

        public string Summary => "gated linear attention: each head keeps a memory of fixed size that forgets and corrects itself, after a short causal convolution "
            + "(heads, keyHeads, keyDim, valueDim, keyRun: heads one after another that share a key head, kernel 4, gate silu or sigmoid)";

        private static GatedDeltaShape Shape(DecoderPart part)
        {
            var shape = new GatedDeltaShape(part.Int("keyHeads"), part.Int("keyDim"), part.Int("heads"), part.Int("valueDim"));
            return shape with { KeyRun = part.Int("keyRun", shape.KeyRun) };
        }

        private static int Kernel(DecoderPart part) => part.Int("kernel", 4);

        public long ParameterCount(DecoderSpec spec, DecoderPart part)
        {
            var shape = Shape(part);
            long values = (long)shape.Heads * shape.ValueDim;
            return spec.Dim * (shape.Channels + 2 * values + 2L * shape.Heads) + (long)Kernel(part) * shape.Channels + 2L * shape.Heads + shape.ValueDim;
        }

        public long StateValues(DecoderSpec spec, DecoderPart part)
        {
            var shape = Shape(part);
            return (long)shape.Heads * shape.KeyDim * shape.ValueDim + (Kernel(part) - 1L) * shape.Channels;
        }

        public SequenceMixer Build(IDecoderPartBuilder build)
        {
            var (part, dim) = (build.Part, build.Spec.Dim);
            var shape = Shape(part);
            int values = shape.Heads * shape.ValueDim, kernel = Kernel(part);
            string gate = part.Text("gate", "silu");
            if (gate is not ("silu" or "sigmoid"))
            {
                throw new InvalidDataException($"The decoder part '{part.Type}' gives 'gate' as '{gate}'; it is silu or sigmoid.");
            }

            return new GatedDeltaMixer(build.Projection("qkv", dim, shape.Channels), build.Projection("z", dim, values),
                build.Projection("b", dim, shape.Heads, exact: true), build.Projection("a", dim, shape.Heads, exact: true), build.Projection("o", values, dim),
                build.Parameter("taps", [kernel, shape.Channels], () => build.Uniform(kernel * shape.Channels, 1f / MathF.Sqrt(kernel))),
                // Rates of forgetting drawn between 0.01 and 16, as logarithms.
                build.Parameter("a_log", [shape.Heads], () => [.. build.Uniform(shape.Heads, 7.995f).Select(u => MathF.Log(u + 8.005f))]),
                build.Parameter("dt", [shape.Heads], () => Filled(shape.Heads, 1f)),
                build.Parameter("norm", [shape.ValueDim], () => Filled(shape.ValueDim, 1f)), shape, siluGate: gate == "silu", build.Spec.NormEpsilon);
        }
    }

    // "add": the plain connection. Its norms are the block's own (attn_norm, mlp_norm), the last one the model's (norm).
    private sealed class Added : IResidualConnectionKind
    {
        public string Name => ResidualConnections.Plain;

        public string Summary => "one stream: each branch reads its normalization and is added to it";

        public int Width(DecoderSpec spec, DecoderPart part) => spec.Dim;

        public long ParameterCount(DecoderSpec spec, DecoderPart part) => (2L * spec.Layers + 1) * spec.Dim;

        public Module? Enter(IDecoderPartBuilder build) => null;

        public ResidualConnection Connect(IDecoderPartBuilder build) => new AddedConnection(build.Normalization("", build.Spec.Dim));

        public Module Leave(IDecoderPartBuilder build) => build.Normalization("", build.Spec.Dim);
    }

    // "hyper": streams, rank.
    private sealed class Hyper : IResidualConnectionKind
    {
        public string Name => "hyper";

        public string Summary => "several streams: each branch reads a gated mix of them and is added to each by a learned share (streams, rank)";

        private static int StreamCount(DecoderPart part) => part.Int("streams");

        public int Width(DecoderSpec spec, DecoderPart part) => checked(StreamCount(part) * spec.Dim);

        public long ParameterCount(DecoderSpec spec, DecoderPart part)
        {
            long width = Width(spec, part), mix = width + 2 * width * part.Int("rank");
            return (2L * spec.Layers + 1) * mix + 2L * spec.Layers * width * StreamCount(part);
        }

        public Module? Enter(IDecoderPartBuilder build) => new RepeatedStreams(StreamCount(build.Part));

        public ResidualConnection Connect(IDecoderPartBuilder build) => Make(build, branch: true);

        public Module Leave(IDecoderPartBuilder build) => Make(build, branch: false);

        private static HyperConnection Make(IDecoderPartBuilder build, bool branch)
        {
            int streams = StreamCount(build.Part), width = checked(streams * build.Spec.Dim), rank = build.Part.Int("rank");
            return new HyperConnection(Gain(build, "norm", width), build.Projection("down", width, rank), build.Projection("up", rank, width),
                branch ? build.Projection("inject", width, streams, exact: true) : null, streams, build.Spec.NormEpsilon, build.Spec.NormOffset);
        }
    }

    // "hashed-ngrams": longest (3), headsPerRun, width, rows, multiple (1), parts (1), seed (0), end, kernel (4); or, for a table
    // whose hashes are stored with it, multipliers, sizes and offsets instead of multiple and seed, rows then the table's.
    private sealed class Ngrams : ITokenMemoryKind
    {
        public string Name => "hashed-ngrams";

        public string Summary => "each run of the last tokens names rows of a large table by its hashes, read a few rows a token "
            + "(longest 3, headsPerRun, width, rows, multiple, parts, seed, end, kernel 4; or the hashes themselves: multipliers, sizes, offsets)";

        private static int Longest(DecoderPart part) => part.Int("longest", 3);

        private static int Heads(DecoderPart part) => (Longest(part) - 1) * part.Int("headsPerRun");

        private static int RowWidth(DecoderPart part) => part.Int("width") is var width && width % Heads(part) == 0 ? width / Heads(part)
            : throw new InvalidDataException($"The decoder part '{part.Type}' gives a width of {width} for {Heads(part)} heads.");

        private static int FlowWidth(DecoderSpec spec) => spec.Residual is { } residual ? ResidualConnections.Get(residual.Type).Width(spec, residual) : spec.Dim;

        private static HashedNgrams Hashes(DecoderSpec spec, DecoderPart part, int layer)
        {
            if (part.Longs("multipliers") is not { } multipliers)
            {
                return new(spec.Vocabulary, Longest(part), part.Int("headsPerRun"), part.Int("rows"), part.Int("multiple", 1), part.Int("seed", 0),
                    Enumerable.Range(0, layer).Count(spec.HasTokenMemory), part.Int("end"));
            }

            if (multipliers.Length != Longest(part))
            {
                throw new InvalidDataException($"The decoder part '{part.Type}' gives {multipliers.Length} multipliers for runs of up to {Longest(part)} tokens.");
            }

            return new(part.Int("headsPerRun"), part.Int("end"), multipliers, part.Longs("sizes"), part.Longs("offsets"), part.Int("rows"));
        }

        public long ParameterCount(DecoderSpec spec, DecoderPart part, int layer)
        {
            long flow = FlowWidth(spec), width = part.Int("width");
            return width * (flow + spec.Dim) + flow * (3 + part.Int("kernel", 4));
        }

        public long TableValues(DecoderSpec spec, DecoderPart part, int layer) => Hashes(spec, part, layer).Rows * RowWidth(part);

        public TokenMemory Build(IDecoderPartBuilder build)
        {
            var (spec, part) = (build.Spec, build.Part);
            int flow = FlowWidth(spec), width = part.Int("width"), kernel = part.Int("kernel", 4), parts = part.Int("parts", 1);
            var ngrams = Hashes(spec, part, build.Layer);
            if (parts < 1 || ngrams.Rows % parts != 0 || ngrams.Rows / parts > int.MaxValue)
            {
                throw new InvalidDataException($"The decoder part '{part.Type}' stores {ngrams.Rows} rows in {parts} parts, which are not equal ones.");
            }

            int[] stored = [.. Enumerable.Repeat((int)(ngrams.Rows / parts), parts)];
            var table = build.Table("table", stored, RowWidth(part));
            return new HashedNgramMemory(ngrams, table, build.Projection("key", width, flow), build.Projection("value", width, spec.Dim),
                Gain(build, "key_norm", flow), Gain(build, "flow_norm", flow), Gain(build, "taps_norm", flow),
                build.Parameter("taps", [kernel, flow], () => new float[kernel * flow]), flow / spec.Dim, spec.NormEpsilon, spec.NormOffset) { TableParts = stored };
        }
    }

    // "compressed-top-k": heads, dim, budget, ratio.
    private sealed class CompressedTopK : IKeySelectorKind
    {
        public string Name => "compressed-top-k";

        public string Summary => "runs of consecutive positions scored by their mean key, the best ones read within a budget of positions (heads, dim, budget, ratio)";

        public long ParameterCount(DecoderSpec spec, DecoderPart part) => (long)spec.Dim * (part.Int("heads") + 1) * part.Int("dim") + 2L * part.Int("dim");

        public KeySelector Build(IDecoderPartBuilder build)
        {
            var (spec, part) = (build.Spec, build.Part);
            int heads = part.Int("heads"), size = part.Int("dim");
            return new CompressedKeySelector(build.Projection("qk", spec.Dim, (heads + 1) * size), build.Normalization("q_norm", size), build.Normalization("k_norm", size),
                heads, size, part.Int("budget"), part.Int("ratio"), spec.Rope, spec.HeadDim, build.MaxPositions, build.Device);
        }
    }
}
