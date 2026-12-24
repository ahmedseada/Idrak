// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak;
using Idrak.Abstraction.Generation;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// A prompt's pass that reads its last position only (DecodingContext.LastPositionOnly) runs its last decoder block's work
// after attention on that position alone (Sequential.LastLayerLastRow; IDRAK_PROMPT_LAST_ROW): the decoders a family
// builds (plain, sandwich norms, parallel blocks, sliding windows, a mixture of experts), one row and a batch whose rows
// start apart. Against the same pass with every position run then narrowed (as before): the last logits within float
// rounding (and their bits where the device's products sum a row as they sum many), the keys and values written the same
// (the next steps' logits and a greedy text the same), and a pass that reads every position (a perplexity's, all
// positions' logits) the same bits either way.
internal abstract partial class Tests
{
    internal static void PromptLastRow(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        using var _ = tiny;
        var plain = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
            QkNorm = true, Rope = new RopeSettings(500f, null, false),
        };
        (DecoderSpec Spec, string Name)[] specs =
        [
            (plain, "a decoder"), (plain with { PostNorms = true }, "sandwich norms"), (plain with { ParallelBlocks = true }, "parallel blocks"),
            (plain with { SlidingWindow = 6, SlidingWindowLayers = [true, false] }, "a sliding window"), (plain with { Experts = 4, ExpertsPerToken = 2 }, "a mixture of experts"),
        ];
        string[] texts = ["the quick brown fox jumps over the lazy dog", "a short one", "pack my box with five dozen jugs"];
        bool saved = Sequential.LastLayerLastRow;
        int sameBits = 0, cases = 0;
        try
        {
            foreach (var (spec, name) in specs)
            {
                using var model = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 5 });
                var generator = new TextGenerator(model, tokenizer, 64) { KeepCache = false };
                foreach (int[] rows in generator.SupportsBatches ? new[] { new[] { 0 }, new[] { 0, 1, 2 } } : [[0]])
                {
                    var ids = rows.Select(r => tokenizer.Encode(texts[r]).ToArray()).ToArray();
                    int length = ids.Max(x => x.Length);
                    var starts = ids.Select(x => length - x.Length).ToArray();
                    var input = new float[ids.Length * length];
                    for (int r = 0; r < ids.Length; r++)
                    {
                        for (int i = 0; i < ids[r].Length; i++)
                        {
                            input[r * length + starts[r] + i] = ids[r][i];
                        }
                    }

                    // The prompt's pass (last position only, or every one), then two decoding steps over the cache it wrote.
                    (float[] Last, float[] Steps) Pass(bool lastRow, bool lastOnly)
                    {
                        Sequential.LastLayerLastRow = lastRow;
                        using var decoding = new DecodingContext(device, ids.Length, length + 4) { LastPositionOnly = lastOnly };
                        if (starts.Any(s => s > 0))
                        {
                            decoding.SetRowStarts(starts);
                        }

                        using var noGrad = Autograd.NoGrad();
                        using var scope = new TensorScope();
                        var logits = model.ForwardCached(Tensor.From(input, [ids.Length, length], device), decoding).ToArray();
                        var steps = new List<float>();
                        for (int s = 0; s < 2; s++)
                        {
                            var next = Enumerable.Range(0, ids.Length).Select(r => (float)(3 + s + r)).ToArray();
                            steps.AddRange(model.ForwardCached(Tensor.From(next, [ids.Length, 1], device), decoding).ToArray());
                        }

                        return (logits, [.. steps]);
                    }

                    string what = $"{name}, {rows.Length} row(s) on {device}";
                    var (whole, wholeSteps) = Pass(lastRow: false, lastOnly: true);
                    var (last, lastSteps) = Pass(lastRow: true, lastOnly: true);
                    float peak = whole.Max(MathF.Abs), worst = MaxDifference(whole, last);
                    Check(last.Length == whole.Length && worst <= 1e-4f * Math.Max(1f, peak),
                        $"{what}: the last logits {worst} from the pass over every position's (largest {peak}; {last.Length} values for {whole.Length})");
                    Check(MemoryMarshal.AsBytes(lastSteps.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(wholeSteps.AsSpan())),
                        $"{what}: the steps after the pass read other keys and values (their logits {MaxDifference(wholeSteps, lastSteps)} apart)");
                    sameBits += MemoryMarshal.AsBytes(last.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(whole.AsSpan())) ? 1 : 0;

                    // Every position read (a perplexity's pass): the setting changes nothing.
                    var (allOff, _) = Pass(lastRow: false, lastOnly: false);
                    var (allOn, _) = Pass(lastRow: true, lastOnly: false);
                    Check(allOn.Length == ids.Length * length * spec.Vocabulary && MemoryMarshal.AsBytes(allOn.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(allOff.AsSpan())),
                        $"{what}: a pass over every position gave {allOn.Length} logits, or other bits, with the last row's setting on");
                    cases++;
                }

                // A greedy text the same.
                var greedy = new GenerationOptions { Seed = 0, NumPredict = 10, Temperature = 1f, TopK = 1, RepeatPenalty = 1f, NumCtx = 64 };
                Sequential.LastLayerLastRow = false;
                string expected = generator.Generate(texts[0], greedy).Text;
                Sequential.LastLayerLastRow = true;
                string actual = generator.Generate(texts[0], greedy).Text;
                Check(actual == expected, $"{name} on {device}: '{actual}' with the last row alone, '{expected}' over every position");
            }
        }
        finally
        {
            Sequential.LastLayerLastRow = saved;
        }

        Console.WriteLine($"    {device}: {cases} passes, {sameBits} of them the same bits as over every position");
    }
}
