// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Datasets.Abstractions;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models.Abstractions;
using Idrak.Text.Generation;

internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] Generation =
    [
        ("generation: a prompt's pass that reads its last position only runs its last decoder block's work after attention on that position alone (Sequential.LastLayerLastRow, IDRAK_PROMPT_LAST_ROW): plain, sandwich-norm, parallel, sliding-window and mixture-of-experts decoders, one row and rows that start apart: the last logits within float rounding of the pass over every position, the keys and values the same (the next steps' logits bit for bit), a greedy text the same, a pass over every position the same bits either way", PromptLastRow),
        ("generation: parser splits thinking, content and tool calls from any chunking", ParserSplitsOutput),
        ("generation: word tokenizer splits, maps unknown words and decodes piecewise", WordTokenizerBehaviour),
        ("generation: ChatML template renders system, tools, turns and think modes", TemplateRendering),
        ("generation: keep-alive durations and model host expiry", KeepAliveAndHost),
        ("generation: a model host's failed first load (and one the host's disposal ended) leaves no task nobody observed, with nobody else waiting", FailedLoadObserved),
        ("generation: num_predict, stop sequences, cache/graph/recompute agree; without a slide a reply ends where the window does", GeneratorBehaviour),
        ("generation: a measured prompt piece is never fewer than PrefillMinChunk positions (256 by default) however little memory is free, never more than the prompt, and as many as the room holds between", PrefillPieceFloor),
        ("generation: chat end to end yields a final message and stats, each piece counting the tokens sampled so far", ChatEndToEnd),
        ("generation: a kept KV cache reuses shared prompt prefixes without changing the output", PromptCacheReuse),
        ("generation: a windowed decoder generating far past its window with sliding windows' caches gives the texts of caches holding the whole reply (one row through recorded steps, a batch of two)", SlidingWindowGeneration),
        ("generation: ReuseDecoding keeps the decoding context, sampler and recorded step between generations (the same objects while the size and sampling match, new ones otherwise, no sampler without a seed) and every text is a fresh generator's; ReleaseCache frees them", DecodingReuse),
        ("generation: the prompt's pass (its rows, pieces and piece size) and each decoding chunk reach telemetry's Stages level from one prompt and from a batch (GenerateBatch), nothing waited for", GenerationStagesReported),
        ("generation: a prompt's pass that meets a shortage of the device's memory makes room and runs again: smaller pieces down to the least first, then layers that follow the memory go back to the host (each give-back said to the telemetry), layers that stay take smaller pieces only, and a pass nothing saves fails saying what was tried; a placement counts a pass at the least piece", PromptPassShortage),
        ("generation: a whole pass (a scored window) that meets a shortage of the device's memory makes room in a prompt's pass's order and runs again (fewer rows scored at a time down to the least, then layers that follow the memory back to the host, 1 then 2, each said to the telemetry as the pass's source), its result returned; bounded, the failure saying what was tried; with no room to make, the pass's own failure", WholePassShortage),
        ("generation: a long prompt's pass in pieces (PrefillChunk) gives one pass's last logits within float rounding, its cache length and its greedy tokens: one row, after a kept cache's prefix, with sliding windows' caches, and rows of different lengths padded on the left (row starts)", PrefillInPieces),
        ("generation: the sampler is as wide as the model's logits: a tokenizer with ids added past the model's vocabulary generates the model's own tokens (one prompt, a batch, a reused decoding), never an added id; a tokenizer with fewer ids than the model's logits is refused naming both sizes", SamplerWidthIsTheModels),
    ];

    // A prompt's pass that meets a shortage of the device's memory (its limit set just above what the model holds, so the
    // pass's cache and activations do not fit): pieces halve down to the least first; then, with layers that follow the
    // memory, layers go back to the host (1, 2, 4, ... each said to the telemetry) until the pass fits, and the generation
    // ends as it does with no limit; with layers
    // that stay, pieces half the size, down to the least; and where nothing makes room, the failure says what was tried.
    // A placement counts a prompt's pass at the least piece beside the weights.
    internal static void PromptPassShortage(Device device)
    {
        var letters = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,");
        var spec = new DecoderSpec
        {
            Vocabulary = letters.VocabularySize, Dim = 128, Layers = 6, Heads = 4, KvHeads = 2, HeadDim = 32, FfDim = 512, MaxPositions = 1024,
            Rope = new RopeSettings(10000f),
        };
        var request = Idrak.Models.AutoWeights.PlacementRequest(spec, 1024, device, null, null);
        Check(request.WorkingBytes >= Idrak.Models.AutoWeights.PassBytes(spec, TextGenerator.LeastPiece(null)) && Idrak.Models.AutoWeights.PassBytes(spec, 256)
              == 256L * (4 * 32 + 2 * 2 * 32 + 2 * 512 + 4 * 128) * sizeof(float),
            $"a placement's working memory ({request.WorkingBytes:N0} bytes) holds a prompt's pass at the least piece ({Idrak.Models.AutoWeights.PassBytes(spec, 256):N0} bytes for 256 positions)");
        if (device.Type == DeviceType.Cpu)
        {
            Skip("the layers give back to the host from a device with memory of its own (CUDA, Vulkan, HIP); the placement's count was checked");
            return;
        }

        string prompt = string.Concat(Enumerable.Repeat("the quick brown fox jumps over the lazy dog. ", 14));
        var greedy = new GenerationOptions { Seed = 0, NumPredict = 8, Temperature = 1f, TopK = 1, RepeatPenalty = 1f, NumCtx = 1024 };
        string expected;
        int expectedTokens;
        using (var plain = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 5 }))
        {
            var unlimited = new TextGenerator(plain, letters, 1024) { KeepCache = false }.Generate(prompt, greedy);
            (expected, expectedTokens) = (unlimited.Text, unlimited.Stats.GeneratedTokens);
        }

        long? limit = ComputeResources.GpuMemoryLimit;
        var seen = new Recoveries();
        try
        {
            using var subscription = Idrak.Abstraction.Diagnostics.Telemetry.Subscribe(seen);
            using var following = spec.Build(null, new DecoderBuildOptions
            {
                Device = device, Seed = 5, HostDevice = Device.Cpu, FollowMemory = (new WeightPlacements.AutoPlacement(), request with { AvailableBytes = null }),
            });
            var layers = following.Descendants().OfType<DecoderBlock>().First().Layers ?? throw new InvalidOperationException("layers that follow the memory have their placement");
            device.Backend.ReleaseCachedMemory();
            ComputeResources.GpuMemoryLimit = device.Backend.GetMemoryUsage().InUse + (256L << 10);    // a quarter MiB beside the model
            var reply = new TextGenerator(following, letters, 1024) { KeepCache = false }.Generate(prompt, greedy);
            var given = seen.Seen.Where(e => e.Where == nameof(TextGenerator) && e.Policy == "give back layers").ToList();
            Check(given.Count > 0 && layers.DeviceLayers < spec.Layers && given.All(e => e.Action.Contains("given back to the host", StringComparison.Ordinal)),
                $"the pass met the limit and layers went back to the host until it fit ({string.Join(" | ", given.Select(e => e.Action))}); {layers.DeviceLayers} of {spec.Layers} left on {device}");
            Check(given.Select(e => e.Attempt).SequenceEqual(Enumerable.Range(1, given.Count)), $"each give-back a further attempt: {string.Join(", ", given.Select(e => e.Attempt))}");
            Check(reply.Stats.GeneratedTokens == expectedTokens,
                $"the generation ends as without a limit ({reply.Stats.GeneratedTokens} tokens: '{reply.Text}', with no limit '{expected}')");

            // Bounded: layers that follow the memory give back 1, 2, 4, ... until the device holds none, then (the piece at its
            // least) nothing is left to make room with, and the failure says what was tried.
            ComputeResources.GpuMemoryLimit = limit;
            using var starved = spec.Build(null, new DecoderBuildOptions
            {
                Device = device, Seed = 5, HostDevice = Device.Cpu, FollowMemory = (new WeightPlacements.AutoPlacement(), request with { AvailableBytes = null }),
            });
            var starvedLayers = starved.Descendants().OfType<DecoderBlock>().First().Layers!;
            var starving = new TextGenerator(starved, letters, 1024) { KeepCache = false };
            using var starvedContext = new DecodingContext(device, 1, 700);
            var fake = new ResourceLimitExceededException("Allocating 1,000 bytes on the device would exceed its memory limit of 10 bytes (0 in use). Raise the limit.");
            var steps = new List<string>();
            var left = new List<int>();
            for (int attempt = 1; attempt <= spec.Layers + 1 && starving.MakeRoom(fake, starvedContext, 630, attempt, 256, true, greedy, steps) is not null; attempt++)
            {
                left.Add(starvedLayers.DeviceLayers);
            }

            string exhausted = starving.Exhausted(fake, 630, steps).Message;
            Check(left.SequenceEqual([5, 3, 0]) && steps.Count == 3 && exhausted.Contains("still did not fit after", StringComparison.Ordinal)
                  && exhausted.Contains(steps[^1], StringComparison.Ordinal) && exhausted.StartsWith(fake.Message, StringComparison.Ordinal),
                $"bounded: the device's layers {string.Join(" -> ", left)} after each give-back, then nothing left to make room with; the failure: {exhausted}");

            // Layers that stay on the device: pieces half the size, down to the least, then none.
            using var staying = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 5 });
            var generator = new TextGenerator(staying, letters, 1024) { KeepCache = false };
            using var decoding = new DecodingContext(device, 1, 700);
            var shortage = new ResourceLimitExceededException("Allocating 1,000 bytes on the device would exceed its memory limit of 10 bytes (0 in use). Raise the limit.");
            var tried = new List<string>();
            var halving = new List<int?>();
            int piece = 630;
            for (int attempt = 1; attempt <= 4; attempt++)
            {
                int? next = generator.MakeRoom(shortage, decoding, 630, attempt, piece, true, greedy with { PrefillMinChunk = 128 }, tried);
                halving.Add(next);
                piece = next ?? piece;
            }

            Check(halving.SequenceEqual([315, 158, 128, null]) && tried.All(t => t.Contains("in pieces of", StringComparison.Ordinal)) && tried.Count == 3
                  && generator.MakeRoom(shortage, decoding, 630, 1, 630, false, greedy, []) is null,
                $"layers that stay: pieces half the size down to the least, then none ({string.Join(", ", halving.Select(h => h?.ToString() ?? "none"))}); a set piece is kept");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
        }
    }

    // A tokenizer with `extra` ids past `inner`'s (tokens added past the model's vocabulary, as Gemma 3's tokenizer has one
    // more than its model's 262,144 logits): encodes as `inner`, decodes an added id as "<added>".
    private sealed class AddedTokens(ITokenizer inner, int extra) : ITokenizer
    {
        public int VocabularySize => inner.VocabularySize + extra;

        public IReadOnlyList<int> Encode(string text) => inner.Encode(text);

        public string Decode(IEnumerable<int> ids) => string.Concat(ids.Select(id => id < inner.VocabularySize ? inner.Decode([id]) : "<added>"));
    }

    internal static void WholePassShortage(Device device)
    {
        var letters = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,");
        var spec = new DecoderSpec
        {
            Vocabulary = letters.VocabularySize, Dim = 64, Layers = 6, Heads = 4, KvHeads = 2, HeadDim = 16, FfDim = 128, MaxPositions = 256,
            Rope = new RopeSettings(10000f),
        };
        var fake = new ResourceLimitExceededException("Allocating 1,000 bytes on the device would exceed its memory limit of 10 bytes (0 in use). Raise the limit.");
        using (var plain = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 5 }))
        {
            int tries = 0;
            ResourceLimitExceededException? seenError = null;
            try
            {
                _ = TextGenerator.WithRoom<int>(plain, device, 8, "a test's pass", _ => { tries++; throw fake; });
            }
            catch (ResourceLimitExceededException e)
            {
                seenError = e;
            }

            Check(ReferenceEquals(seenError, fake) && tries == 1, $"no layers follow the memory: the pass's own failure, tried once ({tries}; {seenError?.Message})");

            // Fewer rows scored at a time before any layer: a pass short while its rows are above 256 runs at 1024, 512, 256.
            var asked = new List<int>();
            int scoredAt = TextGenerator.WithRoom(plain, device, 1024, "a test's pass", rows => { asked.Add(rows); return rows > 256 ? throw fake : rows; }, 1024, 256);
            Check(scoredAt == 256 && asked.SequenceEqual([1024, 512, 256]), $"the rows halved to the least: {string.Join(", ", asked)}");
        }

        if (device.Type == DeviceType.Cpu)
        {
            Skip("the layers give back to the host from a device with memory of its own (CUDA, Vulkan, HIP); the failure with no room to make was checked");
            return;
        }

        var request = Idrak.Models.AutoWeights.PlacementRequest(spec, 256, device, null, null);
        DecoderLayers Following(out Module model)
        {
            model = spec.Build(null, new DecoderBuildOptions
            {
                Device = device, Seed = 5, HostDevice = Device.Cpu, FollowMemory = (new WeightPlacements.AutoPlacement(), request with { AvailableBytes = null }),
            });
            return model.Descendants().OfType<DecoderBlock>().First().Layers ?? throw new InvalidOperationException("layers that follow the memory have their placement");
        }

        var seen = new Recoveries();
        using var subscription = Idrak.Abstraction.Diagnostics.Telemetry.Subscribe(seen);
        var layers = Following(out var following);
        using (following)
        {
            int calls = 0;
            int result = TextGenerator.WithRoom(following, device, 64, "a test's pass", _ => ++calls < 3 ? throw fake : calls);
            var given = seen.Seen.Where(e => e.Where == "a test's pass" && e.Policy == "give back layers").ToList();
            Check(result == 3 && layers.DeviceLayers == spec.Layers - 3 && given.Count == 2 && given.All(e => e.Action.Contains("a pass of 64 positions needed more than", StringComparison.Ordinal)),
                $"two shortages: 1 then 2 layers back to the host, the third try's result ({result}; {layers.DeviceLayers} of {spec.Layers} left; {string.Join(" | ", given.Select(e => e.Action))})");
        }

        var starvedLayers = Following(out var starved);
        using (starved)
        {
            string? failure = null;
            try
            {
                _ = TextGenerator.WithRoom<int>(starved, device, 64, "a test's pass", _ => throw fake);
            }
            catch (ResourceLimitExceededException e)
            {
                failure = e.Message;
            }

            Check(failure is not null && failure.Contains("still did not fit after", StringComparison.Ordinal) && starvedLayers.DeviceLayers == 0,
                $"bounded: every layer given back, then the failure with what was tried ({starvedLayers.DeviceLayers} left): {failure}");
        }
    }

    // The sampler's width is the model's logit width (TextGenerator.Vocabulary), not the tokenizer's size.
    internal static void SamplerWidthIsTheModels(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        tiny.Dispose();
        var spec = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
            Rope = new RopeSettings(500f, null, false),
        };
        using var decoder = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 7 });
        var options = new GenerationOptions { Seed = 1, NumPredict = 12, Temperature = 0.8f, TopK = 0, RepeatPenalty = 1.1f, RepeatStop = 0, NumCtx = 64, ReturnTokens = true };
        var own = new TextGenerator(decoder, tokenizer, 64) { KeepCache = false };
        var wider = new TextGenerator(decoder, new AddedTokens(tokenizer, 3), 64) { KeepCache = false };
        Check(own.Vocabulary == tokenizer.VocabularySize && wider.Vocabulary == tokenizer.VocabularySize,
            $"the logit width is the head's {tokenizer.VocabularySize}: {own.Vocabulary}, {wider.Vocabulary} with {wider.Tokenizer.VocabularySize} tokenizer ids");
        string expected = own.Generate("the fox", options).Text;
        var (text, _, _) = wider.Generate("the fox", options);
        Check(text == expected && !text.Contains("<added>", StringComparison.Ordinal), $"one prompt: '{text}' vs the model's own tokenizer's '{expected}'");

        string[] prompts = ["the quick fox", "a dog"];
        var ownBatch = own.GenerateBatch(prompts, options);
        var widerBatch = wider.GenerateBatch(prompts, options);
        for (int i = 0; i < prompts.Length; i++)
        {
            Check(widerBatch[i].Text == ownBatch[i].Text, $"batch row {i}: '{widerBatch[i].Text}' vs '{ownBatch[i].Text}'");
        }

        var reusing = new TextGenerator(decoder, new AddedTokens(tokenizer, 1), 64) { KeepCache = false, ReuseDecoding = true };
        for (int round = 0; round < 2; round++)
        {
            Check(reusing.Generate("the fox", options).Text == expected, $"reused decoding, round {round}");
        }

        reusing.ReleaseCache();                                          // its recorded step freed: a live graph keeps the device's storages from moving

        int width = tokenizer.VocabularySize + 5;
        using var wide = (spec with { Vocabulary = width }).Build(null, new DecoderBuildOptions { Device = device, Seed = 7 });
        var narrow = new TextGenerator(wide, tokenizer, 64) { KeepCache = false };
        ThrowsNaming<InvalidOperationException>(() => narrow.Generate("the fox", options), "a tokenizer narrower than the logits",
            $"{width} logits", $"{tokenizer.VocabularySize} ids");
        ThrowsNaming<InvalidOperationException>(() => narrow.GenerateBatch(prompts, options), "a batch with a tokenizer narrower than the logits",
            $"{width} logits", $"{tokenizer.VocabularySize} ids");
    }

    // The stages a generation reports (InferenceStage at TelemetryLevel.Stages): the prompt's pass with its rows and the
    // pieces it went through (PrefillChunk), then the decoding chunks, every row's tokens counted; one prompt and a batch.
    internal static void GenerationStagesReported(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        tiny.Dispose();
        var spec = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
            Rope = new RopeSettings(500f, null, false),
        };
        using var decoder = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 3 });
        var generator = new TextGenerator(decoder, tokenizer, 64) { KeepCache = false };
        var options = new GenerationOptions { Seed = 0, NumPredict = 10, Temperature = 1f, TopK = 1, RepeatPenalty = 1f, RepeatStop = 0, ChunkSize = 4, NumCtx = 64, PrefillChunk = 3 };
        string[] prompts = generator.SupportsBatches ? ["the quick brown fox", "a short one"] : ["one two three", "four five six"];
        var hook = new StageList();
        using (Telemetry.Subscribe(hook))
        {
            generator.Generate(prompts[0], options);
            var single = hook.Take();
            int length = tokenizer.Encode(prompts[0]).Count;
            Check(single.Count(e => e.Stage == InferenceStageKind.Prefill) == 1
                  && single.Single(e => e.Stage == InferenceStageKind.Prefill) is { Rows: 1, Count: var fed, Pieces: var pieces, PieceSize: > 0 and <= 3 } && pieces == (length + 2) / 3 && fed == length,
                $"one prompt of {length} tokens in pieces of 3: {string.Join("; ", single)}");
            Check(single.Where(e => e.Stage == InferenceStageKind.DecodeChunk).Sum(e => e.Count) is > 0 and <= 10, $"one prompt's decoding chunks: {string.Join("; ", single)}");

            generator.GenerateBatch(prompts, options);
            var batch = hook.Take();
            int longest = prompts.Max(p => tokenizer.Encode(p).Count);
            var prefill = batch.Where(e => e.Stage == InferenceStageKind.Prefill).ToList();
            var chunks = batch.Where(e => e.Stage == InferenceStageKind.DecodeChunk).ToList();
            Check(prefill is [{ Rows: 2, PieceSize: > 0 and <= 3 } p] && p.Count == 2L * longest && p.Pieces == (longest + 2) / 3 && p.Duration > TimeSpan.Zero,
                $"the batch's prompt pass, 2 rows of {longest} positions in pieces of 3: {string.Join("; ", prefill)}");
            Check(chunks.Count >= 2 && chunks.All(c => c.Rows == 2 && c.Count > 0 && c.Count % 2 == 0) && chunks.Sum(c => c.Count) == 2L * (options.NumPredict - 1),
                $"the batch's decoding chunks, every row's tokens: {string.Join("; ", chunks)}");
        }

        generator.GenerateBatch(prompts, options);
        Check(hook.Take().Count == 0, "nothing reported once nobody listens");
    }

    // The stage events seen, taken in order.
    internal sealed class StageList : ITelemetryHook
    {
        private readonly List<InferenceStage> _seen = [];

        public TelemetryLevel Levels => TelemetryLevel.Stages;

        public void OnInferenceStage(in InferenceStage e)
        {
            lock (_seen)
            {
                _seen.Add(e);
            }
        }

        public List<InferenceStage> Take()
        {
            lock (_seen)
            {
                var taken = _seen.ToList();
                _seen.Clear();
                return taken;
            }
        }
    }

    // A long prompt's pass in pieces (PrefillChunk, ForwardPieces): each piece cached before the next attends to it, so
    // the last position's logits are one pass's within float rounding, the cache as long, and greedy generation gives the
    // same tokens, one row (fresh, after a kept cache's shared prefix, with sliding windows' caches) and a batch (rows of
    // different lengths padded on the left where the model attends from row starts, rows of one length elsewhere).
    internal static void PrefillInPieces(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        using var _ = tiny;
        var plainSpec = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
            QkNorm = true, Rope = new RopeSettings(500f, null, false),
        };
        using var decoder = plainSpec.Build(null, new DecoderBuildOptions { Device = device, Seed = 3 });
        using var windowed = (plainSpec with { SlidingWindow = 6, SlidingWindowLayers = [true, false] }).Build(null, new DecoderBuildOptions { Device = device, Seed = 8 });
        string[] texts = ["the quick brown fox jumps over the lazy dog", "a short one", "pack my box with five dozen jugs"];
        var greedy = new GenerationOptions { Seed = 0, NumPredict = 12, Temperature = 1f, TopK = 1, RepeatPenalty = 1f, ChunkSize = 4, NumCtx = 64 };
        int least = TextGenerator.MinSlidingSteps;
        try
        {
            TextGenerator.MinSlidingSteps = 4;                                 // the windowed layers' caches hold their window
            foreach (var (model, name) in new[] { (tiny, "encoder layers"), (decoder, "decoder"), (windowed, "windowed decoder") })
            {
                var generator = new TextGenerator(model, tokenizer, 64) { KeepCache = false };
                bool rowStarts = model != tiny && generator.SupportsBatches;
                Check(model != decoder || rowStarts, $"{name}: rows of different lengths decode together on {device}");

                // The last position's logits and the cache's length after the prompt's pass, one pass or in pieces.
                (float[] Logits, int Length) Pass(int[] rows, int piece)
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

                    using var decoding = new DecodingContext(device, ids.Length, length + 4) { LastPositionOnly = true };
                    if (starts.Any(s => s > 0))
                    {
                        decoding.SetRowStarts(starts);
                    }

                    using var noGrad = Autograd.NoGrad();
                    using var scope = new TensorScope();
                    var logits = piece >= length ? model.ForwardCached(Tensor.From(input, [ids.Length, length], device), decoding)
                        : generator.ForwardPieces(input, ids.Length, length, decoding, piece);
                    return (logits.ToArray(), decoding.Length);
                }

                int[][] sets = rowStarts ? [[0], [0, 1, 2]] : [[0]];
                foreach (int[] rows in sets)
                {
                    var (one, length) = Pass(rows, int.MaxValue);
                    foreach (int piece in new[] { 5, 4 })
                    {
                        var (pieced, piecedLength) = Pass(rows, piece);
                        float worst = MaxDifference(one, pieced), peak = one.Max(MathF.Abs);
                        Check(piecedLength == length && worst <= 1e-4f * Math.Max(1f, peak),
                            $"{name}, {rows.Length} row(s) in pieces of {piece}: the last logits {worst} from one pass's (largest {peak}), cache length {piecedLength} for {length}");
                    }
                }

                var pieces = greedy with { PrefillChunk = 5 };
                string expected = generator.Generate(texts[0], greedy).Text, actual = generator.Generate(texts[0], pieces).Text;
                Check(actual == expected, $"{name}: '{actual}' with the prompt in pieces, '{expected}' in one pass");

                // A kept cache: the second prompt shares the first's start, the rest fed in pieces after it.
                var keeping = new TextGenerator(model, tokenizer, 64);
                keeping.Generate(texts[1], pieces);
                string extended = texts[1] + " and then " + texts[2];
                expected = generator.Generate(extended, greedy).Text;
                actual = keeping.Generate(extended, pieces).Text;
                Check(actual == expected, $"{name}: '{actual}' after a kept cache's prefix with the rest in pieces, '{expected}' in one pass");
                keeping.ReleaseCache();

                string[] prompts = rowStarts ? texts : ["one two three", "four five six"];
                var batch = generator.GenerateBatch(prompts, greedy).Select(r => r.Text).ToArray();
                var batchPieces = generator.GenerateBatch(prompts, greedy with { PrefillChunk = 3 }).Select(r => r.Text).ToArray();
                Check(batchPieces.SequenceEqual(batch), $"{name}, a batch: '{string.Join("' '", batchPieces)}' in pieces, '{string.Join("' '", batch)}' in one pass");
            }
        }
        finally
        {
            TextGenerator.MinSlidingSteps = least;
        }
    }

    // A windowed decoder generating far past its window: the windowed layers' caches hold the window (moved as they fill,
    // also between recorded steps), every text as with caches of the whole reply, one row and a batch of two.
    internal static void SlidingWindowGeneration(Device device)
    {
        var (_, tokenizer) = TinyLanguageModel(device);
        var spec = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 96,
            Rope = new RopeSettings(500f, null, false), SlidingWindow = 6, SlidingWindowLayers = [true, false],
        };
        using var model = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 8 });
        var options = new GenerationOptions { Seed = 4, NumPredict = 60, Temperature = 0.9f, TopK = 8, RepeatPenalty = 1f, ChunkSize = 7, NumCtx = 96 };
        string[] prompts = ["once upon a time", "the river ran"];
        int least = TextGenerator.MinSlidingSteps;
        try
        {
            (string[] Single, string[] Batch) Generate(bool slide)
            {
                TextGenerator.SlideWindows = slide;
                var generator = new TextGenerator(model, tokenizer, 96) { KeepCache = false };
                var single = prompts.Select(p => generator.Generate(p, options).Text).ToArray();
                var batch = generator.GenerateBatch(["one two three", "four five six"], options).Select(r => r.Text).ToArray();
                return (single, batch);
            }

            TextGenerator.MinSlidingSteps = 4;
            var (slidSingle, slidBatch) = Generate(slide: true);
            var (single, batch) = Generate(slide: false);
            Check(slidSingle.SequenceEqual(single), $"one row: '{string.Join("' '", slidSingle)}' with sliding windows, '{string.Join("' '", single)}' without");
            Check(slidBatch.SequenceEqual(batch), $"a batch: '{string.Join("' '", slidBatch)}' with sliding windows, '{string.Join("' '", batch)}' without");
        }
        finally
        {
            TextGenerator.SlideWindows = true;
            TextGenerator.MinSlidingSteps = least;
        }
    }

    internal static void PrefillPieceFloor(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // arithmetic only: once
        }

        Check(GenerationOptions.DefaultPrefillMinChunk == 256 && new GenerationOptions().PrefillMinChunk == 0, "the floor's default and the option's");
        Check(TextGenerator.PieceOf(0, 1000, 256, 3000) == 256 && TextGenerator.PieceOf(-5_000_000, 1000, 256, 3000) == 256, "no room (or less than none): the floor");
        Check(TextGenerator.PieceOf(200_000, 1000, 256, 3000) == 256, "room for 200 positions: the floor");
        Check(TextGenerator.PieceOf(1_000_000, 1000, 256, 3000) == 1000, "room for 1000 positions: 1000");
        Check(TextGenerator.PieceOf(long.MaxValue, 1000, 256, 3000) == 3000, "room for more than the prompt: the prompt");
        Check(TextGenerator.PieceOf(0, 1000, 256, 100) == 100, "a prompt shorter than the floor: one pass");
        Check(TextGenerator.PieceOf(0, 1000, 0, 3000) == 1, "a floor of 0 counts as 1");
        ThrowsNaming<ArgumentOutOfRangeException>(() => _ = new GenerationOptions { PrefillMinChunk = -1 }, "a negative floor", "PrefillMinChunk");
    }

    internal static void DecodingReuse(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        var spec = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
            QkNorm = true, Rope = new RopeSettings(500f, null, false), SlidingWindow = 8, SlidingWindowLayers = [true, false],
        };
        using var decoder = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 3 });
        using var _ = tiny;
        var greedy = new GenerationOptions { Seed = 0, NumPredict = 14, Temperature = 1f, TopK = 1, RepeatPenalty = 1f, ChunkSize = 4, NumCtx = 64 };
        var sampled = greedy with { Seed = 5, Temperature = 0.8f, TopK = 5, RepeatPenalty = 1.1f };
        foreach (var model in new[] { tiny, decoder })
        {
            var reusing = new TextGenerator(model, tokenizer, 64) { KeepCache = false, ReuseDecoding = true };
            DecodingContext? previous = null;
            Idrak.Abstraction.Generation.ITokenSampler? previousSampler = null;
            // Prompts of one length (the context and sampler kept), a longer one (a new context, the sampler kept), other
            // options, no seed (its sampler not kept), then a seed again.
            var runs = new (string Prompt, GenerationOptions Options, bool SameContext, bool SameSampler)[]
            {
                ("the quick brown fox", greedy, false, false),
                ("the lazy brown dogs", greedy, true, true),
                ("the lazy brown dogs", greedy with { Stop = ["zz"] }, true, true),
                ("a much longer prompt than the others", greedy, false, true),
                ("the quick brown fox", sampled, false, false),
                ("the quick brown cow", sampled, true, true),
                ("the quick brown cat", sampled with { Seed = null }, true, false),
                ("the quick brown cat", greedy, true, false),
            };
            foreach (var (prompt, options, sameContext, sameSampler) in runs)
            {
                string expected = new TextGenerator(model, tokenizer, 64) { KeepCache = false }.Generate(prompt, options).Text;
                string actual = reusing.Generate(prompt, options).Text;
                if (options.Seed is not null)
                {
                    Check(actual == expected, $"{model.Name}: '{prompt}' → '{actual}' reusing the decoding, '{expected}' fresh");
                }

                var (context, sampler, _) = reusing.HeldDecoding;
                Check(context is not null && ReferenceEquals(context, previous) == sameContext,
                    $"{model.Name}: '{prompt}': the context {(sameContext ? "kept" : "made anew")}");
                Check(options.Seed is null ? sampler is null : sampler is not null && ReferenceEquals(sampler, previousSampler) == sameSampler,
                    $"{model.Name}: '{prompt}': the sampler {(options.Seed is null ? "not kept (no seed)" : sameSampler ? "kept" : "made anew")}");
                (previous, previousSampler) = (context, sampler);
            }

            reusing.ReleaseCache();
            var (released, releasedSampler, step) = reusing.HeldDecoding;
            Check(released is null && releasedSampler is null && step is null, $"{model.Name}: ReleaseCache frees them");
        }
    }

    internal static void WordTokenizerBehaviour(Device device)
    {
        _ = device;
        var tokenizer = WordTokenizer.FromTexts(["the lions beat the eagles 3 to 1 .", "rain is likely , bring a coat !"], ["<pad>", "<sum>", "<end>"]);
        Check(tokenizer.Vocabulary[0] == "<pad>" && tokenizer.Vocabulary[2] == "<end>" && tokenizer.Vocabulary[3] == "the", "specials first, then by frequency");
        var ids = tokenizer.Encode("The Lions beat the wolves 3 to 1. <sum> <end>");
        Check(ids.Count == 11 && ids[4] == tokenizer["<unk>"] && ids[8] == tokenizer["."] && ids[9] == 1 && ids[10] == 2, $"encode {string.Join(",", ids)}");
        string whole = tokenizer.Decode(ids);
        Check(whole == " the lions beat the <unk> 3 to 1. <sum> <end>", $"decode '{whole}'");
        string pieces = string.Concat(Enumerable.Range(0, ids.Count).Select(i => tokenizer.Decode([ids[i]])));
        Check(pieces == whole, "piecewise decoding equals whole decoding");
    }

    internal static void ParserSplitsOutput(Device device)
    {
        _ = device;
        const string Raw = "<think>\nThe user wants the latest version.\n</think>\n\nLet me check.<tool_call>\n{\"name\": \"web_fetch\", \"arguments\": {\"url\": \"https://ollama.com\"}}\n</tool_call>";
        var template = new ChatMLTemplate();
        foreach (int size in new[] { 1, 2, 3, 7, 1000 })
        {
            var parser = new ChatOutputParser(template);
            string content = "", thinking = "";
            var calls = new List<ToolCall>();
            for (int i = 0; i < Raw.Length; i += size)
            {
                var d = parser.Feed(Raw.Substring(i, Math.Min(size, Raw.Length - i)));
                content += d.Content; thinking += d.Thinking; calls.AddRange(d.ToolCalls);
            }

            var f = parser.Finish();
            content += f.Content; thinking += f.Thinking; calls.AddRange(f.ToolCalls);
            Check(thinking.Trim() == "The user wants the latest version.", $"chunk {size}: thinking '{thinking}'");
            Check(content == "Let me check.", $"chunk {size}: content '{content}'");
            Check(calls.Count == 1 && calls[0].Name == "web_fetch" && calls[0].Arguments["url"]!.GetValue<string>() == "https://ollama.com",
                $"chunk {size}: tool call");
        }

        var plain = new ChatOutputParser(template);
        var a = plain.Feed("Hello <tool_call>not json</tool_call> bye");
        var b = plain.Finish();
        Check(a.Content + b.Content == "Hello <tool_call>not json</tool_call> bye" && a.ToolCalls.Count + b.ToolCalls.Count == 0, "invalid tool JSON stays text");

        var merged = new ChatOutputParser(template, separateThinking: false);
        var m = merged.Feed("<think>x</think>y");
        var mf = merged.Finish();
        Check(m.Thinking + mf.Thinking == "" && (m.Content + mf.Content) == "xy", "think=false folds reasoning into content");

        var open = new ChatOutputParser(template);
        var o = open.Feed("<think>unfinished");
        var of = open.Finish();
        Check(o.Thinking + of.Thinking == "unfinished", "unterminated reasoning is flushed as reasoning");
    }

    internal static void TemplateRendering(Device device)
    {
        _ = device;
        var template = new ChatMLTemplate();
        var tool = new ToolDefinition("web_fetch", "Fetch a page from the allowlisted search results.",
            JsonNode.Parse("""{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}"""));
        ChatMessage[] messages =
        [
            new("system", "You are a helpful assistant."),
            new("user", "What is the latest Ollama version?"),
            new("assistant", "", ToolCalls: [new ToolCall("web_fetch", new JsonObject { ["url"] = "https://ollama.com" })]),
            new("tool", "v0.12.3", ToolName: "web_fetch"),
        ];
        string prompt = template.Render(messages, [tool], think: null);
        Check(prompt.StartsWith("<|im_start|>system\nYou are a helpful assistant.\n\n# Tools"), "system turn with tools first");
        Check(prompt.Contains("\"name\":\"web_fetch\"") && prompt.Contains("<tools>"), "tool signature listed");
        Check(prompt.Contains("<|im_start|>user\nWhat is the latest Ollama version?<|im_end|>"), "user turn");
        Check(prompt.Contains("<tool_call>{\"name\":\"web_fetch\",\"arguments\":{\"url\":\"https://ollama.com\"}}</tool_call>"), "assistant tool call");
        Check(prompt.Contains("<tool_response>\nv0.12.3\n</tool_response>"), "tool result");
        Check(prompt.EndsWith("<|im_start|>assistant\n"), "open assistant turn");
        Check(template.Render(messages, [], think: false).EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "think=false closes an empty think block");
    }

    internal sealed class ManualClock : TimeProvider
    {
        public DateTimeOffset Now { get; set; } = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
        public override DateTimeOffset GetUtcNow() => Now;
    }

    internal sealed class Dummy : IDisposable
    {
        public bool Disposed { get; private set; }
        public void Dispose() => Disposed = true;
    }

    internal static void KeepAliveAndHost(Device device)
    {
        _ = device;
        Check(KeepAlive.Parse("30m") == TimeSpan.FromMinutes(30), "30m");
        Check(KeepAlive.Parse("1h30m") == TimeSpan.FromMinutes(90), "1h30m");
        Check(KeepAlive.Parse("500ms") == TimeSpan.FromMilliseconds(500), "500ms");
        Check(KeepAlive.Parse("0") == TimeSpan.Zero, "0");
        Check(KeepAlive.Parse("-1") is null && KeepAlive.Parse("-1m") is null, "negative keeps forever");
        Check(KeepAlive.Parse(JsonDocument.Parse("300").RootElement, null) == TimeSpan.FromMinutes(5), "number = seconds");
        Check(KeepAlive.Parse((JsonElement?)null, TimeSpan.FromMinutes(5)) == TimeSpan.FromMinutes(5), "missing uses the default");
        try { KeepAlive.Parse("soon"); Check(false, "invalid duration must throw"); } catch (FormatException) { }

        var clock = new ManualClock();
        var created = new List<Dummy>();
        using var host = new ModelHost<Dummy>(_ => { var d = new Dummy(); created.Add(d); return d; }, TimeSpan.FromMinutes(5), clock);
        using (var lease = host.Acquire("m", TimeSpan.FromMinutes(30)))
        {
            Check(host.Loaded.Single().ActiveUsers == 1 && host.Loaded.Single().ExpiresAt is null, "in use: no expiry");
        }

        Check(host.Loaded.Single().ExpiresAt == clock.Now.AddMinutes(30), "expiry = release time + keep-alive");
        clock.Now = clock.Now.AddMinutes(29);
        host.Sweep();
        Check(host.Loaded.Count == 1, "still loaded before expiry");
        using (host.Acquire("m")) { }
        Check(created.Count == 1, "reused, not reloaded");
        clock.Now = clock.Now.AddMinutes(6);
        host.Sweep();
        Check(host.Loaded.Count == 0 && created[0].Disposed, "unloaded and disposed after the default 5 minutes");

        using (host.Acquire("now", TimeSpan.Zero)) { }
        Check(host.Loaded.Count == 0 && created[1].Disposed, "keep-alive 0 unloads immediately");
        using (host.Acquire("forever", null)) { }
        clock.Now = clock.Now.AddYears(1);
        host.Sweep();
        Check(host.Loaded.Single().Name == "forever", "negative keep-alive never expires");

        // A load (a download, a 7B model) runs without the host's lock: Loaded, Unload and other names never wait for it
        // (the owner's editor froze reading Loaded on its UI thread while a model downloaded), and a second caller for
        // the same name waits for that one load.
        using var gate = new ManualResetEventSlim();
        int slowLoads = 0;
        using var slowHost = new ModelHost<Dummy>(name =>
        {
            if (name == "slow")
            {
                Interlocked.Increment(ref slowLoads);
                gate.Wait(TimeSpan.FromSeconds(30));
            }

            return new Dummy();
        }, TimeSpan.FromMinutes(5), clock);
        var first = Task.Run(() => slowHost.Acquire("slow"));
        var spin = System.Diagnostics.Stopwatch.StartNew();
        while (slowHost.Loading.Count == 0 && spin.Elapsed < TimeSpan.FromSeconds(10))
        {
            Thread.Yield();
        }

        var read = System.Diagnostics.Stopwatch.StartNew();
        var during = slowHost.Loaded;
        read.Stop();
        Check(during.Count == 0 && slowHost.Loading.SequenceEqual(["slow"]), "while loading: Loaded is empty and Loading names the model");
        Check(read.Elapsed < TimeSpan.FromSeconds(1), $"Loaded answers while a load runs (took {read.Elapsed.TotalMilliseconds:F0} ms)");
        var second = Task.Run(() => slowHost.Acquire("slow"));
        using (var other = slowHost.Acquire("other"))
        {
            Check(other.Model is not null && !first.IsCompleted, "another name loads while the slow one is still loading");
        }

        gate.Set();
        using var a = first.GetAwaiter().GetResult();
        using var b = second.GetAwaiter().GetResult();
        Check(slowLoads == 1 && ReferenceEquals(a.Model, b.Model), "two first callers of one name: one load, the same model");
        Check(slowHost.Loaded.Single(m => m.Name == "slow").ActiveUsers == 2 && slowHost.Loading.Count == 0, "both hold it; nothing is loading");

        using var failing = new ModelHost<Dummy>(_ => throw new InvalidOperationException("no such model"), TimeSpan.FromMinutes(5), clock);
        try { failing.Acquire("x"); Check(false, "a failed load throws"); } catch (InvalidOperationException) { }
        Check(failing.Loading.Count == 0 && failing.Loaded.Count == 0, "a failed load leaves nothing loading or loaded");
    }

    // Craft's run (2026-11-01): every failed local load came back later as "a background task nobody awaited", the host's
    // pending load's task faulted with no caller waiting on it.
    internal static void FailedLoadObserved(Device device)
    {
        _ = device;
        string marker = "failed load " + Guid.NewGuid().ToString("N");
        int unobserved = 0;
        void OnUnobserved(object? sender, UnobservedTaskExceptionEventArgs e)
        {
            if (e.Exception.InnerExceptions.Any(x => x.Message == marker
                || x is ObjectDisposedException { ObjectName: { } name } && name.Contains(nameof(Dummy), StringComparison.Ordinal)))
            {
                Interlocked.Increment(ref unobserved);
            }
        }

        TaskScheduler.UnobservedTaskException += OnUnobserved;
        try
        {
            FailLoads(marker);
            for (int i = 0; i < 3; i++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            Check(unobserved == 0, $"a failed load's task is observed by the host ({unobserved} came back as UnobservedTaskException)");
        }
        finally
        {
            TaskScheduler.UnobservedTaskException -= OnUnobserved;
        }
    }

    // A load that throws, and one the host's disposal ends while it runs; nothing of either kept here.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void FailLoads(string marker)
    {
        using var failing = new ModelHost<Dummy>(_ => throw new InvalidOperationException(marker), TimeSpan.FromMinutes(5));
        try { failing.Acquire("x"); Check(false, "a failed load throws"); } catch (InvalidOperationException) { }

        ModelHost<Dummy>? closing = null;
        closing = new ModelHost<Dummy>(_ => { closing!.Dispose(); return new Dummy(); }, TimeSpan.FromMinutes(5));
        try { closing.Acquire("y"); Check(false, "a load the host's disposal ended throws"); } catch (ObjectDisposedException) { }
    }

    internal static (Sequential Model, CharTokenizer Tokenizer) TinyLanguageModel(Device device, int context = 32)
    {
        var tokenizer = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,<>|/_{}\":\n");
        var r = new Random(4);
        var model = new Sequential
        {
            new Embedding(tokenizer.VocabularySize, 16, device, r),
            new PositionalEncoding(context, 16, device),
            new TransformerEncoderLayer(16, 2, dropout: 0f, causal: true, device: device, random: r),
            new LayerNorm(16, device: device),
            new Linear(16, tokenizer.VocabularySize, device: device, random: r),
        };
        return (model, tokenizer);
    }

    internal static void PromptCacheReuse(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        var spec = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
            QkNorm = true, Rope = new RopeSettings(500f, null, false),
        };
        using var decoder = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 3 });
        using var _ = tiny;
        foreach (var model in new[] { tiny, decoder })
        {
            var options = new GenerationOptions { Seed = 5, NumPredict = 12, Temperature = 0.8f, TopK = 5, RepeatPenalty = 1.1f, ChunkSize = 3, NumCtx = 64 };
            string[] prompts = ["the quick brown fox", "the quick brown fox", "the quick brown fox jumps over", "the lazy dog", "the quick brown fox jumps over the"];
            var reused = new TextGenerator(model, tokenizer, 64);
            foreach (string prompt in prompts)
            {
                var fresh = new TextGenerator(model, tokenizer, 64) { KeepCache = false };
                string expected = fresh.Generate(prompt, options).Text;
                string actual = reused.Generate(prompt, options).Text;
                Check(actual == expected, $"{model.Name}: '{prompt}' → '{actual}' with the kept cache, '{expected}' without");
            }

            reused.ReleaseCache();
        }
    }

    internal static void GeneratorBehaviour(Device device)
    {
        var (model, tokenizer) = TinyLanguageModel(device);
        using var _ = model;
        var generator = new TextGenerator(model, tokenizer, contextLength: 32);
        var baseOptions = new GenerationOptions { Seed = 11, NumPredict = 24, Temperature = 1f, TopK = 0, TopP = 0.95f, RepeatPenalty = 1.2f, ChunkSize = 5 };

        var (text, reason, stats) = generator.Generate("hello", baseOptions);
        Check(reason == "length" && stats.GeneratedTokens == 24 && text.Length == 24, $"num_predict: {reason}, {stats.GeneratedTokens} tokens");
        Check(stats.PromptTokens == 5, "prompt tokens counted");

        var noGraph = generator.Generate("hello", baseOptions with { UseGraph = false }).Text;
        var recompute = generator.Generate("hello", baseOptions with { UseCache = false }).Text;
        Check(noGraph == text, "graph replay gives the same text");
        Check(recompute == text, $"full recompute gives the same text ('{recompute}' vs '{text}')");

        string stop = text.Substring(8, 3);
        int first = text.IndexOf(stop, StringComparison.Ordinal);
        var stopped = generator.Generate("hello", baseOptions with { Stop = [stop] });
        Check(stopped.DoneReason == "stop" && stopped.Text == text[..first], $"stop sequence ends the text before it ('{stopped.Text}')");

        var streamed = string.Concat(generator.Stream("hello", baseOptions with { Stop = [stop], ChunkSize = 1 }).Select(c => c.Text));
        Check(streamed == text[..first], "streaming never leaks part of a stop sequence");

        var small = generator.Generate("abcdefghij", baseOptions with { NumCtx = 8, NumPredict = 30 });
        Check(small.Stats.PromptTokens == 7 && small.Text.Length == 30 && small.Stats.ContextResets > 0, "num_ctx truncates the prompt and slides the window");
        foreach (bool cache in new[] { true, false })
        {
            var ended = generator.Generate("abcdefghij", baseOptions with { NumCtx = 8, NumPredict = 30, SlideContext = false, UseCache = cache });
            var room = generator.Generate("abc", baseOptions with { NumCtx = 8, NumPredict = 30, SlideContext = false, UseCache = cache });
            Check(ended.Stats.PromptTokens == 7 && ended.Stats.GeneratedTokens == 1 && ended.DoneReason == "length" && ended.Stats.ContextResets == 0
                  && room.Stats.PromptTokens == 3 && room.Stats.GeneratedTokens == 5 && room.DoneReason == "length" && room.Stats.ContextResets == 0,
                $"no slide{(cache ? "" : ", no cache")}: the reply ends where the window does ({ended.Stats.GeneratedTokens} and {room.Stats.GeneratedTokens} tokens, {ended.DoneReason} and {room.DoneReason})");
        }
    }

    internal static void ChatEndToEnd(Device device)
    {
        var (model, tokenizer) = TinyLanguageModel(device, context: 512);
        using var _ = model;
        var chat = new ChatGenerator(new TextGenerator(model, tokenizer, 512));
        var request = new ChatRequest([new ChatMessage("system", "be brief."), new ChatMessage("user", "hi")], Think: true,
            Options: new GenerationOptions { Seed = 3, NumPredict = 12, NumCtx = 4096 });
        var chunks = chat.Stream(request).ToList();
        var last = chunks[^1];
        Check(last.Done && last.Message is { Role: "assistant" } && last.Stats is { PromptTokens: > 0 }, "final chunk carries the message and stats");
        Check(chat.RenderPrompt(request).Contains("<|im_start|>user\nhi<|im_end|>"), "prompt rendered with the template");

        // Each piece counts the tokens sampled so far, rising to the final piece's count, which is the statistics' own.
        var counts = chunks.Select(c => c.Generated).ToList();
        Check(last.Generated == last.Stats!.GeneratedTokens && counts.SequenceEqual(counts.Order()) && counts.All(c => c > 0),
            $"the pieces' counts {string.Join(", ", counts)}, the final {last.Generated}, the statistics' {last.Stats.GeneratedTokens}");
    }
}
