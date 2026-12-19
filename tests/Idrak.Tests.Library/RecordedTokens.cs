// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Generation;

// The tokens a generator samples, recorded through its own sampler hook (TextGenerator.CreateSampler): the first row of
// each step read after the prompt's.
internal abstract partial class Tests
{
    internal sealed class RecordingSampler(ITokenSampler inner, List<int> ids) : ITokenSampler
    {
        public int Rows => inner.Rows;

        public int Vocabulary => inner.Vocabulary;

        public Tensor Ids => inner.Ids;

        public bool Recordable => inner.Recordable;

        public void Sample(Tensor logits) => inner.Sample(logits);

        public void SetHistory(IReadOnlyList<int> tokens) => inner.SetHistory(tokens);

        public void Reset() => inner.Reset();

        public SampledToken[][] Read(int fromStep, int toStep)
        {
            var steps = inner.Read(fromStep, toStep);
            if (fromStep > 0 || toStep > 1)
            {
                ids.AddRange(steps.Select(s => s[0].Id));                // the prompt's own step (0 to 1) is read again later
            }

            return steps;
        }

        public void Dispose() => inner.Dispose();
    }

    /// <summary>Records into <paramref name="sampled"/> every token <paramref name="generator"/> samples from now on.</summary>
    internal static void RecordTokens(TextGenerator generator, List<int> sampled) =>
        generator.CreateSampler = request => new RecordingSampler(TokenSampler.Create(request), sampled);

    /// <summary><paramref name="run"/>'s result, with the tokens <paramref name="generator"/> samples meanwhile recorded into <paramref name="sampled"/>.</summary>
    internal static T WithRecordedTokens<T>(TextGenerator generator, List<int> sampled, Func<T> run)
    {
        var before = generator.CreateSampler;
        RecordTokens(generator, sampled);
        try
        {
            return run();
        }
        finally
        {
            generator.CreateSampler = before;
        }
    }
}
