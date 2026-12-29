// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Layers;

// The token ids of the pass running on this thread, for the layers after the embedding that read them (TokenMemory): the
// embedding of such a model leaves them here (Embedding.FeedsTokens), so a pass takes the ids once, whatever runs it.
internal static class TokenFeed
{
    [ThreadStatic]
    private static (int[]? Tokens, int Rows, int Steps)? t_pass;

    public static void Set(Tensor ids)
    {
        int steps = ids.Rank == 0 ? 1 : ids.Shape[^1];
        t_pass = (ComputeGraph.IsCapturing ? null : ids.ToInt32Array(), steps == 0 ? 0 : ids.Size / steps, steps);
    }

    /// <summary>
    /// The ids of the pass [<paramref name="rows"/>, <paramref name="steps"/>]; none while the pass is recorded, whose ids are
    /// each replay's (<see cref="Abstraction.Generation.IStepInput"/>).
    /// </summary>
    /// <exception cref="InvalidOperationException">No embedding of token ids ran before on this thread, or one of another shape.</exception>
    public static ReadOnlySpan<int> Tokens(int rows, int steps) => t_pass is { } pass && pass.Rows == rows && pass.Steps == steps ? pass.Tokens
        : throw new InvalidOperationException($"A layer reads the pass's token ids [{rows}, {steps}], and the token embedding "
            + (t_pass is { } other ? $"last took [{other.Rows}, {other.Steps}]" : "has not run on this thread") + ": run the model from its token ids, embedding first.");
}
