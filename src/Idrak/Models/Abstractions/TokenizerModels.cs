// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models.Abstractions;

/// <summary>
/// The tokenizer model types a tokenizer.json names (<c>model.type</c>). PretrainedTokenizers builds the one a file names
/// by a fixed switch over these (<see cref="BpeTokenizer"/>, <c>WordPieceTokenizer</c>, <c>UnigramTokenizer</c>); another
/// is not registered.
/// </summary>
public static class TokenizerModels
{
    /// <summary>The library's byte-pair-encoding model.</summary>
    public const string Bpe = "BPE";

    /// <summary>The library's WordPiece model (BERT).</summary>
    public const string WordPiece = "WordPiece";

    /// <summary>The library's unigram language model (SentencePiece's: T5, ALBERT, XLNet, XLM-R).</summary>
    public const string Unigram = "Unigram";
}
