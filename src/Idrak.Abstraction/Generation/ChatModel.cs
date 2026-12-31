// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Generation;

/// <summary>Timing and token counts of one generation (durations as in common LLM server APIs).</summary>
/// <param name="PromptTokens">Tokens of the (possibly truncated) prompt that were processed.</param>
/// <param name="PromptDuration">Time to process the prompt (prefill), including the first sampled token.</param>
/// <param name="GeneratedTokens">Tokens sampled (including any that form a stop sequence).</param>
/// <param name="GenerationDuration">Time spent generating after the prompt.</param>
/// <param name="TotalDuration">Wall time of the whole call.</param>
/// <param name="ContextResets">Times the context window filled up and was re-read from its last half.</param>
public sealed record GenerationStats(int PromptTokens, TimeSpan PromptDuration, int GeneratedTokens, TimeSpan GenerationDuration,
    TimeSpan TotalDuration, int ContextResets)
{
    /// <summary>
    /// Tokens of the prompt read from the cache kept from the last generation (a shared prefix: <c>TextGenerator.KeepCache</c>)
    /// instead of being processed again; 0 when none was (the prompt's pass processed <see cref="PromptTokens"/> less these).
    /// </summary>
    public int CachedTokens { get; init; }

    /// <summary>
    /// Tokens a draft model proposed (<see cref="GenerationOptions.Draft"/>, speculative decoding); 0 without one. Of
    /// <see cref="GeneratedTokens"/>, <see cref="DraftAccepted"/> came from the draft and the rest from the target.
    /// </summary>
    public int DraftTokens { get; init; }

    /// <summary>The draft's proposals the target kept (<see cref="DraftTokens"/>).</summary>
    public int DraftAccepted { get; init; }

    /// <summary>The share of the draft's proposals kept, 0 to 1 (0 without a draft).</summary>
    public double DraftAcceptance => DraftTokens > 0 ? (double)DraftAccepted / DraftTokens : 0;

    /// <summary>The target's passes over the draft's proposals (speculative rounds); 0 without a draft.</summary>
    public int DraftRounds { get; init; }

    /// <summary>Generated tokens per second.</summary>
    public double TokensPerSecond => GenerationDuration.TotalSeconds > 0 ? GeneratedTokens / GenerationDuration.TotalSeconds : 0;
}

/// <summary>A chat request: the conversation, optional tools, reasoning mode and generation options.</summary>
/// <param name="Messages">The conversation so far (system, user, assistant and tool messages).</param>
/// <param name="Tools">Functions the model may call.</param>
/// <param name="Think">true: return reasoning separately; false: suppress it; null: model default (returned separately if produced).</param>
/// <param name="Options">Sampling and length options; the template's stop sequences are added to <see cref="GenerationOptions.Stop"/>.</param>
public sealed record ChatRequest(IReadOnlyList<ChatMessage> Messages, IReadOnlyList<ToolDefinition>? Tools = null, bool? Think = null,
    GenerationOptions? Options = null)
{
    /// <summary>
    /// Options for the model's vision family, for this request's images (over the encoder's own; null: none): the family
    /// reads its own keys and refuses others (<see cref="IVisionEncoder.Blocks"/>). A text-only model ignores them.
    /// </summary>
    public VisionOptions? VisionOptions { get; init; }

    /// <summary>
    /// The image transforms for this request's images, run on each decoded image before the model's own preprocessing
    /// (<see cref="ImageTransformPipeline"/>: <c>grayscale,max_width=1024,contrast=1.5</c>, in that order); null: the
    /// model's default (none unless whoever made it set one); an empty pipeline: none. Family-neutral: an app passes what
    /// a fine-tune's card asks for. A text-only model ignores them.
    /// </summary>
    public ImageTransformPipeline? ImageTransforms { get; init; }

    /// <summary>
    /// Encode the rendered prompt with the tokenizer's special tokens added (<see cref="ChatTemplate.AddedPrefix"/>), as
    /// transformers does when a pipeline renders the template to text and then calls the processor or tokenizer on it
    /// without <c>add_special_tokens=False</c> (Gemma's prompt then starts with two &lt;bos&gt;). Off by default: the
    /// template's tokens alone, as the model was trained on; on to match such a pipeline token for token.
    /// </summary>
    public bool AddSpecialTokens { get; init; }
}

/// <summary>
/// The token ids of one generated reply, as the model saw and sampled them (<see cref="GenerationOptions.ReturnTokens"/>):
/// what a fine-tune of the reply trains on, so it learns exactly what was sampled and never a re-encoding of the text
/// (which can give other ids). The reply's ids run up to the token that completed a stop sequence (the end-of-turn marker
/// included), or to the last one sampled when the reply ended otherwise.
/// </summary>
/// <param name="Prompt">The prompt's ids as rendered and fed (after any cut to the context window).</param>
/// <param name="Reply">The ids sampled, in order.</param>
/// <param name="LogProbabilities">
/// log p of each of <paramref name="Reply"/> under the distribution it was drawn from (after the temperature and the top-k,
/// top-p and min-p filters; <see cref="GenerationOptions.ReturnLogProbabilities"/>), or null when not asked for.
/// </param>
public sealed record ChatTokens(int[] Prompt, int[] Reply, float[]? LogProbabilities = null);

/// <summary>A streamed piece of the assistant's reply; the final one carries the reason, the full message and statistics.</summary>
/// <param name="Delta">What this piece added (content, reasoning, completed tool calls).</param>
/// <param name="Done">True for the final piece.</param>
/// <param name="DoneReason">"stop" or "length" on the final piece.</param>
/// <param name="Message">The complete assistant message, on the final piece.</param>
/// <param name="Stats">Statistics, on the final piece.</param>
public sealed record ChatChunk(ChatDelta Delta, bool Done = false, string? DoneReason = null, ChatMessage? Message = null, GenerationStats? Stats = null)
{
    /// <summary>The prompt's and the reply's ids, on the final piece when the request asked for them (<see cref="GenerationOptions.ReturnTokens"/>); null otherwise.</summary>
    public ChatTokens? Tokens { get; init; }

    /// <summary>
    /// The tokens sampled so far when the piece was made (on the final piece all of them, as <see cref="GenerationStats.GeneratedTokens"/>),
    /// so a reader shows the count and the rate while the reply streams; 0 from a model that does not count them.
    /// </summary>
    public int Generated { get; init; }
}

/// <summary>How much of the context window a request's prompt takes (<see cref="IChatModel.PromptSizeAsync"/>).</summary>
/// <param name="Tokens">The prompt's tokens, its images' and other parts' included.</param>
/// <param name="Context">The context window in tokens, as the request's options bound it.</param>
public readonly record struct ChatPromptSize(int Tokens, int Context)
{
    /// <summary>The tokens left for the answer; less than 1 when the prompt does not fit whole.</summary>
    public int Left => Context - Tokens;
}

/// <summary>Anything that answers chat requests: <c>ChatGenerator</c>, a model hosted by the inference engine, or <c>FakeChatModel</c> in tests.</summary>
public interface IChatModel
{
    /// <summary>
    /// The kinds of message parts (<see cref="ChatPart.Kind"/>) the model takes: "text" only unless it says more (a
    /// vision-language model adds "image"). A request with a part of another kind fails
    /// (<see cref="ChatParts.ThrowIfUnsupported(IChatModel, ChatRequest, string?)"/>, which every chat model of the library
    /// calls before it answers), so a model never answers as if a part were not there. A model that forwards to another
    /// (a wrapper) returns the inner model's kinds.
    /// </summary>
    IReadOnlySet<string> PartKinds => ChatParts.TextOnly;

    /// <summary>
    /// The sampling the model's makers recommend (its generation_config.json, <see cref="SamplingSettings.Read"/>), or null
    /// when it has none or the model does not know (the default). An app lays it under its explicit values with
    /// <see cref="SamplingSettings.Resolve"/>. A model that forwards to another returns the inner model's.
    /// </summary>
    SamplingSettings? RecommendedSampling => null;

    /// <summary>
    /// The size of <paramref name="request"/>'s prompt against the model's context window, measured without answering it, so
    /// an app can say what does not fit before a prompt is cut (a document's pages, <see cref="ChatDocuments"/>); null when the
    /// model does not know (the default). A model that forwards to another returns the inner model's. Loads a model that
    /// is not loaded yet.
    /// </summary>
    /// <exception cref="NotSupportedException">A message part whose kind is not in <see cref="PartKinds"/>.</exception>
    ValueTask<ChatPromptSize?> PromptSizeAsync(ChatRequest request, CancellationToken cancellationToken = default) => default;

    /// <summary>
    /// Streams the reply to <paramref name="request"/>; the last chunk has <see cref="ChatChunk.Done"/> set and carries the
    /// full message. Throws <see cref="NotSupportedException"/> for a message part whose kind is not in <see cref="PartKinds"/>.
    /// </summary>
    IAsyncEnumerable<ChatChunk> StreamAsync(ChatRequest request, CancellationToken cancellationToken = default);
}
