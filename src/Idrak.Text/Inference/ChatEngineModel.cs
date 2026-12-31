// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;
using System.Runtime.CompilerServices;
using Idrak.Generation;
using Idrak.Inference;
using Idrak.Text.Generation;

namespace Idrak.Text.Inference;

/// <summary>
/// The chat kind of the inference engine: answers chat requests with <see cref="ChatGenerator"/> copies (and continues
/// raw prompts with their text generators), one generation per copy at a time.
/// </summary>
internal sealed class ChatEngineModel(GenerativeModelBuilder settings, Func<Device?, TextGenerator> load, bool owns, bool reloadable)
    : EngineModel<ChatGenerator>(KindName, settings.Hosting(reloadable)), IToolChatModel, ITextModel
{
    /// <summary>The kind's name in the engine's status.</summary>
    public const string KindName = "chat";

    /// <summary>The tools registered with the model, or null.</summary>
    public IToolRegistry? Tools => settings.ToolRegistry;

    /// <summary>The sampling the model's makers recommend: the builder's (<see cref="GenerativeModelBuilder.Sampling"/>), else the last loaded copy's, else null.</summary>
    public SamplingSettings? RecommendedSampling => settings.RecommendedSampling ?? _loadedSampling;

    private volatile SamplingSettings? _loadedSampling;

    public override ChatGenerator LoadCopy()
    {
        var generator = settings.Load(load);
        _loadedSampling = generator.RecommendedSampling;
        if (settings.ImageReader is null && settings.PartReader is null)
        {
            return _loaded = new ChatGenerator(generator, settings.ChatTemplate);
        }

        ChatImages? images = null;
        try
        {
            images = settings.ImageReader?.Invoke(generator);
            return _loaded = new ChatGenerator(generator, settings.ChatTemplate) { Images = images, Parts = settings.PartReader?.Invoke(generator) ?? [] };
        }
        catch
        {
            images?.Owner?.Dispose();
            if (owns)
            {
                generator.Model.Dispose();
            }

            throw;
        }
    }

    public override void UnloadCopy(ChatGenerator copy)
    {
        Interlocked.CompareExchange(ref _loaded, null, copy);
        copy.Images?.Owner?.Dispose();
        foreach (var part in copy.Parts)
        {
            (part as IDisposable)?.Dispose();
        }

        if (owns)
        {
            copy.Generator.Model.Dispose();
        }
    }

    public override ModelDescription Describe(ChatGenerator copy) => TextEngineModel.Describe(Name, Kind, copy.Generator);

    /// <summary>
    /// The kinds of message parts it takes, known before a copy loads: text, images when it was given
    /// <see cref="GenerativeModelBuilder.Images"/>, and the kinds of <see cref="GenerativeModelBuilder.Parts"/>, each when
    /// its chat template renders it (<see cref="ChatTemplate.PartKinds"/>).
    /// </summary>
    public IReadOnlySet<string> PartKinds => _partKinds ??= Kinds();

    private IReadOnlySet<string> Kinds()
    {
        var rendered = (settings.ChatTemplate ?? new ChatMLTemplate()).PartKinds;
        var kinds = new List<string> { ChatParts.Text };
        if (settings.ImageReader is not null && rendered.Contains(ChatParts.Image))
        {
            kinds.Add(ChatParts.Image);
        }

        kinds.AddRange(settings.PartReaderKinds.Where(rendered.Contains));
        return kinds.Count == 1 ? ChatParts.TextOnly : kinds.ToFrozenSet(StringComparer.Ordinal);
    }

    private IReadOnlySet<string>? _partKinds;

    /// <summary>
    /// The prompt's size, measured on the last loaded copy without taking it from the answer it may be giving (rendering,
    /// tokenizing and an encoder's token counts touch neither its cache nor the device); a copy is loaded when none is.
    /// </summary>
    public async ValueTask<ChatPromptSize?> PromptSizeAsync(ChatRequest request, CancellationToken cancellationToken = default)
    {
        ChatParts.ThrowIfUnsupported(this, request, Name);
        if (_loaded is { } copy)
        {
            try
            {
                return copy.PromptSize(request);
            }
            catch (ObjectDisposedException)
            {
                // Unloaded while it was measured: a copy of one's own then.
            }
        }

        using var lease = await Host.AcquireAsync(cancellationToken).ConfigureAwait(false);
        return lease.Copy.PromptSize(request);
    }

    // The last loaded copy still loaded, for measuring.
    private volatile ChatGenerator? _loaded;

    public async IAsyncEnumerable<ChatChunk> StreamAsync(ChatRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ChatParts.ThrowIfUnsupported(this, request, Name);   // before a copy is taken or loaded
        using var lease = await Host.AcquireAsync(cancellationToken).ConfigureAwait(false);
        await foreach (var chunk in lease.Guard(lease.Copy.StreamAsync(request, lease.Token)).ConfigureAwait(false))
        {
            if (chunk.Done)
            {
                lease.Completed(1, chunk.Stats!.GeneratedTokens, chunk.Stats.GenerationDuration);
            }

            yield return chunk;
        }
    }

    public IAsyncEnumerable<GenerationChunk> StreamAsync(string prompt, GenerationOptions options, CancellationToken cancellationToken = default) =>
        TextEngineModel.StreamText(Host, copy => copy.Generator, prompt, options, cancellationToken);
}
