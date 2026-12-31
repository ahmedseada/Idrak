# Idrak.AspNetCore

Serve Idrak models over HTTP from an ASP.NET Core app: predictions, text generation, chat, and an OpenAI-style `/v1`
API (chat completions, embeddings) that OpenAI clients can call; a request field it does not implement (n above 1, response_format other than text, json_schema, logprobs, top_logprobs, logit_bias, best_of, echo, suffix, audio output, a forced tool_choice)
is refused by name, never ignored. It is a thin layer over the inference engine:
`AddIdrak()` registers the engine in dependency injection, and the `Map...` methods add the endpoints.

The endpoints are a thin layer over the engine and the contracts of `Idrak.Abstraction`: `MapPredictor`
(`IPredictor<TIn, TOut>`), `MapGenerate` (`ITextModel`), `MapChatApi` and `MapCompletionsApi` (`IChatModel`, and
`IEmbedder` for `/v1/embeddings`), `MapIdrakStatus`. With server-side tool execution, `MapChatApi` runs the tools
through `ChatTools.WithTools`: those given to the options, or the chat model's own (`IToolChatModel.Tools`).

```csharp
app.MapChatApi("/api", "my-gpt", o => o.Tools(ToolExecution.Client));                 // the client runs the tools
app.MapChatApi("/agent", "my-gpt", o => o.Tools(ToolExecution.Server, maxRounds: 5, tools: registry));
```

A chat model that reads images (a vision-language model added with `GenerativeModelBuilder.Images`) takes them on
`/v1/chat/completions` as `image_url` data URLs, on `/v1/chat/upload` as a `multipart/form-data` upload (`image`
files, `prompt`, `stream`, ...) and on `MapChatApi` as `images` or image parts; `"grayscale": true` reads them grey.
`ImageInputOptions` limits the images per request and allows http(s) image URLs (off by default):

```csharp
app.MapCompletionsApi("/v1", o => o.Images(i => { i.MaxImages = 4; i.AllowUrls = false; }));
```

Documents go to any chat model: the pages' text layers in reading order, or their pictures where a page has no text that
can be trusted (a scan) and the model reads images. `/v1/chat/completions` takes a `file` content part (`file_data` a
base64 data URL, and `filename`), `/v1/chat/upload` a file under `file`, and `MapChatApi` a `document` part or a document's
data URL among `images`; an `image_url` data URL that holds a document is one too. The bytes decide what a file is, by the
formats registered in `DocumentFormats` (PDF: reference Idrak.Data). `document_options` in the request choose the pages
and what is given of them, and the answer's `documents` say which pages were given, which were left out and why:

```json
{"model": "my-gpt", "document_options": {"pages": "1-3,7", "as": "auto"}, "messages": [{"role": "user", "content": [
  {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0x..."}},
  {"type": "text", "text": "What does the report conclude?"}]}]}
```

`DocumentRequestOptions` limits them, checked before the base64 is decoded or a page is read where the limit allows it; a
request may lower a limit, never raise it, and never names a folder or an address on the server:

```csharp
app.MapCompletionsApi("/v1", o => o.Documents(d =>
{
    d.MaxDocuments = 2;
    d.MaxBytes = 8L << 20;
    d.Input = d.Input with { MaxPages = 20, MaxSeconds = 30 };     // also MaxCharacters, MaxTotalPixels, MaxContext, ...
}));
```

An encoder-decoder (the engine's "seq2seq" kind) is a text model, not a chat model: it answers `/v1/completions`
(`num_beams`, `length_penalty` and `early_stopping` per request), and `/v1/chat/completions` answers it with 400. A
model's own starting options, such as a server's beams, are `TextDefaults`:

```csharp
app.MapCompletionsApi("/v1", o => o.TextDefaults("summarizer", new GenerationOptions { NumBeams = 4, RepeatPenalty = 1f }));
```

## Install

```bash
dotnet add package Idrak.AspNetCore
```

Part of [Idrak](https://www.nuget.org/packages/Idrak), a self-contained deep-learning library for .NET.

## Documentation

Guides, samples and the full API overview: https://github.com/ahmedseada/Idrak

License: Apache 2.0.
