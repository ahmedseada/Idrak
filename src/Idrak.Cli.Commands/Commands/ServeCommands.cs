// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using Idrak.Cli.Commands.Serve;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands;

/// <summary>The serve, server, api, ui and mcp serve commands.</summary>
internal static class ServeCommands
{
    public static IReadOnlyList<Command> All { get; } =
    [
        new ServeCommand(),
        new UiCommand(),
        new ServerPsCommand(),
        new ServerStopCommand(),
        new ServerLoadCommand(),
        new ServerUnloadCommand(),
        new ServerKeysAddCommand(),
        new ServerKeysListCommand(),
        new ServerKeysRemoveCommand(),
        new ApiCommand(),
        new PingCommand(),
        new McpServeCommand(),
    ];
}

/// <summary><c>idrak serve MODEL [MODEL...]</c>: the chat API and the OpenAI-style API on one port.</summary>
internal sealed class ServeCommand : Command
{
    public override string Name => "serve";

    public override IReadOnlyCollection<string> Aliases => ["s"];

    public override string Summary => "Serve models over the chat API and the OpenAI-style API on one port";

    /// <inheritdoc />
    /// <remarks>
    /// Its HTTP server's listener, as a host lists it: a host that allows a listener but no console input lists serve as
    /// available, and refuses only <c>--mcp</c> (<see cref="NeedsFor"/>).
    /// </remarks>
    public override CommandNeeds Needs => CommandNeeds.NetworkListener;

    /// <inheritdoc />
    public override CommandNeeds NeedsFor(CommandContext context) => context.Flag("--mcp") ? McpServeCommand.NeedsOf(context) : CommandNeeds.NetworkListener;

    /// <summary>The options of the server (serve and ui).</summary>
    public const string OptionsHelp = """
          -H, --host NAME            address to listen on (default 127.0.0.1; 0.0.0.0 for every interface: without
                                     a key the server prints a warning first)
          -p, --port N               port (default IDRAK_PORT, else the config's serve.port, else 7317; 0 picks a
                                     free one; -p 11434 for clients that expect that port)
              --api-key KEY          require "Authorization: Bearer KEY" (default IDRAK_API_KEY when set); keys
                                     added with 'idrak server keys add' are accepted too; an empty key is refused
              --require-key          refuse to listen on an address other machines reach (0.0.0.0, a LAN address)
                                     without a key, instead of the warning (default IDRAK_SERVE_REQUIRE_KEY)
              --metrics              GET /metrics: requests, tokens, tokens per second, latency, queue and memory
                                     in the plain text format monitoring tools scrape
              --log-requests FILE    one JSON line per model request (time, model, status, tokens, speed)
              --log-content          add the request bodies (prompts) to that log
              --cors ORIGIN          allow browser pages from ORIGIN (repeatable or comma-separated; * for any)
              --control-origins O    browser pages from O may also call the control endpoints (POST /idrak/load,
                                     /idrak/unload, /idrak/stop; repeatable or comma-separated; * for any); default
                                     IDRAK_SERVE_CONTROL_ORIGINS, else only the server's own page and the origins
                                     --cors names (not --cors *); a page from another origin gets 403, and the
                                     command-line client and scripts (no Origin) are not affected
              --any-content-type     read a JSON body whatever its Content-Type says (curl -d without -H); off, a
                                     JSON route answers another type with 415, so a cross-site form cannot post to
                                     it (default IDRAK_SERVE_ANY_CONTENT_TYPE)
              --max-concurrency N    model requests answered at once; the rest wait (default 0: no limit)
              --keep-alive DURATION  unload a model after this long without use: 30s, 5m, 1h, 0 (after each
                                     request) or -1 (never) (default 5m)
              --max-request-mb N     the largest request body, images included (default 32); larger is a 413
              --max-images N         the most images in one request (default 8)
              --max-documents N      the most documents (PDF, or any registered format) in one request (default 4,
                                     IDRAK_SERVE_MAX_DOCUMENTS; 0: none are taken)
              --document-option K=V  how documents are read, and their limits (repeatable): max_pages (default 100),
                                     max_characters, max_total_pixels, max_seconds (default 60), max_context, dpi,
                                     longest_side, fonts (a folder), ...; a request gives its own as
                                     "document_options": {"pages": "1-3", "as": "images"}, which may lower a limit
                                     and never raise one
              --grayscale            read a vision model's images grey (some OCR fine-tunes ask for it; an alias
                                     can keep it); a request can also ask with "grayscale": true
              --image-transform P    image transforms run on every image first, in order, as Pillow does them
                                     (such as grayscale,max_width=1024,contrast=1.5; an alias can keep them); a
                                     request gives its own as "image_transforms" (they replace these; "none": none)
              --vision-option K=V    an option of a vision model's family for every image (repeatable; the family
                                     names the keys it takes; with the Gemma 3 plug-in, do_pan_and_scan=true adds
                                     crops of a tall or wide page); a request gives its own as "vision_options":
                                     {"KEY": VALUE}, over these
              --allow-image-urls     let image_url parts name http(s) addresses the server downloads (off: data
                                     URLs and uploads only; each download is held to --max-request-mb and 30 s);
                                     loopback, link-local, private, multicast and reserved addresses are refused,
                                     redirects included; through a proxy, https only, by a tunnel to the address
                                     checked
              --allow-private-image-urls
                                     with --allow-image-urls, let downloads reach those addresses too (default
                                     IDRAK_SERVE_PRIVATE_IMAGE_URLS)
              --refuse-proxied-image-urls
                                     refuse every image URL a proxy would carry (default
                                     IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS)
              --beams N              an encoder-decoder's beam search for every request (default 1: the sampler); a
                                     /v1/completions request or an MCP generate call gives its own as num_beams
              --length-penalty F     the beams' length penalty (default 1: the mean log-probability; 0: the sum)
              --sharing POLICY       how models loaded together share the GPU: turns (the default: the one that runs
                                     gets the room it needs from the others, long answers take turns), idle (only
                                     models without a request give room), none (each keeps what it has) or one a
                                     plug-in registers (IDRAK_DEVICE_SHARING)
              --share [NAME:]OPTIONS a served model's part of the GPU beside the others (repeatable): priority=N
                                     (lower gives room first), least=MIB and most=MIB (kept, at most taken) and
                                     keep (never gives any), separated by commas, such as chat:priority=1 (without
                                     NAME: every model; an alias can keep it as "share"; IDRAK_MODEL_SHARE)
          -w, --weights FORMAT       int8, int4, bf16 or a registered packed format
              --head-weights F       the output head's format beside -w (bf16: the checkpoint's own scores, less
                                     memory than int8/int4 heads, slower)
          -k, --kv FORMAT            the KV cache format (float32, int8, bfloat16 or a registered one)
              --context N            the longest context to allocate
              --adapter DIR          merge a LoRA or DoRA adapter into the weights (one tuned on images: its
                                     trained projector and image preparation too)
              --device-layers N      decoder layers kept on the GPU when a model does not fit it; the rest are
                                     computed by the CPU from system memory (auto: as the GPU's free memory allows;
                                     IDRAK_DEVICE_LAYERS, IDRAK_WEIGHT_PLACEMENT)
              --moe-experts P        where a mixture-of-experts model's experts live: resident, offload (the most used
                                     on the GPU, the rest in system memory) or auto (the default; IDRAK_MOE_EXPERTS,
                                     IDRAK_MOE_DEVICE_EXPERTS_MB, IDRAK_MOE_COLD, IDRAK_MOE_HOST_COPIES)
              --dtype TYPE           the element type the run computes in: auto (the default, picked per run) or
                                     float32 (IDRAK_DEFAULT_DTYPE)
        """;

    public override string Usage => $"""
        MODEL [MODEL...] [options]

        Serves each MODEL (a Hugging Face id, a folder, a GGUF file, a .ikm package or an alias; NAME=MODEL serves it
        as NAME) on one port. Each model loads on its first request and unloads after --keep-alive without use.

        Options:
        {OptionsHelp}

        Endpoints:
          chat API           POST /api/chat (streamed lines, tool calls, think, keep_alive), GET /api/tags,
                             GET /api/ps, GET /api/version
          OpenAI-style API   GET /v1/models, POST /v1/chat/completions (stream, tools, image_url parts as data
                             URLs, file parts with a document's file_data), POST /v1/completions; POST /v1/embeddings answers 404 (no embedding model
                             can be served yet)
          image upload       POST /v1/chat/upload, a multipart/form-data form: image or file (one or more
                             images or documents), prompt, and optionally system, stream (true: server-sent
                             events), max_tokens, temperature, grayscale, vision_options (a JSON object),
                             image_transforms, document_options (a JSON object), model; answers as
                             /v1/chat/completions
          web chat           GET /ui
          control            GET /idrak/ps, POST /idrak/load, /idrak/unload, /idrak/stop, GET /idrak/status
          metrics            GET /metrics (with --metrics)
        A vision-language model (Gemma 3, such as an OCR fine-tune) takes images on /v1/chat/completions,
        /v1/chat/upload and /api/chat (PNG, JPEG, BMP, PPM/PGM; turned upright by their EXIF orientation); a
        text-only model answers an image with 400. Every chat model takes documents there too: a page's text layer, or
        its picture where the page has none that can be trusted and the model reads images; the answer's "documents"
        says what was given of each page and what was left out, and one that does not fit the context window is
        answered with 400 saying which pages do. An encoder-decoder (a folder whose architecture a plug-in registers as
        one) answers prompts on /v1/completions and MCP generate (num_beams, length_penalty and early_stopping per
        request, --beams and --length-penalty for every request); the chat routes answer it with 400 and the web chat
        leaves it out. Tool calls are returned to the client, which runs the tools. A request field the OpenAI-style API
        does not implement (response_format other than text, json_schema, logprobs, top_logprobs, logit_bias, a
        tool_choice other than auto or none, functions, n above 1, best_of, echo, suffix, audio output) is answered
        with 400 naming it, never ignored. JSON routes take Content-Type: application/json (curl -H "Content-Type:
        application/json"; --any-content-type for clients that send none). Point clients at http://127.0.0.1:7317 (the
        chat API's base address, or http://127.0.0.1:7317/v1 for the OpenAI-style API), or serve on the port they
        expect with -p.

        MCP:
              --mcp                  serve over the Model Context Protocol instead of the chat API: the models as
                                     the tools generate and chat (each takes a "model" argument when several are
                                     served), on standard input/output until the client disconnects (or with
                                     --transport http, at a printed address with a printed token, until Ctrl+C);
                                     status lines go to the error output
              --tools FILE.dll       with --mcp, also serve the tools an assembly declares (repeatable)
        {McpServeCommand.TransportHelp}

        Examples:
          idrak serve Qwen/Qwen3-0.6B
          idrak serve qwen -p 11434                      # for clients that expect the chat API on port 11434
          idrak s qwen phi -p 8080 --api-key $KEY        # two models on one port
          idrak serve chat=qwen words=phi --share chat:priority=1   # words gives its room on the GPU to chat first
          idrak serve tiny=./tiny.gguf -d vulkan:0 -k int8 --keep-alive 30m --cors http://localhost:3000
          idrak serve ocr=your-org/your-ocr-model -d cuda:0 -w bf16 --grayscale
          idrak serve qwen --max-documents 2 --document-option max_pages=20
          idrak serve ocr --image-transform "grayscale,max_width=1024,contrast=1.5"
          idrak serve qwen --mcp --tools ./MyTools.dll  # an MCP client's configuration starts it this way
          idrak serve qwen --mcp --transport http        # MCP for clients that connect to it (address and token printed)
        """;

    public override IReadOnlyCollection<string> ValueOptions => [.. ServeOptions.ValueOptions, .. ModelChoices.ValueOptions, ModelChoices.DeviceLayersOption, ModelChoices.MoeExpertsOption, ModelChoices.DtypeOption, "--tools", .. McpServeCommand.TransportOptions];

    public override IReadOnlyCollection<string> Flags => [.. ServeOptions.Flags, "--mcp", .. McpServeCommand.TransportFlags];

    public override IReadOnlyDictionary<string, string> ShortForms => ServeOptions.ShortForms.Concat(ModelChoices.ShortForms).ToDictionary();

    public override int Run(CommandContext context)
    {
        var settings = ServeOptions.ReadSettings(context);
        if (!context.Flag("--mcp"))
        {
            if (McpServeCommand.TransportOptions.Any(o => context.Option(o) is not null) || McpServeCommand.TransportFlags.Any(context.Flag))
            {
                throw new UsageException("--transport, --mcp-address, --mcp-token, --mcp-max-sessions, --mcp-allow-remote and --mcp-replace-idle choose how MCP is served; add --mcp.");
            }

            return context.Options("--tools").Count > 0 ? throw new UsageException("--tools serves tools over MCP; add --mcp.")
                : CommandServers.Get(context).Serve(context, settings, ServeOptions.ReadModels(context, context.Positional), null);
        }

        var tools = Shared.ToolAssemblies.Load(context.Options("--tools"));
        return CommandServers.Get(context).ServeMcp(context, settings, ServeOptions.ReadModels(context, context.Positional), tools);
    }
}

/// <summary><c>idrak ui MODEL</c>: the server with its web chat page opened in the browser.</summary>
internal sealed class UiCommand : Command
{
    public override string Name => "ui";

    public override string Summary => "Serve models and open a small web chat page in the browser";

    /// <inheritdoc />
    public override CommandNeeds Needs => CommandNeeds.NetworkListener;

    public override string Usage => $"""
        MODEL [MODEL...] [options]

        Starts the same server as 'idrak serve' (every serve option applies) and opens its chat page (/ui) in the
        browser; the page streams answers from the OpenAI-style API.

        Options:
              --no-browser           print the page's address instead of opening it
        {ServeCommand.OptionsHelp}

        Examples:
          idrak ui Qwen/Qwen3-0.6B
          idrak ui qwen -p 8080 --no-browser
        """;

    public override IReadOnlyCollection<string> ValueOptions => [.. ServeOptions.ValueOptions, .. ModelChoices.ValueOptions, ModelChoices.DeviceLayersOption, ModelChoices.DtypeOption];

    public override IReadOnlyCollection<string> Flags => [.. ServeOptions.Flags, "--no-browser"];

    public override IReadOnlyDictionary<string, string> ShortForms => ServeOptions.ShortForms.Concat(ModelChoices.ShortForms).ToDictionary();

    public override int Run(CommandContext context)
    {
        var settings = ServeOptions.ReadSettings(context);
        var models = ServeOptions.ReadModels(context, context.Positional);
        return CommandServers.Get(context).Serve(context, settings, models, url =>
        {
            string page = url + "/ui";
            if (context.Flag("--no-browser") || !Open(page))
            {
                context.Write($"Open {page} in a browser.");
            }
        });
    }

    private static bool Open(string url)
    {
        try
        {
            using var _ = Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            return true;
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or PlatformNotSupportedException)
        {
            return false;
        }
    }
}
