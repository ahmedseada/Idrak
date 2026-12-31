// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.AspNetCore;
using Idrak.Cli.Shared;
using Idrak.Datasets;
using Idrak.Generation;
using Idrak.Inference;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Generation;
using Idrak.Text.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using static Idrak.Cli.Commands.Serve.ServeOptions;
using Seq2SeqRun = Idrak.Cli.Commands.Run.Seq2SeqRun;

namespace Idrak.Cli.Commands.Serve;

/// <summary>
/// The server behind <c>idrak serve</c> and <c>idrak ui</c>: an inference engine with every model loaded on its first
/// request and unloaded after the keep-alive time, the chat API (<c>/api/chat</c>, <c>/api/tags</c>, <c>/api/ps</c>,
/// <c>/api/version</c>), the OpenAI-style API (<c>/v1</c>), a web chat page (<c>/ui</c>) and the control endpoints the
/// <c>server</c> commands use (<c>/idrak/ps</c>, <c>/idrak/load</c>, <c>/idrak/unload</c>, <c>/idrak/stop</c>,
/// <c>/idrak/status</c>).
/// </summary>
internal sealed class ServeHost
{
    private const string Internal = "/idrak/models";           // where each model's chat API is mapped; /api/chat dispatches to it

    private static readonly string[] ModelRoutes = ["/api/chat", "/v1/chat/completions", "/v1/chat/upload", "/v1/completions", "/v1/embeddings"];

    private readonly CommandContext _context;
    private readonly object _print = new();
    private readonly ConcurrentDictionary<string, DateTimeOffset> _lastUsed = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, long> _memory = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, long> _requests = new(StringComparer.Ordinal);
    private StreamWriter? _requestLog;
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<TextGenerator, PretrainedModel> _loaded = [];
    private bool _mcp;

    // The explicit origins of --cors and --control-origins, normalized (--cors * lets any page read answers, not drive the server).
    private readonly Lazy<HashSet<string>> _allowedOrigins;

    public ServeHost(CommandContext context, ServeSettings settings, IReadOnlyList<ServedModel> models)
    {
        _context = context;
        Settings = settings;
        Served = models;
        _allowedOrigins = new(() => new HashSet<string>(
            settings.ControlOrigins.Concat(settings.Cors).Where(o => o != "*").Select(o => NormalizeOrigin(o)).OfType<string>(), StringComparer.OrdinalIgnoreCase));
    }

    public ServeSettings Settings { get; }

    public IReadOnlyList<ServedModel> Served { get; }

    /// <summary>Starts the server, prints where it listens, waits for Ctrl+C, the host's stop or <c>idrak server stop</c>, then drains open requests.</summary>
    public int Run(Action<string>? started = null)
    {
        if (Settings.PublicBind && !Settings.NeedsKey)
        {
            _context.Error(PublicBindWarning(Settings.Host));       // first: other machines reach a server nothing guards
        }

        if (Settings.RequestLog is { } log)
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(log))!);
            // Others may read (or tail) the log while the server writes it: on Windows a plain writer would lock them out.
            _requestLog = new StreamWriter(new FileStream(log, FileMode.Append, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete));
        }

        var app = Build();
        try
        {
            app.StartAsync().GetAwaiter().GetResult();
        }
        catch (IOException e)
        {
            ((IAsyncDisposable)app).DisposeAsync().AsTask().GetAwaiter().GetResult();
            _requestLog?.Dispose();
            _context.Error($"idrak serve: cannot listen on {Settings.Host}:{Settings.Port} ({e.Message}). Choose another port with --port, or stop the server using it.");
            return ExitCodes.Failed;
        }

        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        int port = new Uri(url).Port;
        string local = IsWildcard(Settings.Host) ? $"http://127.0.0.1:{port}" : url;
        string state = ServerState.Write(_context, local, port, Served.Select(m => m.Name));
        // The host's stop (an app's Stop button) ends the server as Ctrl+C does the console's: the requests answered, closed.
        using var hostStop = _context.Cancellation.Register(() => app.Lifetime.StopApplication());
        try
        {
            Announce(local);
            started?.Invoke(local);
            app.WaitForShutdownAsync().GetAwaiter().GetResult();
        }
        finally
        {
            ServerState.Remove(state);
            ((IAsyncDisposable)app).DisposeAsync().AsTask().GetAwaiter().GetResult();
            _requestLog?.Dispose();
        }

        Print("server stopped");
        return ExitCodes.Ok;
    }

    private void Announce(string url)
    {
        string keep = Settings.KeepAlive is null ? "stays loaded" : Settings.KeepAlive == TimeSpan.Zero ? "unloads after each request" : $"unloads after {Settings.KeepAliveText} idle";
        _context.Write($"Serving {Served.Count} model{(Served.Count == 1 ? "" : "s")} on {url} (device {_context.Device}; each loads on its first request and {keep})");
        _context.Table(["Model", "Kind", "Source"], Served.Select(m => (IReadOnlyList<string>)[m.Name, m.Kind, m.Source]));
        _context.Write($"Chat API          {url}/api/chat");
        _context.Write($"OpenAI-style API  {url}/v1");
        var encoderDecoders = Served.Where(m => m.EncoderDecoder is not null).ToList();
        if (encoderDecoders.Count > 0)
        {
            _context.Write($"Encoder-decoders  {string.Join(", ", encoderDecoders.Select(m => $"{m.Name} ({m.EncoderDecoder})"))}: prompts on POST {url}/v1/completions and the MCP tool "
                + $"generate ({BeamText()}; a request gives num_beams, length_penalty, early_stopping); the chat routes refuse them");
        }

        var vision = Served.Where(m => m.ReadsImages).ToList();
        if (vision.Count > 0)
        {
            _context.Write($"Images            {string.Join(", ", vision.Select(m => m.Name + (m.Choice.Transforms is { IsEmpty: false } t ? $" ({t})" : "")))}: image_url parts on /v1/chat/completions, "
                + $"or a form upload to {url}/v1/chat/upload (up to {Settings.MaxImages} per request, {Settings.MaxRequestBytes / (1024 * 1024)} MB a request)");
        }

        if (Settings.MaxDocuments > 0 && Served.Any(m => m.EncoderDecoder is null))
        {
            var limits = new DocumentRequestOptions();
            DocumentLimits(limits);
            _context.Write($"Documents         {string.Join(", ", DocumentFormats.Names)}: file parts on /v1/chat/completions, a form upload, or /api/chat's images (up to {Settings.MaxDocuments} per request, "
                + $"{Most(limits.Input.MaxPages)} pages and {Most(limits.Input.MaxSeconds)} seconds a request)");
        }

        _context.Write($"Web chat          {url}/ui");
        if (Settings.Metrics)
        {
            _context.Write($"Metrics           {url}/metrics");
        }

        if (Settings.RequestLog is { } log)
        {
            _context.Write($"Request log       {System.IO.Path.GetFullPath(log)}{(Settings.LogContent ? " (with the request bodies)" : "")}");
        }

        _context.Write($"Stop with Ctrl+C or: idrak server stop -p {new Uri(url).Port}");
        _context.WriteJson(new JsonObject
        {
            ["url"] = url,
            ["chat_api"] = url + "/api",
            ["openai_style_api"] = url + "/v1",
            ["upload"] = url + "/v1/chat/upload",
            ["max_request_bytes"] = Settings.MaxRequestBytes,
            ["max_images"] = Settings.MaxImages,
            ["max_documents"] = Settings.MaxDocuments,
            ["document_formats"] = new JsonArray([.. DocumentFormats.Names.Select(n => (JsonNode)n)]),
            ["image_urls"] = Settings.AllowImageUrls,
            ["private_image_urls"] = Settings.AllowImageUrls && Settings.AllowPrivateImageUrls,
            ["proxied_image_urls"] = Settings.AllowImageUrls && !Settings.RefuseProxiedImageUrls,
            ["ui"] = url + "/ui",
            ["device"] = _context.Device.ToString(),
            ["keep_alive"] = Settings.KeepAliveText,
            ["max_concurrency"] = Settings.MaxConcurrency,
            ["beams"] = Settings.Beams,
            ["length_penalty"] = Settings.LengthPenalty,
            ["api_key"] = Settings.NeedsKey,
            ["metrics"] = Settings.Metrics ? url + "/metrics" : null,
            ["request_log"] = Settings.RequestLog is { } file ? System.IO.Path.GetFullPath(file) : null,
            ["models"] = new JsonArray([.. Served.Select(m => (JsonNode)new JsonObject
            {
                ["name"] = m.Name, ["kind"] = m.Kind, ["source"] = m.Source, ["path"] = m.Path, ["images"] = m.ReadsImages, ["audio"] = m.ReadsAudio, ["grayscale"] = m.ReadsImages && m.Choice.Grayscale,
                ["image_transforms"] = m.ReadsImages && !m.Choice.Transforms.IsEmpty ? m.Choice.Transforms.ToString() : null,
            })]),
        });
        _context.Output.Flush();
    }

    private WebApplication Build()
    {
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.Services.Configure<ConsoleLifetimeOptions>(o => o.SuppressStatusMessages = true);
        builder.Services.Configure<HostOptions>(o => o.ShutdownTimeout = TimeSpan.FromSeconds(30));      // open requests drain
        builder.WebHost.UseUrls($"http://{ListenHost(Settings.Host)}:{Settings.Port}");
        builder.WebHost.ConfigureKestrel(o => o.Limits.MaxRequestBodySize = Settings.MaxRequestBytes);
        builder.Services.Configure<Microsoft.AspNetCore.Http.Features.FormOptions>(o => o.MultipartBodyLengthLimit = Settings.MaxRequestBytes);
        if (Settings.Cors.Count > 0)
        {
            builder.Services.AddCors(o => o.AddDefaultPolicy(p =>
            {
                p.AllowAnyHeader().AllowAnyMethod();
                if (Settings.Cors.Contains("*"))
                {
                    p.AllowAnyOrigin();
                }
                else
                {
                    p.WithOrigins([.. Settings.Cors]);
                }
            }));
        }

        builder.Services.AddIdrak().LoadOnFirstUse().Configure((_, engine) => AddModels(engine));

        var app = builder.Build();
        if (Settings.Cors.Count > 0)
        {
            app.UseCors();
        }

        app.Use(Log);
        app.Use(Guard);
        app.Use(Authorize);
        var gate = Settings.MaxConcurrency > 0 ? new SemaphoreSlim(Settings.MaxConcurrency) : null;
        app.Use((http, next) => Dispatch(http, next, gate));
        app.UseRouting();

        for (int i = 0; i < Served.Count; i++)
        {
            if (Served[i].EncoderDecoder is not null)
            {
                continue;                                       // not a chat model: /api/chat refuses it (Dispatch)
            }

            string name = Served[i].Name;
            app.MapChatApi($"{Internal}/{i}/api", name, o => o.Tools(ToolExecution.Client).ModelName(name).Version(Version).Images(Limits).Documents(DocumentLimits));
        }

        app.MapGet("/", () => Results.Text("Idrak is running\n"));
        app.MapGet("/api/version", () => Results.Json(new { version = Version }));
        app.MapGet("/api/tags", Tags);
        app.MapGet("/api/ps", (InferenceEngine engine) => Ps(engine));
        app.MapCompletionsApi("/v1", o =>
        {
            o.Images(Limits);
            o.Documents(DocumentLimits);
            foreach (var model in Served.Where(m => m.EncoderDecoder is not null))
            {
                o.TextDefaults(model.Name, TextDefaults());                 // --beams and --length-penalty, under a request's own fields
            }
        });
        string page = ChatPage.For(Served.Where(m => m.EncoderDecoder is not null).Select(m => m.Name));
        app.MapGet("/ui", () => Results.Content(page, "text/html; charset=utf-8"));
        app.MapIdrakStatus("/idrak/status");
        if (Settings.Metrics)
        {
            app.MapGet("/metrics", (InferenceEngine engine) => Results.Text(Metrics(engine), "text/plain; version=0.0.4; charset=utf-8"));
        }

        app.MapGet("/idrak/ps", (InferenceEngine engine) => Results.Text(Processes(engine).ToJsonString(), "application/json"));
        app.MapPost("/idrak/load", (HttpRequest request, InferenceEngine engine, CancellationToken token) => Control(request, engine, load: true, token));
        app.MapPost("/idrak/unload", (HttpRequest request, InferenceEngine engine, CancellationToken token) => Control(request, engine, load: false, token));
        app.MapPost("/idrak/stop", (IHostApplicationLifetime lifetime) =>
        {
            Print("stopping (asked through /idrak/stop)");
            _ = Task.Run(async () =>
            {
                await Task.Delay(100);                          // let this answer go out first
                lifetime.StopApplication();
            });
            return Results.Json(new { stopping = true });
        });
        return app;
    }

    // ------------------------------------------------------------------ models

    // The image limits of every chat endpoint (--max-images, --allow-image-urls; a download is held to the request size).
    private void Limits(ImageInputOptions images)
    {
        images.MaxImages = Settings.MaxImages;
        images.AllowUrls = Settings.AllowImageUrls;
        images.AllowPrivateUrls = Settings.AllowPrivateImageUrls;
        images.RefuseThroughProxy = Settings.RefuseProxiedImageUrls;
        images.MaxUrlBytes = Settings.MaxRequestBytes;
        images.UrlTimeout = ImageUrlTimeout;
    }

    // The document limits of every chat endpoint (--max-documents, --document-option; one is held to the request size).
    private void DocumentLimits(DocumentRequestOptions documents)
    {
        documents.MaxDocuments = Settings.MaxDocuments;
        documents.MaxBytes = Settings.MaxRequestBytes;
        documents.Input = DocumentInputs.Over(documents.Input, Settings.DocumentOptions);
    }

    private static string Most(int limit) => limit == 0 ? "any" : limit.ToString(CultureInfo.InvariantCulture);

    /// <summary>
    /// <c>idrak serve --mcp</c>: the models as MCP tools (generate, chat) with <paramref name="tools"/>, over the
    /// command's transport (<see cref="McpServeCommand.Serve"/>: stdio until the client disconnects, http until Ctrl+C);
    /// each model loads on its first call. Status lines go to the error output, since stdio's output carries the protocol.
    /// </summary>
    public int RunMcp(IReadOnlyList<ITool> tools)
    {
        _mcp = true;
        var engine = AddModels(InferenceEngine.Create().LoadOnFirstUse()).BuildAsync().GetAwaiter().GetResult();
        try
        {
            var registry = ToolRegistry.Create().Add(Idrak.Mcp.McpTools.ModelTools(engine, name => Find(name, anyName: false)?.EncoderDecoder is null ? null : TextDefaults()))
                .Add(tools).Build();
            return McpServeCommand.Serve(_context, registry);
        }
        finally
        {
            engine.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    // Every served model, loaded on its first request and unloaded after the keep-alive time: an encoder-decoder as the
    // engine's "seq2seq" kind (a text model: /v1/completions and MCP generate), every other as a chat model.
    private InferenceEngineBuilder AddModels(InferenceEngineBuilder engine)
    {
        foreach (var model in Served)
        {
            var served = model;
            if (served.EncoderDecoder is not null)
            {
                engine.Seq2SeqModel(served.Name, () => LoadSeq2Seq(served), b => b.KeepAlive(Settings.KeepAlive));
                continue;
            }

            engine.ChatModel(served.Name, () => Load(served), b =>
            {
                b = b.KeepAlive(Settings.KeepAlive);
                b = served.Template is null ? b : b.Template(served.Template);
                b = b.Sampling(RecommendedSampling(served));    // a request's values over the model's own over the API's defaults
                b = served.ReadsAudio ? b.Parts([ChatParts.Audio], generator => [Audio(served, generator)]) : b;
                return served.ReadsImages ? b.Images(generator => Images(served, generator)) : b;
            });
        }

        return engine;
    }

    // The served model's recommended sampling (its generation_config.json), said in --verbose; null when it has none.
    private SamplingSettings? RecommendedSampling(ServedModel model)
    {
        SamplingSettings? recommended;
        try
        {
            recommended = Directory.Exists(model.Folder) ? SamplingSettings.Read(model.Folder) : null;
        }
        catch (InvalidDataException e)
        {
            _context.Detail($"{model.Name}: its recommended sampling was not read ({e.Message})");
            return null;
        }

        if (recommended is not null)
        {
            _context.Detail($"{model.Name}: requests that give no sampling values take the model's: "
                + string.Join(", ", SamplingSettings.Resolve(new GenerationOptions(), null, recommended).FromModel.Select(s => $"{s.Name} {s.Value}")));
        }

        return recommended;
    }

    private TextGenerator Load(ServedModel model)
    {
        var device = _context.Device;
        long before = ComputeResources.GetMemoryUsage(device).InUse;
        var watch = Stopwatch.StartNew();
        var pretrained = ModelChoices.Load(_context, model.Choice with { Model = model.Path });
        var generator = pretrained.CreateGenerator(ModelChoices.CacheLayout(model.Choice, pretrained), model.Choice.Context);   // --kv, else the run's type
        _loaded.AddOrUpdate(generator, pretrained);
        _memory[model.Name] = Math.Max(0, ComputeResources.GetMemoryUsage(device).InUse - before);
        Print($"loaded {model.Name} in {watch.Elapsed.TotalSeconds:F1} s on {device}");
        return generator;
    }

    // An encoder-decoder's generator: the folder's model and tokenizer on the server's device, its cache in --kv's format.
    private Seq2SeqGenerator LoadSeq2Seq(ServedModel model)
    {
        var device = _context.Device;
        long before = ComputeResources.GetMemoryUsage(device).InUse;
        var watch = Stopwatch.StartNew();
        var loaded = PretrainedSeq2SeqModel.Load(model.Folder, new PretrainedEncoderOptions { Device = device, Share = model.Choice.Share });
        Seq2SeqGenerator generator;
        try
        {
            // Auto keeps the run's type: an encoder-decoder load computes in float32 (its weights take no element type choice yet).
            generator = loaded.CreateGenerator(cacheLayout: ModelChoices.CacheLayout(model.Choice, Idrak.Abstraction.ElementType.Float32));
        }
        catch
        {
            loaded.Dispose();
            throw;
        }

        _memory[model.Name] = Math.Max(0, ComputeResources.GetMemoryUsage(device).InUse - before);
        Print($"loaded {model.Name} ({model.EncoderDecoder}, an encoder-decoder) in {watch.Elapsed.TotalSeconds:F1} s on {device}");
        return generator;
    }

    // The options an encoder-decoder's request starts from: the wire format's (repeat_penalty 1) with --beams and --length-penalty.
    private GenerationOptions TextDefaults() => new() { RepeatPenalty = 1f, NumBeams = Settings.Beams, LengthPenalty = Settings.LengthPenalty };

    private string BeamText() => Settings.Beams > 1 ? $"{Settings.Beams} beams, length penalty {Settings.LengthPenalty.ToString(CultureInfo.InvariantCulture)}" : "sampled";

    // How a loaded copy reads images: the command line's (ModelImages: the encoder built on the first image, on the
    // model's device, with the model's preprocessing, grey with --grayscale or the alias's setting, EXIF orientation).
    private Idrak.Text.Generation.ChatImages Images(ServedModel model, TextGenerator generator)
    {
        var pretrained = _loaded.TryGetValue(generator, out var p) ? p : throw new InvalidOperationException($"{model.Name}: the loaded model is unknown.");
        var images = ImageInputs.For(pretrained, model.Choice.Transforms, model.Choice.VisionOptions, out string? reason)
            ?? throw new InvalidOperationException($"{model.Name} reads no images{(reason is null ? "" : $": {reason}")}.");
        return images.Images;
    }

    // How a loaded copy reads sounds: the command line's (AudioInputs: the model's audio part, with an adapter's trained tensors).
    private ISoftPartSource Audio(ServedModel model, TextGenerator generator)
    {
        var pretrained = _loaded.TryGetValue(generator, out var p) ? p : throw new InvalidOperationException($"{model.Name}: the loaded model is unknown.");
        return AudioInputs.For(pretrained, out string? reason) ?? throw new InvalidOperationException($"{model.Name} reads no sounds{(reason is null ? "" : $": {reason}")}.");
    }

    // The served model a request names; with anyName (client requests), any name selects the only model.
    private ServedModel? Find(string? name, bool anyName = true)
    {
        if (name is not null)
        {
            var exact = Served.FirstOrDefault(m => m.Name == name)
                ?? (name.EndsWith(":latest", StringComparison.Ordinal) ? Served.FirstOrDefault(m => m.Name == name[..^":latest".Length]) : null);
            if (exact is not null)
            {
                return exact;
            }
        }

        return anyName && Served.Count == 1 ? Served[0] : null;
    }

    // ------------------------------------------------------------------ middleware

    private async Task Log(HttpContext http, Func<Task> next)
    {
        var watch = Stopwatch.StartNew();
        string path = http.Request.Path;                    // before /api/chat is sent to its model's route
        string? alias = Alias(path);
        if (alias is not null)
        {
            http.Request.Path = alias;
        }

        await next();
        if (_context.Verbose)
        {
            Print($"{http.Request.Method} {path}{(alias is null ? "" : $" (as {alias})")} {http.Response.StatusCode} {watch.Elapsed.TotalMilliseconds:F0} ms");
        }
        else if (http.Response.StatusCode == StatusCodes.Status404NotFound && http.Request.Path.Value is { } asked && !asked.StartsWith(Internal, StringComparison.Ordinal))
        {
            // A client pointed at the wrong address is the usual cause; say which ones exist.
            string root = $"{http.Request.Scheme}://{http.Request.Host}";
            Print($"{http.Request.Method} {path}: 404; the chat API is POST {root}/api/chat, the OpenAI-style API {root}/v1 (POST /v1/chat/completions)");
        }
    }

    /// <summary>
    /// The served route a client meant when it appended its own route to one of ours (a client given
    /// <c>http://host:7317/api/chat</c> as its base posting to <c>.../api/chat/chat/completions</c>, or the full
    /// address of one API with another's path after it); null when <paramref name="path"/> is a route as it is, or none.
    /// </summary>
    internal static string? Alias(string path)
    {
        if (KnownRoutes.Contains(path))
        {
            return null;
        }

        foreach (var (suffix, route) in Suffixes)
        {
            if (path.EndsWith(suffix, StringComparison.Ordinal))
            {
                return route;
            }
        }

        return null;
    }

    private static readonly HashSet<string> KnownRoutes = new(StringComparer.Ordinal)
    {
        "/", "/ui", "/api/chat", "/api/tags", "/api/ps", "/api/version", "/v1/chat/completions", "/v1/chat/upload", "/v1/completions", "/v1/embeddings", "/v1/models",
    };

    // Longest first: "/chat/completions" before "/completions".
    private static readonly (string Suffix, string Route)[] Suffixes =
    [
        ("/chat/completions", "/v1/chat/completions"), ("/completions", "/v1/completions"), ("/embeddings", "/v1/embeddings"),
        ("/api/chat", "/api/chat"), ("/api/tags", "/api/tags"), ("/api/version", "/api/version"), ("/models", "/v1/models"),
    ];

    // The host as a URL takes it: the wildcards as Kestrel reads them, an IPv6 address in brackets.
    internal static string ListenHost(string host) => host switch
    {
        "0.0.0.0" or "*" => "0.0.0.0",
        "::" => "[::]",
        _ when host.Contains(':') && !host.StartsWith('[') => $"[{host}]",
        _ => host,
    };

    // The control endpoints: every /idrak/ route but the models' own (Internal), which /api/chat is sent to.
    private static bool IsControl(string path) => path.StartsWith("/idrak/", StringComparison.Ordinal) && !path.StartsWith(Internal + "/", StringComparison.Ordinal);

    // The routes whose body is JSON (the upload is a form; its endpoint answers another type with 415 itself).
    private static bool TakesJson(string path) => path is "/api/chat" or "/v1/chat/completions" or "/v1/completions" or "/v1/embeddings" || IsControl(path)
        || path.StartsWith(Internal + "/", StringComparison.Ordinal);

    /// <summary>
    /// The doors a browser page could open: a request that changes state (any method but GET, HEAD, OPTIONS and TRACE) to a
    /// control endpoint from a page whose origin is not allowed (<see cref="ControlRefusal"/>) is a 403, and one to a JSON
    /// route whose body is not declared JSON is a 415 (unless <see cref="ServeSettings.AnyContentType"/>): CORS governs only
    /// what a page may read, and a simple cross-site POST (a form, text/plain) reaches the server without asking.
    /// </summary>
    private async Task Guard(HttpContext http, Func<Task> next)
    {
        var request = http.Request;
        string path = request.Path.Value ?? "";
        if (HttpMethods.IsGet(request.Method) || HttpMethods.IsHead(request.Method) || HttpMethods.IsOptions(request.Method) || HttpMethods.IsTrace(request.Method))
        {
            await next();
            return;
        }

        if (IsControl(path) && ControlRefusal(request, path, http.Connection.LocalPort) is { } refused)
        {
            Print($"{request.Method} {path}: 403, {refused}");
            http.Response.StatusCode = StatusCodes.Status403Forbidden;
            await http.Response.WriteAsJsonAsync(new { error = refused });
            return;
        }

        bool hasBody = request.ContentLength is > 0 || request.ContentType is not null || request.Headers.TransferEncoding.Count > 0;
        if (!Settings.AnyContentType && hasBody && TakesJson(path) && !request.HasJsonContentType())
        {
            string reason = $"{path} reads a JSON body: send it with Content-Type: application/json (curl -H \"Content-Type: application/json\"), "
                + $"not {(request.ContentType is { Length: > 0 } type ? $"'{type}'" : "none")}. A server that reads any type: idrak serve --any-content-type ({AnyContentTypeVariable}=1).";
            http.Response.StatusCode = StatusCodes.Status415UnsupportedMediaType;
            await (path.StartsWith("/v1/", StringComparison.Ordinal)
                ? http.Response.WriteAsJsonAsync(new { error = new { message = reason, type = "invalid_request_error", code = "unsupported_media_type" } })
                : http.Response.WriteAsJsonAsync(new { error = reason }));
            return;
        }

        await next();
    }

    /// <summary>
    /// Why a browser page may not call the control endpoint <paramref name="path"/>, or null when it may: a request with
    /// no <c>Origin</c> (the command-line client, scripts) may, unless its <c>Sec-Fetch-Site</c> says a page of another
    /// site sent it; one with an <c>Origin</c> may when that origin is the server's own page (a loopback address, or the
    /// host it listens on, at its port), one <see cref="ServeSettings.Cors"/> names (not <c>*</c>) or one
    /// <see cref="ServeSettings.ControlOrigins"/> allows.
    /// </summary>
    internal string? ControlRefusal(HttpRequest request, string path, int port)
    {
        string origin = request.Headers.Origin.ToString();
        if (origin.Length == 0)
        {
            string site = request.Headers["Sec-Fetch-Site"].ToString();
            return site is "cross-site" or "same-site"
                ? $"{path} controls the server: a browser page of another site (Sec-Fetch-Site: {site}) may not call it; the command-line client and scripts may."
                : null;
        }

        if (Settings.ControlOrigins.Contains("*"))
        {
            return null;
        }

        if (NormalizeOrigin(origin) is { } normalized)
        {
            if (_allowedOrigins.Value.Contains(normalized))
            {
                return null;
            }

            var uri = new Uri(normalized);
            string listened = Settings.Host.Trim('[', ']');
            if (uri.Scheme == Uri.UriSchemeHttp && uri.Port == port && (uri.IsLoopback || (!IsWildcard(Settings.Host) && uri.Host.Equals(listened, StringComparison.OrdinalIgnoreCase))))
            {
                return null;                                    // the server's own page
            }
        }

        return $"{path} controls the server: a browser page from {origin} may not call it. Allow that origin with --control-origins {origin} "
            + $"({ControlOriginsVariable}); the command-line client and scripts send no Origin and may.";
    }

    private static bool IsWildcard(string host) => host is "0.0.0.0" or "*" or "+" or "::" or "[::]";

    private async Task Authorize(HttpContext http, Func<Task> next)
    {
        string path = http.Request.Path.Value ?? "";
        if (!Settings.NeedsKey || HttpMethods.IsOptions(http.Request.Method) || path is "/" or "/ui")
        {
            await next();
            return;
        }

        string given = http.Request.Headers.Authorization.ToString() is { } auth && auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)
            ? auth["Bearer ".Length..].Trim() : http.Request.Headers["X-API-Key"].ToString();
        // An empty key given never matches (nor does an empty --api-key, which ReadSettings refuses at startup).
        bool valid = given.Length > 0 && ((Settings.ApiKey is { Length: > 0 } key && System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(
            System.Text.Encoding.UTF8.GetBytes(given), System.Text.Encoding.UTF8.GetBytes(key))) || ServerKeys.Matches(given, Settings.KeyHashes));
        if (!valid)
        {
            http.Response.StatusCode = StatusCodes.Status401Unauthorized;
            await http.Response.WriteAsJsonAsync(new { error = "A valid API key is required (Authorization: Bearer KEY)." });
            return;
        }

        await next();
    }

    // Model requests: waits for a free slot (--max-concurrency), sends /api/chat to the chat API of the model named in
    // the body, records when each model was last used and writes the request log line (--log-requests).
    private async Task Dispatch(HttpContext http, Func<Task> next, SemaphoreSlim? gate)
    {
        string path = http.Request.Path.Value ?? "";
        if (!HttpMethods.IsPost(http.Request.Method) || !ModelRoutes.Contains(path))
        {
            await next();
            return;
        }

        var started = DateTimeOffset.UtcNow;
        var watch = Stopwatch.StartNew();
        string body;
        string? asked = null;
        try
        {
            if (http.Request.HasFormContentType)
            {
                // An upload: the form is read once here (the endpoint reads the same one); the log gets its fields, not its files.
                var form = await http.Request.ReadFormAsync(http.RequestAborted);
                asked = form["model"].FirstOrDefault();
                var fields = new JsonObject();
                foreach (var (key, value) in form)
                {
                    fields[key] = value.ToString();
                }

                fields["files"] = new JsonArray([.. form.Files.Select(f => (JsonNode)new JsonObject { ["field"] = f.Name, ["name"] = f.FileName, ["bytes"] = f.Length })]);
                body = fields.ToJsonString();
            }
            else
            {
                http.Request.EnableBuffering();
                (asked, body) = await ReadBody(http.Request.Body, Settings.LogContent, http.RequestAborted);
                http.Request.Body.Position = 0;
            }
        }
        catch (Exception e) when (e is BadHttpRequestException { StatusCode: StatusCodes.Status413PayloadTooLarge }
                                  || e is InvalidDataException && e.Message.Contains("limit", StringComparison.OrdinalIgnoreCase))
        {
            // Larger than --max-request-mb (Kestrel's body limit, or the form's).
            http.Response.StatusCode = StatusCodes.Status413PayloadTooLarge;
            await http.Response.WriteAsJsonAsync(new
            {
                error = new
                {
                    message = $"The request is larger than this server takes ({Settings.MaxRequestBytes / (1024 * 1024)} MB; idrak serve --max-request-mb N).",
                    type = "request_too_large", code = "request_too_large",
                },
            });
            return;
        }
        catch (Exception e) when (e is InvalidDataException or IOException && http.Request.HasFormContentType)
        {
            body = "";                                          // a malformed form: the endpoint answers it with 400
        }

        var served = Find(asked);
        if (served?.EncoderDecoder is { } architecture && path is "/api/chat" or "/v1/chat/completions" or "/v1/chat/upload")
        {
            // An encoder-decoder answers prompts, not conversations: no chat template, tools or reasoning.
            string reason = $"'{served.Name}' is an encoder-decoder ({architecture}): it answers prompts on POST /v1/completions and the MCP tool generate, "
                + "not conversations (no chat template, tools or reasoning).";
            http.Response.StatusCode = StatusCodes.Status400BadRequest;
            await (path == "/api/chat"
                ? http.Response.WriteAsJsonAsync(new { error = reason })
                : http.Response.WriteAsJsonAsync(new { error = new { message = reason, type = "invalid_request_error", code = "unsupported_model" } }));
            return;
        }

        if (path == "/api/chat")
        {
            if (served is null)
            {
                http.Response.StatusCode = StatusCodes.Status404NotFound;
                await http.Response.WriteAsJsonAsync(new { error = $"model '{asked}' not found; served: {string.Join(", ", Served.Select(m => m.Name))}" });
                return;
            }

            http.Request.Path = $"{Internal}/{IndexOf(served)}/api/chat";
        }

        // The last part of the answer is kept to read its token counts (the usage, or the final line's counts).
        var tail = _requestLog is null ? null : new TailStream(http.Response.Body);
        if (tail is not null)
        {
            http.Response.Body = tail;
        }

        if (gate is not null)
        {
            await gate.WaitAsync(http.RequestAborted);
        }

        try
        {
            await next();
        }
        finally
        {
            gate?.Release();
            if (served is not null)
            {
                _lastUsed[served.Name] = DateTimeOffset.UtcNow;
                _requests.AddOrUpdate(served.Name, 1, (_, n) => n + 1);
            }

            if (tail is not null)
            {
                http.Response.Body = tail.Inner;
                WriteLogLine(http, path, served?.Name ?? asked, body, tail, started, watch.Elapsed);
            }
        }
    }

    // The body of a JSON request, read as bytes into a pooled buffer: the "model" it names, and its text only when the
    // request log keeps the bodies (--log-content). Async shell: only reads and buffer moves.
    private static async Task<(string? Model, string Body)> ReadBody(Stream body, bool keepText, CancellationToken token)
    {
        byte[] buffer = ArrayPool<byte>.Shared.Rent(16 * 1024);
        int filled = 0;
        try
        {
            while (true)
            {
                if (filled == buffer.Length)
                {
                    byte[] bigger = ArrayPool<byte>.Shared.Rent(buffer.Length * 2);
                    buffer.AsSpan(0, filled).CopyTo(bigger);
                    ArrayPool<byte>.Shared.Return(buffer);
                    buffer = bigger;
                }

                int read = await body.ReadAsync(buffer.AsMemory(filled), token);
                if (read == 0)
                {
                    break;
                }

                filled += read;
            }

            return InspectBody(buffer, filled, keepText);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // Sync core: the top-level "model" string of a JSON object (the last one, as JsonElement.TryGetProperty finds it),
    // or null for any other body, bad JSON included (the endpoint answers it with 400). A body with a byte-order mark,
    // or with bytes that are not UTF-8, is read as text first, as a StreamReader decodes it, so every body names the
    // same model it did when every body was read as text.
    internal static (string? Model, string Body) InspectBody(byte[] buffer, int count, bool keepText)
    {
        var bytes = buffer.AsSpan(0, count);
        if (bytes.StartsWith(Utf8Bom) || bytes.StartsWith(Utf16BigEndianBom) || bytes.StartsWith(Utf16LittleEndianBom) || !System.Text.Unicode.Utf8.IsValid(bytes))
        {
            string text = new StreamReader(new MemoryStream(buffer, 0, count, writable: false)).ReadToEnd();
            return (ModelOf(text), keepText ? text : "");
        }

        string? model = null;
        try
        {
            var reader = new Utf8JsonReader(bytes);
            while (reader.Read())
            {
                if (reader.CurrentDepth == 1 && reader.TokenType == JsonTokenType.PropertyName && reader.ValueTextEquals(ModelProperty))
                {
                    reader.Read();
                    model = reader.TokenType == JsonTokenType.String ? reader.GetString() : null;
                }
            }
        }
        catch (JsonException)
        {
            model = null;
        }

        return (model, keepText ? System.Text.Encoding.UTF8.GetString(bytes) : "");
    }

    private static ReadOnlySpan<byte> Utf8Bom => [0xEF, 0xBB, 0xBF];

    private static ReadOnlySpan<byte> Utf16BigEndianBom => [0xFE, 0xFF];

    private static ReadOnlySpan<byte> Utf16LittleEndianBom => [0xFF, 0xFE];

    private static ReadOnlySpan<byte> ModelProperty => "model"u8;

    // The "model" of a JSON body given as text (InspectBody's decoded path).
    private static string? ModelOf(string body)
    {
        try
        {
            using var document = JsonDocument.Parse(body);
            return document.RootElement.ValueKind == JsonValueKind.Object && document.RootElement.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.String
                ? model.GetString() : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private void WriteLogLine(HttpContext http, string path, string? model, string body, TailStream tail, DateTimeOffset started, TimeSpan elapsed)
    {
        var (prompt, generated) = TailStream.Tokens(tail.Text);
        double seconds = elapsed.TotalSeconds;
        var line = new JsonObject
        {
            ["time"] = started.ToString("O", CultureInfo.InvariantCulture),
            ["method"] = http.Request.Method,
            ["path"] = path,
            ["model"] = model,
            ["status"] = http.Response.StatusCode,
            ["ms"] = Math.Round(seconds * 1000, 1),
            ["prompt_tokens"] = prompt,
            ["completion_tokens"] = generated,
            ["tokens_per_second"] = generated is > 0 && seconds > 0 ? Math.Round(generated.Value / seconds, 2) : null,
        };
        if (Settings.LogContent)
        {
            line["request"] = ServerClient.TryParse(body) ?? JsonValue.Create(body);
        }

        lock (_requestLog!)
        {
            _requestLog.WriteLine(line.ToJsonString());
            _requestLog.Flush();
        }
    }

    private int IndexOf(ServedModel model)
    {
        for (int i = 0; i < Served.Count; i++)
        {
            if (ReferenceEquals(Served[i], model))
            {
                return i;
            }
        }

        return -1;
    }

    // ------------------------------------------------------------------ chat API: tags and ps over every model

    private IResult Tags()
    {
        var models = new JsonArray();
        foreach (var m in Served)
        {
            var written = File.Exists(m.Path) ? File.GetLastWriteTimeUtc(m.Path) : Directory.Exists(m.Path) ? Directory.GetLastWriteTimeUtc(m.Path) : DateTime.UtcNow;
            models.Add(new JsonObject
            {
                ["name"] = m.Name,
                ["model"] = m.Name,
                ["modified_at"] = new DateTimeOffset(written, TimeSpan.Zero).ToString("O", CultureInfo.InvariantCulture),
                ["size"] = SizeOnDisk(m.Path),
                ["details"] = new JsonObject
                {
                    ["format"] = m.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? "gguf" : "safetensors",
                    ["family"] = (string?)m.Config?["model_type"] ?? "",
                    ["parameter_size"] = "",
                    ["context_length"] = (int?)m.Config?["max_position_embeddings"] ?? 0,
                },
            });
        }

        return Results.Text(new JsonObject { ["models"] = models }.ToJsonString(), "application/json");
    }

    private IResult Ps(InferenceEngine engine)
    {
        var models = new JsonArray();
        foreach (var (model, status, description) in Loaded(engine))
        {
            long memory = _memory.GetValueOrDefault(model.Name);
            models.Add(new JsonObject
            {
                ["name"] = model.Name,
                ["model"] = model.Name,
                ["size"] = memory,
                ["expires_at"] = status.ExpiresAt?.ToString("O", CultureInfo.InvariantCulture),
                ["size_vram"] = description?.Device.IsGpu == true ? memory : 0,
                ["context_length"] = description?.ContextLength ?? 0,
            });
        }

        return Results.Text(new JsonObject { ["models"] = models }.ToJsonString(), "application/json");
    }

    private IEnumerable<(ServedModel Model, ModelStatus Status, ModelDescription? Description)> Loaded(InferenceEngine engine)
    {
        foreach (var model in Served)
        {
            var status = engine.Models.First(s => s.Name == model.Name);
            if (status.Loaded)
            {
                yield return (model, status, Describe(engine, model.Name));
            }
        }
    }

    private static ModelDescription? Describe(InferenceEngine engine, string name)
    {
        try
        {
            var task = engine.DescribeAsync(name);
            return task.IsCompleted ? task.GetAwaiter().GetResult() : null;          // only a loaded model's description, never a load
        }
        catch (InvalidOperationException)
        {
            return null;
        }
    }

    // ------------------------------------------------------------------ control endpoints

    // The served model's part of the device now, or null (not loaded, on the CPU).
    private ModelShareState? ShareOf(string name) => DeviceShares.On(_context.Device).FirstOrDefault(s => s.Name == name);

    private static JsonObject? Share(ModelShareState? share) => share is null ? null : new JsonObject
    {
        ["activity"] = share.Activity.ToString().ToLowerInvariant(),
        ["priority"] = share.Priority,
        ["away_bytes"] = share.AwayBytes,
        ["host_bytes"] = share.HostBytes,
        ["expected_bytes"] = share.ExpectedBytes,
        ["given_bytes"] = share.GivenBytes,
        ["taken_bytes"] = share.TakenBytes,
        ["waited_seconds"] = Math.Round(share.Waited.TotalSeconds, 3),
    };

    private JsonObject Processes(InferenceEngine engine)
    {
        var models = new JsonArray();
        foreach (var model in Served)
        {
            var status = engine.Models.First(s => s.Name == model.Name);
            var description = status.Loaded ? Describe(engine, model.Name) : null;
            var share = status.Loaded ? ShareOf(model.Name) : null;
            models.Add(new JsonObject
            {
                ["name"] = model.Name,
                ["kind"] = model.Kind,
                ["source"] = model.Source,
                ["loaded"] = status.Loaded,
                ["device"] = description?.Device.ToString() ?? _context.Device.ToString(),
                ["parameters"] = description?.Parameters,
                ["memory_bytes"] = share?.DeviceBytes ?? (status.Loaded ? _memory.GetValueOrDefault(model.Name) : 0),
                ["share"] = Share(share),
                ["context_length"] = description?.ContextLength,
                ["running"] = status.Running,
                ["queued"] = status.Queued,
                ["expires_at"] = status.ExpiresAt?.ToString("O", CultureInfo.InvariantCulture),
                ["last_used"] = _lastUsed.TryGetValue(model.Name, out var used) ? used.ToString("O", CultureInfo.InvariantCulture) : null,
                ["requests"] = _requests.GetValueOrDefault(model.Name),
            });
        }

        var devices = new JsonArray();
        foreach (var device in new[] { _context.Device })
        {
            var memory = ComputeResources.GetMemoryUsage(device);
            devices.Add(new JsonObject { ["device"] = device.ToString(), ["memory_in_use"] = memory.InUse, ["memory_limit"] = memory.Limit, ["sharing"] = SharingPolicies.NameFor(device) });
        }

        return new JsonObject { ["models"] = models, ["devices"] = devices, ["keep_alive"] = Settings.KeepAliveText };
    }

    private async Task<IResult> Control(HttpRequest request, InferenceEngine engine, bool load, CancellationToken token)
    {
        string? asked;
        try
        {
            asked = (string?)(await JsonNode.ParseAsync(request.Body, cancellationToken: token))?["model"];
        }
        catch (JsonException e)
        {
            return Results.Json(new { error = e.Message }, statusCode: StatusCodes.Status400BadRequest);
        }

        var model = asked is null ? null : Find(asked, anyName: false);
        if (model is null)
        {
            return Results.Json(new { error = $"model '{asked}' not found; served: {string.Join(", ", Served.Select(m => m.Name))}" }, statusCode: StatusCodes.Status404NotFound);
        }

        var watch = Stopwatch.StartNew();
        if (load)
        {
            await engine.LoadAsync(model.Name, token);
            _lastUsed[model.Name] = DateTimeOffset.UtcNow;
        }
        else
        {
            await engine.UnloadAsync(model.Name);
            _memory.TryRemove(model.Name, out _);
            Print($"unloaded {model.Name}");
        }

        return Results.Json(new { model = model.Name, loaded = load, seconds = Math.Round(watch.Elapsed.TotalSeconds, 2) });
    }

    // ------------------------------------------------------------------ metrics

    // The plain text exposition format monitoring tools scrape: HELP and TYPE lines, then one sample per line.
    private string Metrics(InferenceEngine engine)
    {
        var text = new System.Text.StringBuilder();
        void Family(string name, string type, string help, IEnumerable<(string Labels, double Value)> samples)
        {
            text.Append("# HELP ").Append(name).Append(' ').Append(help).Append('\n');
            text.Append("# TYPE ").Append(name).Append(' ').Append(type).Append('\n');
            foreach (var (labels, value) in samples)
            {
                text.Append(name).Append(labels).Append(' ').Append(value.ToString("R", CultureInfo.InvariantCulture)).Append('\n');
            }
        }

        static string Label(string key, string value) => $"{{{key}=\"{value.Replace("\\", "\\\\").Replace("\"", "\\\"")}\"}}";
        var rows = Served.Select(m => (Name: Label("model", m.Name), Model: m, Stats: engine.Stats(m.Name), Status: engine.Models.First(s => s.Name == m.Name))).ToList();
        Family("idrak_requests_total", "counter", "Requests answered by each model.", rows.Select(r => (r.Name, (double)r.Stats.Requests)));
        Family("idrak_requests_rejected_total", "counter", "Requests rejected because the queue was full.", rows.Select(r => (r.Name, (double)r.Stats.Rejected)));
        Family("idrak_requests_failed_total", "counter", "Requests that failed.", rows.Select(r => (r.Name, (double)r.Stats.Failed)));
        Family("idrak_generated_tokens_total", "counter", "Tokens generated by each model.", rows.Select(r => (r.Name, (double)r.Stats.Rows)));
        Family("idrak_tokens_per_second", "gauge", "Tokens generated per second of model time.", rows.Select(r => (r.Name, r.Stats.RowsPerSecond)));
        Family("idrak_request_latency_seconds", "gauge", "Mean time of the last 1,024 requests, queue wait included.", rows.Select(r => (r.Name, r.Stats.AverageLatency.TotalSeconds)));
        Family("idrak_request_latency_p95_seconds", "gauge", "95th percentile of the same.", rows.Select(r => (r.Name, r.Stats.P95Latency.TotalSeconds)));
        Family("idrak_queue_wait_seconds", "gauge", "Mean time the last 1,024 requests waited for the model.", rows.Select(r => (r.Name, r.Stats.AverageQueueWait.TotalSeconds)));
        Family("idrak_requests_running", "gauge", "Requests generating now.", rows.Select(r => (r.Name, (double)r.Status.Running)));
        Family("idrak_requests_queued", "gauge", "Requests waiting for the model.", rows.Select(r => (r.Name, (double)r.Status.Queued)));
        Family("idrak_model_loaded", "gauge", "1 when the model is loaded.", rows.Select(r => (r.Name, r.Status.Loaded ? 1.0 : 0.0)));
        Family("idrak_model_memory_bytes", "gauge", "Device memory the model took when it loaded.",
            rows.Select(r => (r.Name, r.Status.Loaded ? (double)_memory.GetValueOrDefault(r.Model.Name) : 0)));
        Family("idrak_model_memory_away_bytes", "gauge", "Memory the model gave to others on the device, its values in system memory until its next request.",
            rows.Select(r => (r.Name, r.Status.Loaded ? (double)(ShareOf(r.Model.Name)?.AwayBytes ?? 0) : 0)));
        var memory = ComputeResources.GetMemoryUsage(_context.Device);
        string device = Label("device", _context.Device.ToString());
        Family("idrak_device_memory_in_use_bytes", "gauge", "Memory in use on the serving device.", [(device, memory.InUse)]);
        Family("idrak_device_memory_cached_bytes", "gauge", "Memory cached for reuse on the serving device.", [(device, memory.Cached)]);
        return text.ToString();
    }


    // ------------------------------------------------------------------ helpers

    private static string Version => typeof(InferenceEngine).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "0.0.0";

    private static long SizeOnDisk(string path) =>
        File.Exists(path) ? new FileInfo(path).Length
        : Directory.Exists(path) ? Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories).Sum(f => new FileInfo(f).Length) : 0;

    // A line from a request thread, whole (not with --quiet or --json).
    private void Print(string line)
    {
        lock (_print)
        {
            if (_mcp)
            {
                _context.Error(line);                           // the output carries the protocol
                return;
            }

            _context.Write(line);
            _context.Output.Flush();
        }
    }
}
