// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.AspNetCore;
using Idrak.Cli;
using Idrak.Inference;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Generation;
using Idrak.Text.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

// Documents in chat over HTTP: /v1/chat/completions with file parts and data URLs, the multipart /v1/chat/upload and
// /api/chat's images and document parts, streamed and not, with document_options, what was given of each document in the
// answer, and the limits: how many, how large (known before the base64 is decoded), pages, characters, pixels, time and
// the model's context window. In-process with a model that measures and keeps its requests, with the tiny Gemma 3 of the
// reference, and through `idrak serve`.
internal abstract partial class DesktopTests
{
    internal static readonly (string Name, Action<Device> Run)[] ServeDocumentGroup =
    [
        ("serve documents: /v1/chat/completions takes a file part, an image_url data URL and document parts, streamed and not: the pages reach the model in their place, document_options (the request's and the part's) choose them, the answer says what was given; /v1/chat/upload the same", d => { CpuOnly(d); ServeDocumentShapes(); }),
        ("serve documents: refused: too many, too large (413, before decoding), damaged, encrypted, pages it does not have, past the pages, the characters and the context window (saying how many fit), settings that are wrong or raise a limit, a file_id, a text model and a scan; none reaches the model", d => { CpuOnly(d); ServeDocumentRefusals(); }),
        ("serve documents: the tiny Gemma 3 in the engine answers /api/chat and /v1 with a document as it answers its pages' text and pictures sent by hand; the tokens counted are the prompt's; num_ctx held to", ServeDocumentEngine),
        ("serve documents: idrak serve announces them, answers a file part, --max-documents and --document-option hold for every request, wrong ones refused at startup", CliServeDocuments),
    ];

    private static string FilePart(byte[] file, string name = "report.pdf", string extra = "") =>
        $$"""{"type":"file","file":{"filename":"{{name}}","file_data":"data:application/pdf;base64,{{Convert.ToBase64String(file)}}"}{{extra}}}""";

    private static string DocumentBody(string parts, string model = "reader", bool stream = false, string extra = "") =>
        $$"""{"model":"{{model}}","messages":[{"role":"user","content":[{{parts}},{"type":"text","text":"What does it say?"}]}],"max_tokens":20,"stream":{{(stream ? "true" : "false")}}{{extra}}}""";

    // Three pages of text.
    private static byte[] ReportDocument(int pages = 3) => DocumentBytes(builder =>
    {
        for (int i = 1; i <= pages; i++)
        {
            DocumentText(builder.AddPage(300, 400), $"This is page {i} of the report.", 30, 60);
        }
    });

    private static void WithDocumentServer(MeasuredChat reader, MeasuredChat words, Action<HttpClient> run)
    {
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        var app = builder.Build();
        app.MapCompletionsApi("/v1", o => o.ChatModel("reader", reader).ChatModel("words", words).Documents(d =>
        {
            d.MaxDocuments = 2;
            d.MaxBytes = 100_000;
            d.Input = d.Input with { MaxPages = 6, MaxCharacters = 5000, MaxSeconds = 30, Draw = d.Input.Draw with { Dpi = 36 } };
        }));
        app.StartAsync().GetAwaiter().GetResult();
        try
        {
            using var http = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()), Timeout = TimeSpan.FromMinutes(2) };
            run(http);
        }
        finally
        {
            app.StopAsync().GetAwaiter().GetResult();
            ((IAsyncDisposable)app).DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    private static (HttpStatusCode Status, string Text) PostJson(HttpClient http, string path, string body)
    {
        using var response = http.PostAsync(path, new StringContent(body, Encoding.UTF8, "application/json")).Result;
        return (response.StatusCode, response.Content.ReadAsStringAsync().Result);
    }

    private static void ServeDocumentShapes()
    {
        MeasuredChat reader = new(4096), words = new(4096, pictures: false);
        byte[] report = ReportDocument();
        WithDocumentServer(reader, words, http =>
        {
            JsonNode Answer(string body, string what)
            {
                var (status, text) = PostJson(http, "/v1/chat/completions", body);
                Check(status == HttpStatusCode.OK, $"{what}: {(int)status} {text}");
                return JsonNode.Parse(text)!;
            }

            string Texts() => string.Concat(reader.Requests[^1].Messages[^1].Parts.OfType<ChatText>().Select(t => t.Text));

            // A file part: every page in its place, before the question; the answer says what was given.
            var answer = Answer(DocumentBody(FilePart(report)), "a file part");
            var given = answer["documents"]![0]!;
            Check((string?)answer["choices"]![0]!["message"]!["content"] == "ok" && (string?)given["name"] == "report.pdf" && (string?)given["text_pages"] == "1-3" && (int)given["pages"]! == 3
                  && (int)given["tokens"]! > 0 && answer["documents"]!.AsArray().Count == 1, $"the answer names the pages given: {answer}");
            Check(Texts().StartsWith("[report.pdf, page 1 of 3]\nThis is page 1 of the report.\n\n[report.pdf, page 2 of 3]", StringComparison.Ordinal) && Texts().EndsWith("What does it say?", StringComparison.Ordinal), $"what the model read: {Texts()}");
            Check((int)answer["usage"]!["prompt_tokens"]! == reader.Tokens(reader.Requests[^1]), "the usage counts the pages");

            // The pages asked for by the request, and by the part over it; base64 without a data URL; a name with a folder.
            answer = Answer(DocumentBody(FilePart(report), extra: ""","document_options":{"pages":"2-3","heading":"none"}"""), "document_options");
            Check((string?)answer["documents"]![0]!["text_pages"] == "2-3" && Texts().StartsWith("This is page 2", StringComparison.Ordinal), Texts());
            answer = Answer(DocumentBody(FilePart(report, "C:\\\\work\\\\deep/report.pdf", ""","document_options":{"pages":"3"}""").Replace("data:application/pdf;base64,", "", StringComparison.Ordinal), extra: ""","document_options":{"pages":"1","as":"text"}"""), "the part's document_options");
            Check((string?)answer["documents"]![0]!["text_pages"] == "3" && (string?)answer["documents"]![0]!["name"] == "report.pdf", $"{answer["documents"]}");

            // Pictures: as asked, and for a page without text; grey when the request asks for grey.
            Answer(DocumentBody(FilePart(report), extra: ""","document_options":{"as":"images","pages":"1-2","dpi":72}"""), "as images");
            var pictures = reader.Requests[^1].Messages[^1].Parts.OfType<ChatImage>().ToList();
            Check(pictures.Count == 2 && ImageCodecs.Decode(pictures[0].Data.Span.ToArray()) is { Width: 300, Height: 400, Channels: 3 }, $"{pictures.Count} pictures");
            answer = Answer(DocumentBody(FilePart(MixedDocument(), "mixed.pdf"), extra: ""","grayscale":true"""), "a mixed document");
            Check((string?)answer["documents"]![0]!["image_pages"] == "2-3" && (string?)answer["documents"]![0]!["left_out"] == "4" && ImageCodecs.Decode(reader.Requests[^1].Messages[^1].Parts.OfType<ChatImage>().First().Data.Span.ToArray()).Channels == 1, $"{answer["documents"]}");

            // Where an image goes: a document's data URL; a document part as the library writes it; both kinds of image still work.
            answer = Answer(DocumentBody(DataUrlPart("data:application/pdf;base64," + Convert.ToBase64String(report))), "an image_url data URL");
            Check((string?)answer["documents"]![0]!["text_pages"] == "1-3", $"{answer}");
            answer = Answer(DocumentBody(ChatParts.ToJson(ChatDocument.FromBytes(report, "part.pdf") with { Settings = [KeyValuePair.Create("pages", "2")] }).ToJsonString()), "a document part");
            Check((string?)answer["documents"]![0]!["name"] == "part.pdf" && (string?)answer["documents"]![0]!["text_pages"] == "2", $"{answer}");
            answer = Answer(DocumentBody(DataUrlPart(ChatImage.FromFile(TestData("vlm/image.png")).ToDataUrl())), "an image");
            Check(answer["documents"] is null && reader.Requests[^1].Messages[^1].Parts[0] is ChatImage, "an image is an image, and nothing is said of documents");

            // Two documents, streamed: said once, on the first event.
            var (status, sse) = PostJson(http, "/v1/chat/completions", DocumentBody(FilePart(report, "a.pdf") + "," + FilePart(ReportDocument(1), "b.pdf"), stream: true));
            Check(status == HttpStatusCode.OK && StreamedText(sse, "streamed") == "ok", $"streamed: {sse}");
            var events = sse.Split("\n\n", StringSplitOptions.RemoveEmptyEntries)[..^1].Select(e => JsonNode.Parse(e["data: ".Length..])!).ToList();
            Check(events[0]["documents"]!.AsArray().Select(d => (string?)d!["name"]).SequenceEqual(["a.pdf", "b.pdf"]) && events.Skip(1).All(e => e["documents"] is null), $"the documents on the first event alone: {sse}");

            // A text model takes the text of a document.
            answer = Answer(DocumentBody(FilePart(report), "words"), "a text model");
            Check((string?)answer["documents"]![0]!["text_pages"] == "1-3" && words.Requests.Count == 1, $"{answer}");

            // The upload: a document under any file field, by its bytes, with images beside it.
            MultipartFormDataContent Form(params (string Field, string Name, byte[] Bytes)[] files)
            {
                var form = new MultipartFormDataContent { { new StringContent("What does it say?"), "prompt" }, { new StringContent("reader"), "model" } };
                foreach (var (field, name, bytes) in files)
                {
                    form.Add(new ByteArrayContent(bytes) { Headers = { ContentType = new MediaTypeHeaderValue("application/octet-stream") } }, field, name);
                }

                return form;
            }

            foreach (string field in new[] { "file", "image", "files", "document" })
            {
                using var upload = http.PostAsync("/v1/chat/upload", Form((field, "report.pdf", report))).Result;
                string uploaded = upload.Content.ReadAsStringAsync().Result;
                Check(upload.StatusCode == HttpStatusCode.OK && (string?)JsonNode.Parse(uploaded)!["documents"]![0]!["text_pages"] == "1-3" && (string?)JsonNode.Parse(uploaded)!["documents"]![0]!["name"] == "report.pdf", $"an upload as '{field}': {uploaded}");
            }

            var mixed = Form(("image", "image.png", File.ReadAllBytes(TestData("vlm/image.png"))), ("file", "report.pdf", report));
            mixed.Add(new StringContent("""{"pages":"3"}"""), "document_options");
            using var both = http.PostAsync("/v1/chat/upload", mixed).Result;
            string bothText = both.Content.ReadAsStringAsync().Result;
            Check(both.StatusCode == HttpStatusCode.OK && reader.Requests[^1].Messages[^1].Parts[0] is ChatImage && Texts().StartsWith("[report.pdf, page 3 of 3]", StringComparison.Ordinal), $"an image and a document uploaded: {bothText}");
        });
    }

    private static void ServeDocumentRefusals()
    {
        MeasuredChat reader = new(200), words = new(200, pictures: false);
        byte[] report = ReportDocument();
        WithDocumentServer(reader, words, http =>
        {
            void Refused(string body, HttpStatusCode status, string? code, string says, string what)
            {
                int before = reader.Requests.Count + words.Requests.Count;
                var (got, text) = PostJson(http, "/v1/chat/completions", body);
                var error = JsonNode.Parse(text)!["error"];
                Check(got == status && (string?)error?["code"] == code && ((string?)error?["message"] ?? "").Contains(says, StringComparison.Ordinal), $"{what}: {(int)got} {text}, expected {(int)status} {code} '{says}'");
                Check(reader.Requests.Count + words.Requests.Count == before, $"{what}: nothing reached the model");
            }

            const HttpStatusCode Bad = HttpStatusCode.BadRequest;
            string three = string.Join(",", Enumerable.Range(0, 3).Select(_ => FilePart(report)));
            Refused(DocumentBody(three), Bad, "document_over_limit", "A request may hold 2 documents at most", "three documents");
            // Three in three shapes, and counted before any is decoded: the third is no base64 at all.
            Refused(DocumentBody(FilePart(report) + "," + DataUrlPart("data:application/pdf;base64," + Convert.ToBase64String(report)) + "," + """{"type":"document","data":"@@@@"}"""), Bad, "document_over_limit", "2 documents at most", "three documents in three shapes");
            // Too large is known from the base64's length: this one is no base64, and that is not what is said.
            Refused(DocumentBody("""{"type":"file","file":{"filename":"big.pdf","file_data":"data:application/pdf;base64,""" + new string('@', 200_000) + "\"}}"), HttpStatusCode.RequestEntityTooLarge, "document_too_large", "this server takes 100,000 at most", "a document over MaxBytes, before it is decoded");
            Refused(DocumentBody("""{"type":"file","file":{"filename":"bad.pdf","file_data":"data:application/pdf;base64,@@@@"}}"""), Bad, null, "does not decode", "bad base64");
            Refused(DocumentBody("""{"type":"file","file":{"file_id":"file-123"}}"""), Bad, null, "keeps no uploaded files", "a file_id");
            Refused(DocumentBody("""{"type":"file","file":{"filename":"x.pdf"}}"""), Bad, null, "file_data", "a file without its data");
            Refused(DocumentBody(FilePart(report[..60], "cut.pdf")), Bad, "invalid_document", "cut.pdf", "a damaged document");
            Refused(DocumentBody(FilePart("just some words"u8.ToArray(), "notes.pdf")), Bad, "invalid_document", "notes.pdf", "a file that is no document");
            byte[] locked = DocumentBytes(b => DocumentText(b.AddPage(300, 400), "This is page 1 of the report.", 30, 60), new DocumentEncryption { UserPassword = "open", OwnerPassword = "owner" });
            Refused(DocumentBody(FilePart(locked, "locked.pdf")), Bad, "invalid_document", "document_options.password", "an encrypted document");
            Refused(DocumentBody(FilePart(locked, "locked.pdf"), extra: ""","document_options":{"password":"wrong"}"""), Bad, "invalid_document", "locked.pdf", "a wrong password");
            var (opened, openedText) = PostJson(http, "/v1/chat/completions", DocumentBody(FilePart(locked, "locked.pdf"), extra: ""","document_options":{"password":"open"}"""));
            Check(opened == HttpStatusCode.OK && !openedText.Contains("\"open\"", StringComparison.Ordinal), $"the right password: {openedText}");

            // The limits, each saying what fits.
            Refused(DocumentBody(FilePart(ReportDocument(7))), Bad, "document_over_limit", "7 pages were asked for and at most 6 are given", "past the pages");
            Refused(DocumentBody(FilePart(report), extra: ""","document_options":{"max_characters":50}"""), Bad, "document_over_limit", "max_characters", "past the characters, lowered by the request");
            Refused(DocumentBody(FilePart(report), extra: ""","document_options":{"pages":"2-5"}"""), Bad, "invalid_document_options", "The document has 3 pages: there is no page 5", "pages it does not have");
            Refused(DocumentBody(FilePart(report), extra: ""","document_options":{"answer_tokens":170}"""), Bad, "context_length_exceeded", "of the 3 pages asked for, page 1 fits", "past the context window");
            Refused(DocumentBody(FilePart(report), extra: ""","document_options":{"max_pages":7}"""), Bad, "invalid_document_options", "is at most 6 here", "a limit raised");
            Refused(DocumentBody(FilePart(report), extra: ""","document_options":{"fonts":"C:/fonts"}"""), Bad, "invalid_document_options", "sets no document setting 'fonts'", "a folder on the server");
            Refused(DocumentBody(FilePart(report), extra: ""","document_options":[1]"""), Bad, "invalid_document_options", "an object of names and values", "options that are no object");
            Refused(DocumentBody(FilePart(report, extra: ""","document_options":{"nosuch":1}""")), Bad, "invalid_document_options", "'nosuch'", "a part's unknown setting");
            var (left, leftText) = PostJson(http, "/v1/chat/completions", DocumentBody(FilePart(ReportDocument(7)), extra: ""","document_options":{"over_limit":"leave-out"}"""));
            Check(left == HttpStatusCode.OK && (string?)JsonNode.Parse(leftText)!["documents"]![0]!["left_out"] == "7", $"the rest left out when asked: {leftText}");

            // A model that reads no pictures: a scan has nothing for it, and streaming refuses before the first event.
            byte[] scan = DocumentBytes(b => DocumentScan(b.AddPage(300, 400)));
            Refused(DocumentBody(FilePart(scan, "scan.pdf"), "words"), Bad, "unsupported_content", "the model reads no pictures", "a scan for a text model");
            Refused(DocumentBody(FilePart(scan, "scan.pdf"), "words", stream: true), Bad, "unsupported_content", "the model reads no pictures", "a scan for a text model, streamed");
            Refused(DocumentBody(DataUrlPart("https://example.com/report.pdf")), Bad, null, "does not download", "an address is not fetched");

            using var tooLarge = http.PostAsync("/v1/chat/upload", new MultipartFormDataContent { { new StringContent("x"), "prompt" }, { new StringContent("reader"), "model" }, { new ByteArrayContent([.. report, .. new byte[100_000]]), "file", "big.pdf" } }).Result;
            string uploaded = tooLarge.Content.ReadAsStringAsync().Result;
            Check(tooLarge.StatusCode == HttpStatusCode.RequestEntityTooLarge && uploaded.Contains("document_too_large", StringComparison.Ordinal), $"an upload over MaxBytes: {uploaded}");
        });
    }

    private static void ServeDocumentEngine(Device device)
    {
        RegisterGemma3Vision();
        var template = JinjaChatTemplate.Load(VlmModel, BpeTokenizer.Load(VlmModel))!;
        PretrainedModel? loaded = null;
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddIdrak().Configure((_, engine) => engine.ChatModel("vlm", () =>
        {
            loaded = PretrainedModel.Load(VlmModel, new PretrainedOptions { Device = device });
            return loaded.CreateGenerator();
        }, b => b.Template(template).Images(_ =>
        {
            var vision = loaded!.Vision!;
            var encoder = vision.CreateEncoder(new VisionEncoderOptions { Device = loaded.Device });
            return new ChatImages(encoder, vision.PromptFormat, vision.Attention) { Owner = encoder };
        })));
        var app = builder.Build();
        app.MapCompletionsApi("/v1");
        app.MapChatApi("/api", "vlm", o => o.Tools(ToolExecution.Client).Documents(d => d.MaxDocuments = 1));
        app.StartAsync().GetAwaiter().GetResult();
        try
        {
            using var http = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()), Timeout = TimeSpan.FromMinutes(5) };
            byte[] report = DocumentBytes(b =>
            {
                DocumentText(b.AddPage(300, 400), "A short page.", 30, 60);
                DocumentScan(b.AddPage(300, 400));
            });
            using var input = DocumentInput.Open(report, "report.pdf", new DocumentInputOptions { Heading = "", Draw = new DocumentDrawOptions { Dpi = 36 } });
            var content = input.ReadAll();
            string file = Convert.ToBase64String(report);
            JsonNode Chat(string message, string extra = "")
            {
                var (status, text) = PostJson(http, "/api/chat", $$$"""{"messages":[{{{message}}}],"stream":false,"options":{"temperature":0,"num_predict":8,"repeat_penalty":1}{{{extra}}}}""");
                Check(status == HttpStatusCode.OK, $"/api/chat: {(int)status} {text}");
                return JsonNode.Parse(text)!;
            }

            // By hand: the page's text, the scan's picture, the question. As a document: the same answer from the same prompt.
            var parts = new JsonArray([.. content.Parts.Select(p => (JsonNode)ChatParts.ToJson(p)), new JsonObject { ["type"] = "text", ["text"] = "What is it?" }]);
            var byHand = Chat($$"""{"role":"user","content":{{parts.ToJsonString()}}}""");
            const string Settings = ""","document_options":{"heading":"none","dpi":36}""";
            foreach (var (what, message) in new[]
            {
                ("a data URL among the images", $$"""{"role":"user","content":"What is it?","images":["data:application/pdf;base64,{{file}}"]}"""),
                ("its base64 among the images", $$"""{"role":"user","content":"What is it?","images":["{{file}}"]}"""),
                ("a document part", $$"""{"role":"user","content":[{"type":"document","name":"report.pdf","data":"{{file}}"},{"type":"text","text":"What is it?"}]}"""),
            })
            {
                var answer = Chat(message, Settings);
                Check((string?)answer["message"]!["content"] == (string?)byHand["message"]!["content"] && (int)answer["prompt_eval_count"]! == (int)byHand["prompt_eval_count"]!, $"{what}: {answer}, by hand {byHand}");
                Check((string?)answer["documents"]![0]!["text_pages"] == "1" && (string?)answer["documents"]![0]!["image_pages"] == "2", $"{what}: {answer["documents"]}");
            }

            // Streamed: the first line alone says what was given; /v1 gives the same answer.
            var (_, streamed) = PostJson(http, "/api/chat", $$$"""{"messages":[{"role":"user","content":"What is it?","images":["{{{file}}}"]}],"options":{"temperature":0,"num_predict":8,"repeat_penalty":1}{{{Settings}}}}""");
            var lines = streamed.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => JsonNode.Parse(l)!).ToList();
            Check(lines[0]["documents"] is JsonArray { Count: 1 } && lines.Skip(1).All(l => l["documents"] is null) && string.Concat(lines.Select(l => (string?)l["message"]?["content"])) == (string?)byHand["message"]!["content"], $"streamed: {streamed}");
            var (status, v1) = PostJson(http, "/v1/chat/completions", $$$"""{"model":"vlm","messages":[{"role":"user","content":[{{{FilePart(report)}}},{"type":"text","text":"What is it?"}]}],"temperature":0,"max_tokens":8{{{Settings}}}}""");
            var json = JsonNode.Parse(v1)!;
            Check(status == HttpStatusCode.OK && (string?)json["choices"]![0]!["message"]!["content"] == (string?)byHand["message"]!["content"] && (int)json["usage"]!["prompt_tokens"]! == (int)byHand["prompt_eval_count"]!, $"/v1: {v1}");

            // The tokens the report counts are what the prompt grew by.
            int bare = (int)Chat("""{"role":"user","content":"What is it?"}""")["prompt_eval_count"]!, counted = (int)json["documents"]![0]!["tokens"]!;
            Check(Math.Abs(bare + counted - (int)byHand["prompt_eval_count"]!) <= 2, $"{bare} tokens without the document, {counted} counted for it, {byHand["prompt_eval_count"]} read");

            // A window the request gave stays: refused saying so; two documents where one is taken, bad base64.
            void Refused(string message, string says, string options = "")
            {
                var (got, text) = PostJson(http, "/api/chat", $$$"""{"messages":[{{{message}}}],"stream":false{{{options}}}}""");
                Check(got == HttpStatusCode.BadRequest && ((string?)JsonNode.Parse(text)!["error"] ?? "").Contains(says, StringComparison.Ordinal), $"'{says}': {(int)got} {text}");
            }

            string one = $$"""{"role":"user","content":"What is it?","images":["{{file}}"]}""";
            Refused(one, "the context window of 24 tokens", ""","options":{"num_ctx":24}""");
            Refused($$"""{"role":"user","content":"What is it?","images":["{{file}}","{{file}}"]}""", "1 document at most");
            Refused(one, "document_options", ""","document_options":{"pages":"one"}""");
            Refused("""{"role":"user","content":"x","images":["data:application/pdf;base64,@@@@"]}""", "does not decode");
        }
        finally
        {
            app.StopAsync().GetAwaiter().GetResult();
            ((IAsyncDisposable)app).DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    private static void CliServeDocuments(Device device)
    {
        string model = TestData("gguf/tiny-qwen3-q8.gguf");
        Check(ServeCli("serve", model, "--max-documents", "-1") is { Code: 2 } negative && negative.Error.Contains("--max-documents must be 0", StringComparison.Ordinal), "a negative --max-documents");
        Check(ServeCli("serve", model, "--document-option", "nosuch=1") is { Code: 2 } unknown && unknown.Error.Contains("No document setting 'nosuch'", StringComparison.Ordinal), "an unknown --document-option");
        string help = ServeCli("serve", "--help").Output;
        Check(help.Contains("--max-documents", StringComparison.Ordinal) && help.Contains("--document-option", StringComparison.Ordinal) && help.Contains("IDRAK_SERVE_MAX_DOCUMENTS", StringComparison.Ordinal), "serve's help names the document options");

        int port;
        using (var probe = new TcpListener(IPAddress.Loopback, 0))
        {
            probe.Start();
            port = ((IPEndPoint)probe.LocalEndpoint).Port;
        }

        var output = new StringWriter();
        var error = new StringWriter();
        var server = Task.Run(() => CommandLine.Run(["serve", "text=" + model, "-p", port.ToString(System.Globalization.CultureInfo.InvariantCulture), "-d", device.ToString(), "--cache", TempFolder(), "--keep-alive", "10m",
            "--max-documents", "1", "--document-option", "max_pages=2", "--document-option", "heading=none"], TextWriter.Synchronized(output), TextWriter.Synchronized(error)));
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromMinutes(5) };
        var deadline = DateTime.UtcNow.AddSeconds(60);
        while (true)
        {
            Check(!server.IsCompleted, $"the server stopped early: {output}{error}");
            try
            {
                if (http.GetAsync("/").Result.IsSuccessStatusCode)
                {
                    break;
                }
            }
            catch (AggregateException)
            {
            }

            Check(DateTime.UtcNow < deadline, "the server answers within a minute");
            Thread.Sleep(100);
        }

        try
        {
            Check(output.ToString().Contains("Documents", StringComparison.Ordinal) && output.ToString().Contains("up to 1 per request, 2 pages and 60 seconds a request", StringComparison.Ordinal), $"the announcement: {output}");
            var (status, text) = PostJson(http, "/v1/chat/completions", DocumentBody(FilePart(ReportDocument(2)), "text"));
            Check(status == HttpStatusCode.OK && (string?)JsonNode.Parse(text)!["documents"]![0]!["text_pages"] == "1-2", $"a file part: {text}");
            (status, text) = PostJson(http, "/api/chat", $$"""{"model":"text","stream":false,"options":{"num_predict":4},"messages":[{"role":"user","content":"What does it say?","images":["data:application/pdf;base64,{{Convert.ToBase64String(ReportDocument(1))}}"]}]}""");
            Check(status == HttpStatusCode.OK && (string?)JsonNode.Parse(text)!["documents"]![0]!["text_pages"] == "1", $"/api/chat: {text}");
            (status, text) = PostJson(http, "/v1/chat/completions", DocumentBody(FilePart(ReportDocument(3)), "text"));
            Check(status == HttpStatusCode.BadRequest && text.Contains("at most 2 are given", StringComparison.Ordinal), $"past max_pages: {text}");
            (status, text) = PostJson(http, "/v1/chat/completions", DocumentBody(FilePart(ReportDocument(1)) + "," + FilePart(ReportDocument(1)), "text"));
            Check(status == HttpStatusCode.BadRequest && text.Contains("1 document at most", StringComparison.Ordinal), $"past --max-documents: {text}");
        }
        finally
        {
            var stop = ServeCli("server", "stop", "-p", port.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Check(stop.Code == 0, $"server stop: {stop.Output}{stop.Error}");
            Check(server.Wait(TimeSpan.FromSeconds(60)) && server.Result == 0, $"serve exits with 0 after stop: {output}{error}");
        }
    }
}
