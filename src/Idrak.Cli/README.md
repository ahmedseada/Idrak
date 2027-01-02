# idrak: the command-line tool

`idrak` puts Idrak behind one command: check what works on a machine, chat with a language model or serve it, manage
the model cache, benchmark, fine-tune and train, prepare data, build retrieval indexes and design networks. It needs
nothing beyond the Idrak packages, reports what the devices report (nothing is chosen by a card's or vendor's name),
prints text by default and one JSON document with `--json`, and exits with 0 on success, 1 when the operation fails
and 2 on a usage error. `idrak help` lists every command.

## Install

```bash
dotnet tool install -g Idrak.Cli          # the idrak command, from the package feed
idrak doctor                              # what works on this machine and what to fix
dotnet tool update -g Idrak.Cli           # later: the newest version (idrak update says whether there is one)
```

From a source checkout, without installing:

```bash
dotnet run -c Release --project src/Idrak.Cli -- help
```

Or pack the checkout and install that package (a local feed is a folder):

```bash
dotnet pack src/Idrak.Cli -c Release -o ./packages
dotnet tool install -g Idrak.Cli --add-source ./packages --prerelease
```

The tool targets .NET 10. On an Android phone (Termux with Ubuntu under proot, see
[installation/android-termux.md](https://github.com/ahmedseada/Idrak/blob/main/installation/android-termux.md)), `idrak setup android` adds the settings the
phone needs and runs `idrak doctor --android`.

## First steps

```bash
idrak doctor                                   # the runtime, every backend, each device, the caches, disk, environment
idrak dev                                      # the devices: memory, compute units, lanes, kernel width, matrix units
idrak pull Qwen/Qwen3-0.6B                     # into the cache, with progress and resume
idrak alias set qwen Qwen/Qwen3-0.6B -w int8 -k int8
idrak c qwen -d vulkan:0 -s "Answer briefly."  # chat on the Vulkan GPU
cat notes.txt | idrak r qwen "Summarize in three bullets"
idrak s qwen -p 8080                           # the chat API and the OpenAI-style API on one port
idrak b qwen --save laptop                     # tokens per second, kept to compare with later
```

`idrak help` lists every command by group, `idrak help COMMAND` (or `idrak COMMAND --help`) shows one command's
arguments, options, examples, limits and the environment variables that affect it, and `idrak help topics` lists the
concept pages (devices, formats, models, precision, plugins, config, env, exit codes).

## How every command works

Model arguments are the same everywhere: a Hugging Face id (`owner/name`), a model folder, a `.gguf` file, a pulled
GGUF file (`owner/name:TAG`, `owner/name/FILE.gguf`), a `.ikm` package where the command reads one, or an alias from
the config. A model in the cache is used without asking the network (and its last use shows in `idrak list`); one
that is not is downloaded into the cache with a progress line, or, with `--offline`, is an error that names
`idrak pull`. `-w, --weights` picks the weight format (int8, int4, bf16 or any registered packed format),
`--head-weights` the output head's own format (bf16 beside int8 or int4 keeps the checkpoint's next-token scores and,
for tied embeddings, one vocabulary table: less memory than an int8 or int4 head, a little slower per token), `-k,
--kv` the KV cache format (default `auto`: the run's element type) and `--dtype` the element type the run computes in
(default `auto`: bfloat16 where the GPU computes it natively, else float16, else float32; `float32` keeps the results as
before).

Common options (every command):

| Option | Meaning |
|---|---|
| `-d, --device NAME` | `cpu`, `cuda:0`, `vulkan:1`, `hip:0`; default: the config's device, else the default device |
| `-P, --plugin PATH` | Load an assembly that registers formats, families, tool-call formats, ... (repeatable); the tool registers the families of `Idrak.Text.Plugins`, `Idrak.Vision.Plugins`, `Idrak.Audio.Plugins` and `Idrak.Reinforcement.Plugins` and the font formats of `Idrak.Imaging.Plugins` (WOFF) itself, before these (`IDRAK_PLUGIN_PACKAGES` chooses which) |
| `-j, --json` | One JSON document (also `--format json`) |
| `-q, --quiet` / `-v, --verbose` | Less or more output; `--verbose` (also `IDRAK_VERBOSE=1`) also prints the library's work as it happens, on the error stream: each prompt pass (rows, positions, pieces, time), decoding every few seconds, each kernel choice measured, the first host fallback of each operation, each device failure (once) |
| `-C, --config FILE` | The config file (default `IDRAK_CONFIG` or `~/.idrak/config.json`) |
| `--cache DIR` | The cache folder: models, tuning, kernels, runs, saved benchmarks (default `IDRAK_CACHE` or `~/.cache/idrak`) |
| `-O, --output FILE` | Write the command's main output to a file |
| `--format text\|json\|csv\|md` | The output format of commands that print tables |
| `--columns A,B,…` | Only these columns of a command's table, in this order: each a header (case, spaces and hyphens ignored), a start of one header only, or its number from 1 (`idrak devices --columns device,memory,note`); JSON keeps every field |
| `--offline` | Use only what is cached; a download is an error naming the missing file |
| `--timeout DURATION` | Give up after a time (`30s`, `5m`, `1h30m`): downloads, server calls, long runs |
| `--seed N` | One seed for sampling, shuffling and initialization |
| `--threads N` | CPU threads |
| `--packed-cache on\|off\|DIR` | Whether a load keeps its int8 and int4 weights between loads and reads them back instead of quantizing again, and where (default on, `packed` in the cache folder; `IDRAK_PACKED_CACHE`, `IDRAK_PACKED_CACHE_DIR`); an entry is made again when its checkpoint file changes |
| `--color auto\|always\|never`, `--plain` | Colour control (`NO_COLOR` still wins); no Unicode or progress characters |
| `--log FILE` | Also write every line, verbose ones included, to a file |
| `--profile` | Profile the command as it runs (also `IDRAK_PROFILE=1`): it runs as it would without the flag, and when it ends (normally, by an error or by Ctrl+C) one report says where its time and memory went: wall and processor time, the managed heap and its collections, device memory, the kernel choices the device measured (by operation), host fallbacks (by operation), and the prompt passes (their pieces), decoding chunks and other stages of reading answers. Written to the error stream, so the output and `--json` stay as they are; `IDRAK_PROFILE_OUT` appends it to a file (`test-output\profile.txt`), `IDRAK_PROFILE_FORMAT` picks table, markdown, csv or json, `IDRAK_PROFILE_PROBES` the probes (the intrusive ones, `operations,kernels,stages,timings`, only when named: their cost is then in the times) |
| `@FILE` | Read arguments from a file, one per line |
| `--lang en\|ar` | The language of the messages (default: the config's `lang`, `IDRAK_LANG`, else English); see "Arabic messages" |
| `--lang-render auto\|visual\|visual-right\|logical` | How Arabic reaches the terminal (default auto) |
| `-h, --help` | Help; `idrak -V` and `idrak --version` print the versions |

Short forms are one letter, case-sensitive and not combined (`-q -j`, not `-qj`); the same letter means the same thing
in every command (`-m` a model, `-o` an output path, `-i` an input file, `-y` yes, `-f` force, `-n` a count, `-w` and
`-k` the formats, `-s` a system prompt, `-t` a target column, `-p` and `-H` a port and host, `-b` a base model, `-e`
explain). Commands that delete, overwrite or download ask first on a terminal, take `-y, --yes` to skip the question
(without a terminal a question is an error naming `--yes`) and `--dry-run` to say what would happen. Ctrl+C stops
cleanly: generation after the current token, training after the current batch with its checkpoints kept, downloads
with their partial files kept for resuming.

The config file holds defaults for these options (`device`, `cache`, `plugins`), model aliases and named profiles
(`idrak config set device cpu --config-profile phone`); options on the command line win. `idrak init` writes one.

## The commands

### Setup and health

What works on this machine, and the tool's own settings.

| Command | What it does |
|---|---|
| `idrak doctor` (`doc`) | What works on this machine and what to fix: runtime, backends, devices, caches, disk, environment |
| `idrak devices` (`dev`) | Every device: backend, name, memory, compute units, subgroup size, matrix units, kernel width |
| `idrak version` | Versions of the tool, the libraries, the .NET runtime and the device drivers |
| `idrak report` | A report (Markdown and JSON) of the machine, devices, drivers, tests and benchmarks |
| `idrak env` (`environment`) | Every environment variable Idrak reads: value, where it comes from, default and meaning |
| `idrak env set` | Save environment variables for every idrak run, in any terminal (asks for them, with suggested values) |
| `idrak env unset` | Remove saved environment variables |
| `idrak env reset` | Remove every saved environment variable: all back to their defaults (asks first) |
| `idrak init` | Writes the config file: default device, cache folder, model aliases |
| `idrak cache info` | Sizes and paths of the caches (models, tuning, kernels, downloads) |
| `idrak cache clear` | Clears one part of the cache (models, tuning, kernels) or all of it |
| `idrak config get` | Prints a config value (dotted keys, e.g. aliases.qwen.model) |
| `idrak config set` | Sets a config value (JSON values such as ["a.dll"] or 4 are kept as JSON) |
| `idrak config unset` | Removes a config value |
| `idrak config list` | Every config value (or a profile's), and the file's path |
| `idrak plugins list` | Everything registered: formats, families, RoPE scalings, tool-call formats, ops, devices |
| `idrak overrides` | What the plug-ins override: each registry entry, where it comes from and its failure policy |
| `idrak formats` | Every registered weight, KV cache, checkpoint, dataset and tool-call format |
| `idrak completion` | Prints a shell completion script (bash, zsh, fish, pwsh) |
| `idrak update` | Whether a newer version of the tool exists, and the command to install it |
| `idrak login` | Stores a token for the Hugging Face hub, GitHub or Kaggle where the library reads it |
| `idrak logout` | Removes a stored token (Hugging Face hub, GitHub or Kaggle) |
| `idrak setup android` | The Android (Termux) setup steps that are safe to automate, then the phone checks |

```bash
idrak doctor                     # failed checks print how to fix them; --fix prints (and with -y runs) the safe fixes
idrak doc --android              # the phone checks: the Turnip driver file, /dev/kgsl-3d0, the .NET heap limit
idrak dev -j                     # every device as JSON
idrak report --tests --bench --zip -o phone-report.zip
idrak report --readme            # the README's tested-on rows for this machine, ready to paste
idrak env --all                  # every environment variable Idrak reads; idrak help env without values
eval "$(idrak completion bash)"  # completion for commands, options, devices, formats and cached models
```

### Run models

Chat, one-off answers, batches and the tools a model may call. Generation uses a 4096-token window unless
`--context` says otherwise; `--temperature 0` is greedy decoding.

| Command | What it does |
|---|---|
| `idrak chat` (`c`) | Interactive chat with a model, streamed with tokens per second |
| `idrak run` (`r`) | One answer to a prompt (argument, --input file or piped), then exit |
| `idrak batch` | Answers many prompts (JSON Lines) with batched generation, resumable |
| `idrak compare` | The same prompt on two models (or two settings of one), answers side by side with speed |
| `idrak complete` | Raw completion of a text, without the chat template |
| `idrak embed` | Embeddings of lines or files to JSON or .npy |
| `idrak transcribe` | Speech to text with a speech recognition model, as text, JSON or subtitles (SRT, WebVTT) |
| `idrak speak` | Text to speech with a text-to-speech model, in its own voice, a speaker or an installed voice |
| `idrak tokenize` | Tokens, ids, offsets and type ids of text (--chat renders the chat template first, --count only counts) |
| `idrak template` | The chat template, its tool-call format and a rendered sample conversation with a tool call |
| `idrak agent` | The coding agent: reads, searches, edits files and runs commands in a folder |
| `idrak tools list` | The tools an assembly registers: names, descriptions and parameters |
| `idrak tools test` | Calls each tool of an assembly with sample arguments and shows the results |

```bash
idrak chat Qwen/Qwen3-0.6B -s "Answer briefly." --history talk.json   # /help lists the slash commands
cat notes.txt | idrak run qwen "Summarize in three bullets"
idrak run qwen "Extract the name and age: Sara is 31." --schema person.json --json
idrak run ocr --image scan.jpg --grayscale "Extract the text." -j -o page.json   # -o: the answer as a UTF-8 file
idrak run qwen --document report.pdf --pages 1-3,7 "What does the report conclude?"     # its text, or its pages as pictures
idrak batch qwen -i prompts.jsonl -o answers.jsonl                   # resumable after an interruption
idrak compare qwen qwen --weights-b int4 "Explain recursion" --seed 1
idrak tokenize qwen --chat "Hello" --count
idrak tokenize ./bert-base-uncased "Hello, World!" --pair "Second" --special --offsets   # type ids, offsets
idrak agent qwen "Add a test for Parse" --workspace ./src
idrak transcribe ./whisper-small talk.wav -o talk.srt   # -j: segments and stage times
idrak transcribe ./whisper-small --live -l ar -o live.srt   # the microphone; --live - a pipe; --list-inputs
idrak transcribe ./whisper-small --live --audio-clean "highpass=80, dehum=50, presence=3, agc"   # cleaned as it comes
idrak speak ./mms-tts-eng "Hello." -o hello.wav            # -o hello.mp3 writes MP3
idrak speak ./my-tts --list-voices                          # its speakers, the installed voices and which options it takes
idrak speak ./my-tts "Good morning." --language en --style "calm and slow" --temperature 0.7 -o morning.wav   # refused by name by a model that does not take them
idrak transcribe ./my-ctc-model talk.wav --word-times -j    # each word with its time; refused by a model that cannot tell
idrak transcribe ./my-ctc-model talk.wav --cue-words 6 --cue-seconds 3 -o talk.srt   # subtitles cut between words
idrak run -P MyAudioFamily.dll ./audio-model --audio clip.wav "What is said?"      # an audio-language model
```

#### Documents

`idrak run` and `idrak chat` give a model the pages of a document: PDF, or any format registered in `DocumentFormats`
(`--plugin`), known by its first bytes. `--document FILE` (repeatable; `/document FILE [PAGES]` in a chat) gives each
page's text layer in reading order, or the page drawn as a picture where it has no text or its text cannot be trusted (a
scan, many characters that stand for nothing). A document given to `--file` is read the same way, and one given to
`--image`, or to `idrak predict` for an image model, gives its pages as pictures.

| Option | What it does |
|---|---|
| `--pages RANGE` | The pages: `1-3,7`, `5-` (to the last), `last` (default: all) |
| `--document-as MODE` | What is given of each page: `auto`, `text`, `images` or `both` |
| `--password PW` | The password of an encrypted document |
| `--document-option K=V` | Any other setting (repeatable): `dpi`, `longest_side`, `colour`, `fonts`, `heading`, `max_pages`, `max_characters`, `max_total_pixels`, `max_seconds`, `over_limit`, `answer_tokens`, ...; a wrong name lists them all |

What was given and what was left out, page by page, goes to the error output, with the document's own issues. Pages are
measured against the model's context window as they are read: too many are refused, saying how many fit;
`--document-option over_limit=leave-out` gives those that fit and names the rest. Each setting has a variable,
`IDRAK_DOCUMENT_INPUT` and `IDRAK_DOCUMENT_INPUT_*` (`idrak help environment`).

Speech families are plug-ins (`-P`), never the library's: a model whose family is not registered exits 1 with "not
registered" and the `-P` remedy. `idrak help audio` lists the codecs, encoders, families, converters and splitters
registered.

### Serve

Several models on one port over the chat API (the routes common local-model clients use) and the OpenAI-style
API, loaded on first use and unloaded when idle. The port is `-p/--port`, else `IDRAK_PORT`, else the config's
`serve.port`, else 7317, Idrak's own (so it does not collide with another local model server). Each running server
records itself in the cache folder, so `ps`, `api`, `ping` and `server ...` find it without `--port` (they use
`--port` or `IDRAK_PORT` when given, then the server started last, then `serve.port` and 7317).

Clients: give them `http://127.0.0.1:7317` as the chat API's address and `http://127.0.0.1:7317/v1` as the
OpenAI-style API's base URL (any API key unless the server needs one). Clients that expect the chat API on port 11434
and cannot be told another work unchanged with `idrak serve MODEL -p 11434` (or `idrak config set serve.port 11434`),
as long as no other server uses that port. Checked with an API client's AI request (OpenAI-compatible, base URL
`http://127.0.0.1:7317/v1`, model `Qwen/Qwen3-0.6B`): English and Arabic answers in 2.5 to 3 s each. A
client that appends its own route to the address it was given (`.../api/chat/chat/completions`) is answered too, and
any 404 prints the right addresses in the server's window.

Concurrent requests that start alike (one system prompt, one tool list, the earlier turns of a conversation) can share
their key/value caches: with `IDRAK_KV_SHARE_PREFIX=1` a model's generations keep their caches in pages of
`IDRAK_KV_PAGE_TOKENS` positions (64 by default), and a prompt reads the whole pages of a prompt that starts as it
does, running now or earlier, instead of computing and holding its own copy; a shared page is copied before a request
writes to it. The replies are the same as without sharing; N requests with one prompt hold about one prompt's cache
and their own tokens. The pages each request reads, those shared and the memory saved are in the telemetry
(`--verbose`, `kv_pages` in the JSON log). Off by default: a shared cache's decoding steps are not recorded as a graph,
and each layer's pages are copied to a working cache as it attends, which costs time against holding the cache whole.

| Command | What it does |
|---|---|
| `idrak serve` (`s`) | Serve models over the chat API and the OpenAI-style API on one port; with `--mcp`, over MCP (standard input/output) as the tools generate and chat, with `--tools` assemblies |
| `idrak ui` | Serve models and open a small web chat page in the browser |
| `idrak server ps` (`ps`) | Models of a running server: loaded or not, memory, context, last use |
| `idrak server stop` | Stop a running server; open requests finish first |
| `idrak server load` | Load a model in a running server now, instead of on its first request |
| `idrak server unload` | Unload a model from a running server, freeing its memory |
| `idrak server keys add` | Make an API key for serve (printed once; the config keeps only its hash) |
| `idrak server keys list` | The API keys serve accepts (names and dates; the keys are not stored) |
| `idrak server keys rm` | Remove an API key (servers started afterwards no longer accept it) |
| `idrak api` | Call an endpoint of a running server (for scripts and checks) |
| `idrak ping` | Check a running server (Idrak or any compatible one): reachable, APIs, models, latency |
| `idrak mcp serve` | Serve the tools of an assembly over MCP (standard input/output) |

```bash
idrak s qwen phi -p 8080 --api-key $KEY        # two models on one port
idrak ui qwen                                  # the same server, with its web chat page opened
idrak ps
idrak api /v1/chat/completions '{"model":"qwen","messages":[{"role":"user","content":"Hi"}]}'
idrak ping http://192.168.1.20:8080 --timeout 5s
```

#### Keys, browsers and request fields

| Option | What it does |
|---|---|
| `--api-key KEY` | Require `Authorization: Bearer KEY` (default `IDRAK_API_KEY`); an empty key is refused at startup, and an empty bearer never matches |
| `--require-key` | Refuse to listen on an address other machines reach (`-H 0.0.0.0`, a LAN address) without a key; off (`IDRAK_SERVE_REQUIRE_KEY`), such a start prints a warning first |
| `--control-origins O` | Browser origins whose pages may call `POST /idrak/load`, `/idrak/unload` and `/idrak/stop` (`IDRAK_SERVE_CONTROL_ORIGINS`; `*` for any). Default: the server's own page and the origins `--cors` names (not `--cors *`); any other page gets 403. The command-line client and scripts send no `Origin` and are not affected |
| `--any-content-type` | Read a JSON body whatever its `Content-Type` says (`IDRAK_SERVE_ANY_CONTENT_TYPE`); off, a JSON route answers another type with 415, so a cross-site form cannot post to it (`curl -H "Content-Type: application/json"`) |

A field the OpenAI-style API does not implement is answered with 400 naming it, never ignored: `response_format`
other than `text`, `json_schema`, `logprobs`, `top_logprobs`, `logit_bias`, a `tool_choice` other than `auto` or
`none`, `functions`, `n` above 1, `best_of`, `echo`, `suffix` and audio output.

#### Images

A vision-language model (Gemma 3 and its fine-tunes, such as an OCR fine-tune, `your-org/your-ocr-model` below)
reads images on three routes, with the same preprocessing as `idrak run --image` (the model's
`preprocessor_config.json`, the EXIF orientation of photos, grey when asked): `image_url` content parts on
`POST /v1/chat/completions` (data URLs: `data:image/jpeg;base64,...`), a `multipart/form-data` upload on
`POST /v1/chat/upload`, and `images` (base64) or image parts on `POST /api/chat`. PNG, JPEG, BMP and PPM/PGM are
read; another format, bad base64 or a damaged file is a 400, and so is an image sent to a text-only model.
`"stream": true` (or the form field `stream=true`) streams server-sent events ending with `data: [DONE]`; otherwise
the answer is one JSON object. On `/v1` no repetition penalty applies unless the request gives `repeat_penalty`
(the wire format has none), so `--temperature 0` there gives `idrak run`'s greedy answer.

| Option | What it does |
|---|---|
| `--grayscale` | Read every image grey (Pillow's `convert("L")`, as the OCR fine-tune asks); an alias can keep it. Per request: `"grayscale": true` in a JSON body, `grayscale=true` in a form |
| `--max-request-mb N` | The largest request body, images included (default 32); larger is a 413 |
| `--max-images N` | The most images in one request (default 8); more is a 400 |
| `--max-documents N` | The most documents in one request (default 4, 0: none; `IDRAK_SERVE_MAX_DOCUMENTS`); more is a 400 |
| `--document-option K=V` | How documents are read and their limits (repeatable), as for `idrak run`: `max_pages=20`, `max_seconds=30`; a request may lower a limit, never raise it |
| `--allow-image-urls` | Let `image_url` parts give `http(s)` addresses the server downloads (off by default; each download is held to `--max-request-mb` and 30 s). Loopback, link-local, private, multicast and reserved addresses are refused, after redirects too, with a 400 naming the URL |
| `--allow-private-image-urls` | With `--allow-image-urls`, let downloads reach those addresses too (`IDRAK_SERVE_PRIVATE_IMAGE_URLS`) |
| `--refuse-proxied-image-urls` | Refuse every image URL a proxy would carry (`IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS`). Without it, an https download through a proxy goes through a tunnel the server opens to the address it checked (`CONNECT` to that address, the certificate still checked against the host name), and a plain http one through a proxy is refused |

The upload form's fields: `image` (one or more files), `prompt` (text), and optionally `system`, `stream`
(`true`/`false`), `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `grayscale` (`true`/`false`) and `model`
(needed when several models are served). Requests are answered one at a time per loaded model (each request's images
are encoded with it); others wait their turn, and `--max-concurrency` bounds them all.

Documents (PDF, or any registered format) go to every chat model, on the same routes: a `file` content part
(`{"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,..."}}`) or a data URL
among the images on `POST /v1/chat/completions`, a file under `file` (or `image`) on `POST /v1/chat/upload`, a `document`
part (`{"type": "document", "name": ..., "data": ...}`) or a data URL in `images` on `POST /api/chat`. The request's
`document_options` (an object: `{"pages": "1-3", "as": "text"}`; in a form, its JSON) choose the pages and what is given
of them, and the answer's `documents` say what was given and left out. Unless set, a request may hold 4 documents of
`--max-request-mb` together, 100 pages, 2,000,000 characters and 2^28 pixels of page pictures, read in at most 60
seconds; past a limit is a 400 (a file too large, a 413) that says how many pages fit.

```bash
idrak serve qwen --max-documents 2 --document-option max_pages=20
curl http://127.0.0.1:7317/v1/chat/upload -F file=@report.pdf -F "prompt=What does it conclude?" -F 'document_options={"pages":"1-3"}'
```

In Postman: `POST http://127.0.0.1:7317/v1/chat/upload`, Body → form-data, add the key `image`, switch its type from
Text to File and choose the scan, then add `prompt` (and `max_tokens`, `temperature` 0, `stream`) as Text. Send: the
answer is in `choices[0].message.content`. With `stream` = `true` Postman shows each event as it arrives. The JSON
route works the same way with Body → raw → JSON.

```bash
idrak serve ocr=your-org/your-ocr-model -d cuda:0 -w bf16 --grayscale
curl http://127.0.0.1:7317/v1/chat/upload -F image=@scan.jpg -F "prompt=Extract the text." -F max_tokens=2048 -F temperature=0
curl http://127.0.0.1:7317/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "ocr", "temperature": 0,
  "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$(base64 -w0 scan.jpg)"'"}},
  {"type": "text", "text": "Extract the text."}]}]}'
```

### Models

The model cache: what `pull` downloads is what loading reads (Hugging Face models under
`downloads/huggingface/models`, GGUF files beside them or under `downloads/urls`, prepared GGUF folders under `gguf`).

| Command | What it does |
|---|---|
| `idrak pull` | Download a Hugging Face model or a GGUF file into the cache, with progress and resume |
| `idrak list` (`ls`) | Cached models with sizes, formats and last use |
| `idrak rm` | Remove a cached model |
| `idrak show` | Family, parameters, layers, context, vocabulary, RoPE, windows, chat template, files and license of a model |
| `idrak search` | Search the Hugging Face hub for models Idrak can load |
| `idrak alias set` | Give a model (and its weight and KV formats) a short name, kept in the config |
| `idrak alias list` (`alias`, `alias ls`) | The model aliases in the config |
| `idrak alias rm` | Remove a model alias from the config |
| `idrak memory` | Memory per weight and KV format at a context length, against each device's memory |
| `idrak quantize` | Pack a model's weights (int8, int4, bf16 or any registered format): size and a quick perplexity check |
| `idrak merge` | Merge a LoRA or DoRA adapter into the base weights |
| `idrak inspect` (`i`) | Tensor names, shapes, types and metadata of a GGUF, safetensors or .ikm file |
| `idrak verify` | Check a cached model's files: sizes, hashes where the hub gives them, readable tensors |
| `idrak convert` | Convert between GGUF and Hugging Face folders (safetensors bf16, f16, f32, any registered type with an encoder, or the type the file stores, copied unchanged), a piece of a weight at a time |
| `idrak diff` | Which tensors differ between two checkpoints, and by how much |
| `idrak families` | Supported model families and what each supports (windows, soft-capping, RoPE scalings, experts, GGUF) |

```bash
idrak pull Qwen/Qwen3-0.6B-GGUF:Q8_0           # one GGUF file of a repository
idrak ls --sort size
idrak show Qwen/Qwen3-0.6B
idrak memory Qwen/Qwen3-8B --kv int8           # what fits on which device
idrak quantize Qwen/Qwen3-0.6B -w int4 -o ./qwen-int4
idrak merge Qwen/Qwen3-0.6B ./run/adapter -o ./qwen-tuned
idrak rm Qwen/Qwen3-0.6B --dry-run
```

### Voices

A person's voice, installed by name from a few clips with their consent, for `idrak speak --voice NAME`. Voices live in
`IDRAK_VOICES` (else voices/ under the cache); `--voices DIR` picks another folder for one command.

| Command | What it does |
|---|---|
| `idrak voice add` | Install a person's voice from a few clips of them, with their consent, for idrak speak --voice |
| `idrak voice list` (`voice ls`) | The installed voices: kind, languages, clips and the converter they were made with |
| `idrak voice show` | One installed voice: its consent, clips and their agreement, converter and folder |
| `idrak voice remove` (`voice rm`) | Remove an installed voice (its folder: manifest, embedding and kept clips) |
| `idrak voice export` | Write an installed voice to a zip (manifest, consent, embedding) for idrak voice import |
| `idrak voice import` | Install a voice from a zip idrak voice export wrote, or from a voice folder |

```bash
idrak voice add ahmed --from clips/ --converter ./openvoice-v2 -l ar --consent "I, Ahmed, agree."
idrak voice show ahmed                                   # each clip's agreement; a clip far below the others is flagged
idrak speak ./mms-tts-eng "Hi" --voice ahmed -o ahmed.wav
idrak voice export ahmed -o ahmed-voice.zip              # idrak voice import ahmed-voice.zip on another machine
idrak voice add sara --from sara.wav --transcript "Good morning, the train leaves at nine." --reference --keep-clips --consent "I, Sara, agree."
```

A voice added with `--reference` is handed to a model that speaks in a voice it is given, with what is said in its clips
(`--transcript`, or `--transcript-files` for a .txt beside each), instead of the speech being converted afterwards. It is its
clips, so they have to be kept (`--keep-clips`), unless `--encoder DIR` makes the embedding the model takes.
`idrak speak MODEL --list-voices` says whether a model takes such a voice, and what it needs of it.

### Audio

Sound through an audio pipeline: the registered processors (`AudioProcessors`: filters, dynamics, noise and
repair, and a plug-in's) named in order, comma-separated, each with its value and `KEY=VALUE` options after a space:
`highpass=80, dehum=50, denoise=1.5 quantile=0.2, normalize=-20 peak=0.9` (after a comma a registered name starts a new
step, so an option goes after a space). A pipeline is also a JSON array of steps (`["highpass=80", {"name":
"normalize", "value": -20}]`) or `@FILE` holding either. A processor runs on live sound as it comes, or needs the whole
recording (`normalize`, `trim`, `denoise`, `loudness`): a live pipeline refuses the latter, naming its live alternative
(`agc`, `loudness-live`).

| Command | What it does |
|---|---|
| `idrak audio process` | Run a sound file through an audio pipeline (filters, dynamics, noise) and write the result |
| `idrak audio processors` | The audio processors a pipeline can name: live or whole recording, and their options |

The same pipelines go to `idrak transcribe --audio-clean P` (files cleaned whole before they are read; `--live` cleaned as
the sound comes; `IDRAK_AUDIO_CLEAN` gives one when the option is not given, `none` turns it off), `idrak speak
--audio-clean P` (the speech before it is written) and `--clean` on `pretrain` (speech), `voice train` and `data audio`.
There `--clean` keeps its old meaning when it is a comma list of the cleaning stages alone (`highpass,denoise,trim,
normalize`, or a plug-in's cleaner, with `--clean-settings F`); any other value (a `=`, an option, another processor) is
a pipeline, run in their place and kept in the training options and checkpoints (`"processing"`), and in the feature
cache key so processed and unprocessed rows stay apart.

```bash
idrak audio processors                                                     # -j: the same as JSON
idrak audio process in.wav -o out.wav --pipeline "denoise=1.5, normalize=-20"
idrak audio process phone.mp3 -o clear.wav --pipeline "highpass=80, dehum=50, presence=3, agc" -v   # cold and warm
idrak transcribe ./whisper-small noisy.wav --audio-clean "highpass=80, denoise=1.5, normalize=-20"
idrak transcribe ./whisper-small --live --audio-clean "highpass=80, dehum=50, presence=3, agc"
idrak pretrain ./my-ctc --data train.jsonl --clean "highpass=80, dehum=50, normalize=-20" -o runs/clean
idrak data audio rec/ -o clean --clean "highpass=80, denoise=1.5, normalize=-20"
```

### Train

Fine-tuning language models (`tune`) and training networks from the builder's JSON
(`train`), with run folders under `CACHE/runs` that `runs`, `resume` and `package` read.

| Command | What it does |
|---|---|
| `idrak tune` | Fine-tune language models (LoRA, QLoRA, DoRA, DPO/ORPO/SimPO); evaluate, chat, export, download, info |
| `idrak tune init` | Write a commented tune.json (model, data, adapter and training settings) for idrak tune --config |
| `idrak reinforce` | Reinforcement learning of a language model's adapters in an environment (`prompts`, `coding`, a plug-in's): GRPO, PPO, REINFORCE, a teacher term beside the reward, or on-policy distillation alone; in an environment of numbers (`bandit`, `cartpole`, `pendulum`, `mountain-car`) a small policy with no model: PPO, REINFORCE, GRPO or DQN; `--list` names every registered environment, reward, algorithm, estimator, sandbox and divergence |
| `idrak train` | Train a builder JSON network, or fine-tune an image model, on a CSV, image folders or annotated images |
| `idrak resume` | Continue a training run from its last checkpoint (the remaining epochs, or --epochs N more) |
| `idrak runs list` (`runs`) | Training runs (from their JSON Lines logs): epochs, best epoch and loss, time, status |
| `idrak runs show` | One training run: settings, loss curves (text plot), the epochs, best epoch and time |
| `idrak runs compare` | Training runs side by side: settings, best epoch and loss, time, and their validation curves |
| `idrak predict` | Run a model package (.ikm) or an image model on new rows or images: classes, boxes, masks or features |
| `idrak package` | Bundle a network, its weights, scalers and tokenizer from a folder into one model package (.ikm) |
| `idrak distill` | Distil a teacher model into a student: its token probabilities (on the fly, or precomputed as top-k logits with `--precompute`), its written answers (`--generate`), or on the student's own sampled answers (`--on-policy`) |

```bash
idrak tune init -b Qwen/Qwen3-0.6B --data chats.jsonl && idrak tune --config tune.json
idrak tune train qwen chats.jsonl -o adapters/chat -w int4
idrak train network.json --data houses.csv -t price -o houses.ikm
idrak train cnn.json --data ./shapes -d vulkan:0    # a folder of class folders of images
idrak predict houses.ikm -i new-houses.csv -o priced.csv
idrak predict -P MyFamilies.dll ./detector street/*.jpg --threshold 0.4 -o boxes.csv
idrak train -P MyFamilies.dll ./detector --data ./coco/train.json --eval ./coco/val.json --augment "flip" --metric coco
idrak runs list && idrak runs show NAME && idrak resume NAME --epochs 20
idrak distill --teacher Qwen/Qwen3-8B --teacher-weights int4 --student Qwen/Qwen3-0.6B --data chats.jsonl --alpha 0.8 -o adapters/distilled
idrak reinforce Qwen/Qwen3-0.6B --env prompts --data math.jsonl --reward exact --algorithm grpo --group 8 -o runs/math
idrak reinforce Qwen/Qwen3-0.6B --env coding --suite tasks --algorithm grpo --group 8 --iterations 20 -o runs/rl-demo
idrak cluster sim --topology two.json -- reinforce Qwen/Qwen3-0.6B --data math.jsonl --algorithm grpo --shards 4 -o runs/math2
idrak cluster sim --topology two.json --dashboard -- reinforce Qwen/Qwen3-0.6B --data math.jsonl --algorithm grpo -o runs/math3   # paused, resumed, stopped at an iteration from the page
idrak reinforce --env cartpole --algorithm ppo --iterations 50 -o runs/cartpole
idrak reinforce --env cartpole --algorithm dqn --steps 50000 -o runs/cartpole-dqn
```

Image models (classifiers, detectors, segmenters, backbones) come from an image model family, which a plug-in registers
(`-P`); the tool and the library register none, and a family, decoder or head no plug-in registered is refused with its
registry's message. `idrak predict` reads a model folder, a .safetensors or .onnx file and prints classes (`--top`),
boxes (`--decoder`, `--threshold`, `--iou`, `--max`), pixels per class (`-o DIR`: mask PNGs) or features (`-o DIR`:
.npy files); how many images run at once is measured on the device, up to 32 (`--batch N` sets another ceiling). Each
image is read, predicted, written and let go, so any number of them, and of a document's pages, takes the memory of a
few; rows are written in the images' order as they come, and a run that is cut off keeps what it had. What can be
refused (an ending `-o` does not know, a place that cannot be written, options that do not go together, a file no codec
reads) is refused before the first image, and so it is for every command's `-o`. An image damaged further in ends the run
when it is reached; with `--skip-damaged` it is left out, named at the end, and the exit code is 4. `idrak train` reads class
folders, `images/` and `masks/`, or COCO, YOLO and Pascal VOC annotations (`--data-format`), augments on worker
threads (`--augment "flip, rotation(degrees=10)"`), and takes `--loss`, `--matcher`, `--metric` (accuracy, miou, coco,
voc) and `--eval`; a fine-tuned model's weights go to an .ikw that `idrak predict --weights` reads. A photo a phone
stored turned is read upright by its EXIF orientation, in training and in prediction, its boxes and masks with it
(`IDRAK_IMAGE_UPRIGHT=0` reads every image as stored); a photo annotated on its stored pixels is known by the size its
annotations give. `idrak resume` keeps the run's best epoch (`best.ikw`) until a later one is better.

What a detector learns from is settable. `--matcher` picks the rule that gives each true box its candidates:
`task-aligned` (the default, for any head: every object, small or large, the same number of its best candidates in score
and overlap together), `top-k` (by overlap), `hungarian` (one) or `iou-threshold` (every candidate that overlaps it enough;
small objects among large ones need a head that gives its anchors). A run records its matcher in `run.json`, its log and
its package, and `idrak runs show` prints it; `iou-threshold` was the default before, so a run from then goes on with it
when it is resumed, and `--matcher iou-threshold` gives the same weights as then. `--objective "KEY=VALUE, ..."` sets the
rule and the losses (`match-on` the head's anchors or its predictions, the candidates a box gets, the thresholds, the
weights, what the objectness is divided by; the thresholds alone mean `iou-threshold`);
`--decoder-settings` gives the decoder its own keys. `--schedule cosine --warmup 0.03` changes the learning rate over the
run, `--metric-every N` logs the metric while it trains, and `--best map50` keeps the epoch of the best metric instead of
the lowest loss:

```bash
idrak train detector.json -P MyHeads.dll --decoder my-head --data ./coco/train.json --eval ./coco/val.json \
    --objective "candidates=13" --lr 0.003 --schedule cosine --warmup 0.03 --best map50
```

Measured on one detector (1.9 M parameters, 26,496 candidates an image, 32 kinds of shape, the same 2,796 images and 24
epochs, one seed each; map50 on made-up images like the training ones): `iou-threshold` 0.25 at the default rate (0.001,
constant), `task-aligned` 0.85 with `--lr 0.003 --schedule cosine --warmup 0.03`. At 0.001 with that schedule `task-aligned`
did less well than at 0.003 (0.58 against 0.74, both with `objectness-balance=candidates`). The default rate stays the tool's
for every network; for a detector trained from the start try 0.003 with the schedule.

`objectness-balance` says what the confidences' loss is divided by. `task-aligned` divides the objects' part by their number
and the background's by all candidates (`separate`, `auto`'s choice for it), also in the class loss of a head without an
objectness. Dividing both by all candidates (`candidates`) loses large faint objects behind sharp small ones: on made-up
shapes, four seeds, such an object's average precision was 0.07 with `candidates`, 0.60 with `separate` and 0.70 with
`iou-threshold`, and that of all shapes together 0.74, 0.92 and 0.74. Dividing both by the objects (`matched`) keeps them too
(0.43, two seeds) but did worst on images unlike the training ones, and a small network learned badly or not at all with
it on two seeds of five. What is lost against `iou-threshold` is part of the large faint objects' precision; name that one
when they are all a detector looks for.

#### Fine-tuning with `idrak tune`

`idrak tune` trains LoRA and DoRA adapters for any model the library loads (Hugging Face ids, folders, .gguf
files, aliases) on any data `idrak data` reads, then evaluates, chats with and exports them. The base can stay float32 or
bfloat16, or be frozen in the library's int4 or int8 (`-w int4`, `-w int8`): QLoRA-style, a frozen quantized base under
the adapters, but not QLoRA's NF4 with double quantization. Nothing in it is specific
to a model family or an application: a project that needs a tuned model runs it with its data instead of writing its
own tuner. Its commands are `train`, `evaluate`, `chat`, `export`, `download` and `info`; `idrak help tune` lists
every option.

```bash
idrak tune train owner/model "data.csv?user={question}&assistant={answer}" -o adapters/qa --eval-fraction 0.02
idrak tune evaluate adapters/qa "data.csv?user={question}&assistant={answer}" --eval-fraction 0.02
idrak tune chat adapters/qa "a message"
idrak tune export adapters/qa -o merged
```

- **Data.** Conversations train the assistant's turns (OpenAI / Hugging Face messages, ShareGPT, Alpaca, question /
  answer pairs are recognized); text rows train every token. Columns map into a conversation with templates
  (`"data.csv?user={question}&assistant={answer}"`, the spec syntax under Data below), and `-s, --system` adds an
  instruction to conversations without one. `--eval-fraction` holds out part of the data; `evaluate` with the same
  data and fraction scores that part.
- **Fixed answers.** When every answer is one of a known list (labels, yes / no, multiple choice), `evaluate --choices
  a,b,c` (or `--choices auto`: the distinct answers in the data) scores each as the model's answer after the prompt and
  takes the most likely, generating nothing (the library's `AnswerScorer`: each prompt runs once for all its answers).
  It prints accuracy and recall per answer, the base model and the adapter side by side; `-o F.jsonl` writes each
  conversation's answer and every probability, for an application's own reports. `--samples 0` scores all rows.
- **Preference training.** `--loss dpo`, `--loss orpo` or `--loss simpo` trains on preference rows instead of
  conversations: TRL's layouts with a prompt and a chosen and a rejected answer (message lists or strings, or chosen and
  rejected as whole conversations that share their prompt). Only the answers are trained. DPO's reference is the model
  with its adapter disabled, so no second copy is loaded. `--beta` sets DPO's beta (0.1), ORPO's lambda (0.1) or
  SimPO's beta (2), `--margin` SimPO's target margin (1).
- **Optimizer and schedule.** `--optimizer adamw|adam|adamw8bit|sgd` (default adamw; `--weight-decay`, `--momentum`
  for SGD), or `KIND/TYPE` with the moments in any element type that can be read and written (`adamw/bfloat16`,
  `adamw/fp8`, `sgd/int4`: a row of 256 values a float32 scale; small parameters keep float32 moments; a type of fewer
  than 8 bits rounds a small change of a moment away, so it trains more coarsely), `--schedule cosine|linear|constant|wsd` (default cosine; `--warmup` fraction of the steps, `--min-lr`,
  `--decay` for the decay part of warm-up/stable/decay).
- **Adapter type.** `--adapter-type dora` trains DoRA adapters (a magnitude per output on top of LoRA), saved in the
  PEFT format with `use_dora`; `lora` is the default. (`--adapter DIR` names an existing adapter folder.)
- **Long conversations.** A conversation longer than `--max-length` keeps its whole answer: the user message before it
  is shortened (its start kept) rather than the answer cut.
- **Progress.** The steps done, still to do and in total, the epoch and loss, elapsed time and ETA on the progress
  line; notable events (graph recording, FP8 checks, evaluation losses) print above it. Ctrl+C stops after the current
  step and saves the adapter so far.
- **Output.** The adapter in the PEFT format, and `idrak-tuning.json`: the base model as named on the command line,
  the system prompt and the maximum length. Any program can then load the folder (`TuningManifest.Read(folder)
  .LoadModel(folder, device)`), and every `idrak tune` command accepts the adapter folder in place of the model.
- **Speed.** Sequence packing, graph replay of the training step where the backend records graphs, fused LoRA products
  on matrix units (a frozen bfloat16 or 4-bit base read as stored in both directions), the optimizer over every adapter
  matrix in three passes; `--fp8` for the frozen base's forward products (checked against bfloat16 first), `-w int4` /
  `-w int8` for a frozen int4 or int8 base (QLoRA-style, not NF4). `train --time-steps` times a few steps per kernel instead of training.
- **Memory.** Results no backward step reads are released during the forward pass. The activations' ladder, each rung
  at a small cost: feed-forward activations recomputed in the backward pass (`--recompute`), then activations held as
  bfloat16 between the passes (`--bf16-activations`), then activation checkpointing (`--checkpointing`, a third more
  compute); the flags start a run at that rung. Before the first step of each batch shape the tuner estimates each
  rung's device memory from the model's dimensions and the batch, and starts at the first that fits what the device
  reports free, saying so once (`activations: checkpointing from the start (estimated … without, … with, … free …)`);
  a checkpoint keeps the rung, so a resumed run starts there. A step that still runs out of device memory steps down
  and says the estimate was short. `--no-activation-estimate` (`IDRAK_ACTIVATION_ESTIMATE=0`) leaves the ladder alone.
- **Settings files.** `idrak tune init` writes a commented `tune.json` and `idrak suggest --base` one sized to the data
  and the device; `idrak tune --config tune.json` runs it. Its keys are the long options without the dashes, plus
  `command`, `model` and `data`, and an optional `"format": "idrak-tune/1"`; options on the command line win.

### Data

Datasets: `idrak data` reads sources from files, Hugging Face, GitHub, Kaggle, Zenodo and URLs (below); the
subcommands work on local files.

| Command | What it does |
|---|---|
| `idrak data` | Datasets: show, count, download, build, preview, stats, convert, split, mix, text, fonts, synth, audio, mel |
| `idrak data preview` | First rows, columns and their types of a data file (Parquet, JSON Lines, CSV) |
| `idrak data validate` | Check rows against the shape a command expects (chat, preference or table), with the first bad rows |
| `idrak data stats` | Row lengths in characters, words and tokens, a length histogram, and the rows over a context length |
| `idrak data convert` | Convert rows between CSV, JSON Lines and JSON (Parquet is read), and chat layouts to chat rows |
| `idrak data dedupe` | Remove duplicate rows (exact, or near: text compared without case, spacing and punctuation) |
| `idrak data split` | Split rows into train, validation and test files with a seed (stratified by a column with -t) |
| `idrak data sample` | A random (or, with -t, stratified) sample of rows |
| `idrak data mix` | Assemble a training set from several sources with weights (a dataset recipe) |
| `idrak data text` | Random text in a language (pages, lines or words) to draw training pages from |
| `idrak data fonts` | Check fonts for drawing pages: characters, layout features, and shaping against HarfBuzz |
| `idrak data font-sheet` | The blank sheet to write a font on by hand: a cell for each character, as a PDF or page images |
| `idrak data font-from` | Make a font of handwriting or print: a filled sheet, or scans with their text |
| `idrak data font-complete` | Give fonts the characters they lack, in their own look, and report how each was made |
| `idrak data redact` | Remove text, drawings and image pixels under areas of a PDF for real, saved as a clean rewrite |
| `idrak data font-extract` | List the fonts of a PDF, and write its embedded fonts as font files with the characters the document gives them |
| `idrak data audio` | Convert, resample and split sound files into a folder of WAV files with a manifest.jsonl |
| `idrak data mel` | Log-mel features of sound files as .npy (a model's input features), with the options used |
| `idrak data measure` | What real pages are like (PDFs, images, folders of them): fonts, sizes, colours, margins, lines, letters, shapes, scan looks, as a summary and a statistics file; `--compare` says how unlike two sets are |
| `idrak data synth` (`idrak synth`) | Tuning pages drawn from text: each record's answer set as scanned-looking pages (images, or PDFs with `--format pdf` or `pdf-vector`) |

```bash
idrak data show "hf:owner/qa-set?config=main"
idrak data preview train.parquet
idrak data validate chats.jsonl --as chat
idrak data stats chats.jsonl -m qwen
idrak data convert alpaca.json chats.jsonl --as chat
idrak data split chats.jsonl -t label --seed 2
idrak data audio rec/ -o clips --rate 16000 --mono --split silence --min-seconds 3   # manifest.jsonl beside the pieces
idrak data mel talk.wav -o mels --preprocessor ./whisper-small                        # NAME.npy and features.json
idrak data font-sheet -o sheet.pdf --chars latin-digits*3,latin-letters --fonts fonts  # print, write, scan
idrak data font-from scan-1.jpg scan-2.jpg --name "My Hand" -o my-hand.ttf --proof proof.png
idrak data redact report.pdf --text "Project Falcon" -o report-shared.pdf             # every place the words stand, removed
idrak data redact newsletter.pdf --boxes areas.json -o newsletter-public.pdf           # [{"page": 1, "box": [x, y, w, h]}]
idrak data font-extract newsletter.pdf -o newsletter-fonts                             # its embedded fonts as font files
idrak data measure letters/ scans/report.pdf -o letters.json                          # what those pages are like, as a statistics file
idrak data synth letters.txt -o like/pages.jsonl --fonts fonts --format pdf --like letters.json  # pages like those measured
idrak data measure like/pages --compare letters.json                                  # how much of them is not alike, the worst first
idrak data synth letters.txt -o scans/pages.jsonl --fonts fonts --format pdf --scan office  # page images, text hidden over them
idrak data synth letters.txt -o vectors/pages.jsonl --fonts fonts --format pdf-vector --pdf-pages 10
idrak data synth letters.txt -o marked/pages.jsonl --fonts fonts --page watermark=0.9 --watermark-pictures marks  # a pale mark behind the text
idrak data fonts fonts --sets latin,arabic,punctuation                                 # what each font lacks of each set
idrak data font-complete MyHand.ttf --chars latin,arabic -o MyHand-whole.ttf --proof hand.png --report hand.json
idrak data synth letters.txt -o pages.jsonl --fonts fonts --complete latin-digits,arabic-marks   # completed as they are read
```

`idrak data measure` reads every page of the PDFs, images and folders given and says what they are like, so that pages
can be drawn like them. Each measure is a table (`--list` shows them and their columns): `page` says what a page is (an
image, a scan, drawn by software, a mixed page), its size, way and resolution; `fonts` the families, weights, sizes,
colours and widths a document's text is set in, by the characters set in each (its annotations' and form fields' too);
`layout` the margins, columns, lines, the distances between lines and paragraphs, the alignment and which way the text
runs; `paragraphs` where each paragraph stands, its lines and how far the last one runs, its size, weight and colour;
`characters` the scripts, digits and marks; `letters` how tall, heavy, wide and slanted the letters of an image are,
and with `--fonts DIR` which of those fonts they look most like and how sure that is (an image names no font). What cannot
be measured is said to be unknown, with
why and on how many pages; nothing is guessed. The JSON file holds each column's distribution and a number of pages kept
whole (`--keep`), each with how many pages it stands for: what belongs together on a page stays together, and every kind
of page keeps at least one, so a rare kind stays. The file holds numbers and font names only: no text, no picture, and no
file's name unless `--name-files` asks. `--sample 2000` measures that many pages of a large set, chosen by `--seed`; a
damaged file is left out, counted and named on the screen. What could not be measured is said first (fonts, on scans). A pale
picture laid over a page (a watermark) does not make it a scan: only an image that hides what is under it does
(`--image-cover`). A page painted on a picture (a letterhead, a coloured ground) is drawn; one whose writing is in the
picture is a scan with something over it (`--image-writing`). A document may draw its writing as shapes and give no text of
it: its lines and letters are then measured from the page as it looks. A font whose document gives it no name, or one a
program made up for the copy ("F2", "ABCDEF+12"), is named by the program it embeds, else its family is unknown.

`idrak data synth --like letters.json` draws pages like the measured ones: each page takes one of the pages kept whole that
hold text, as often as the pages it stands for, and is laid out as that one was, since what belongs together was measured
together: its size and ground, its margins and columns, the line that stands apart at its head and foot, paragraphs as long
and as far apart, justified or not, as many lines on as much of the page; its kinds of text (headings, coloured or bold
lines, small ones), each in its size and colour and by its share of the text; its rules, tables, boxes, emblems and stamps,
each in its colours, with text in the cells, light on the dark ones, and none across a rule; its pictures, emblems and
machine-read codes, as large, in their two main colours and where they were; its watermarks, as large, as pale and where they
were. The words are the input's, in its order.

- **How the text comes to the pages** (`--flow`): plain text runs on from page to page (`joined`; `auto` for a .txt input) and
  stands where the measured page's paragraphs do: as many lines in each, as wide and as large, the short lines at the head and
  the foot, the full paragraphs between, blocks beside each other, a table's cells. A statistics file without `paragraphs` (an
  older one) gives pages as full, their paragraphs as long on the mean. Empty lines part paragraphs that stay as they are. `lines` keeps every line a paragraph; `off` gives each text a page of its own. `-n` is how often the text is
  gone through. A record's answer (ShareGPT, messages) stays whole on its page, so how full that is follows from it. Without
  `--like`, on `--layout letter` and `plain`, a plain text that needs more than a page goes on to the next pages, each as high as the
  first (`"text_page"` in the manifest, `NAME-2.jpg` the second); one that is a little longer makes its page taller
  (`--page most-height`: one and a half pages unless set); `--flow off` keeps it on one page. The title stands on the first, the
  signature on the last, the header and the footer on each.
- **What is given by hand wins:** `--page size=30`, `--scan`, `--layout`, `--shapes`.
- **What the pages do not have is said, with its share of them:** a font the pages name that is not in `--fonts`, and the one
  most like it by weight, slant, look and width that is drawn instead; what no setting draws yet (free curves); an effect no pixel tells for sure, which is not to say that the measured pages have none;
  a measure the file does not hold.

**Watermarks.** `--page watermark=0.9` gives nine pages in ten a pale mark behind the text or over it, on every layout: one of
the shape profiles `--watermark-shapes` names (`watermark-picture`, `watermark-words`, `watermark-tiles`, or one written:
`"watermark=words,turn=40,tone=0.08,over=on"`). What it shows is `--watermark-pictures`, a picture or a folder of them (a PNG's
clear parts stay clear), else a neutral mark of the library's own shapes and letters; what it says is `--watermark-words "FIRST
WORD:SECOND WORD"`, else a generic word. Pages drawn with `--like` have theirs where, as large and as pale as measured. No word of
the page is hidden by one, and its own words are no part of the page's text.

**Pictures, emblems and codes.** A step `picture` of `--shapes` places a picture under the text, `picture=emblem` a small emblem;
`--pictures` and `--emblem-pictures` give your own, a file or a folder of which one is drawn a time. Without them both are neutral
ones the library draws: areas of colour, hills, bands, or an emblem of rings, shields and stars, in the colours `colors=1f6f4e:c9a227`
(`--like` gives the measured ones) and covering as much of the box as `cover=0.4` says; `edge=top-left` is a decoration that runs out
from that corner or side, and `bleed=on` carries a picture or an area that reaches the edge of the page's shapes on to the paper's own.
`code=bars` and `code=qr` are real machine-read codes (Code 128 and QR, `digits=`, else twelve made up by the seed), drawn as their
standards say: a reader gets the digits back. Every closed shape can be filled, `"circle,fill-color=c0392b,outline=off"`.

**A shape's own colour** is `color=RRGGBB` on any step of `--shapes`: `"box,color=2e7d32"`, `"fill,at=0:0,size=1:0.05,color=c0392b"`;
a grid's filled cells are `filled=head` (or `odd`, `even`, `all`, or rows, columns and cells: `R1:C2:3.4`) with `fill-color` or
`fill-tone`. Text on a dark filling is light. A step says what it draws with `as=NAME`; the steps of one name are one drawing.

**What is on a page, and where,** stands in every page's line of the manifest, whatever its layout, so that the pages can train a
detector of shapes and of text: `"drawn": [{"kind": "emblem", "box": [left, top, width, height]}, {"kind": "paragraph", "box": [...],
"lines": [[...], ...]}, ...]`, in the pixels of the page's image (of a vector document: of the page `width` by `height`).

- **A box ends where the ink does:** a text's from its first letter to its last, line by line in `lines`, not its column; a
  drawing's at its lines. (Until now the letter and plain layouts gave no boxes and their blocks were as wide as their columns: in
  code `PageBlock.Place` keeps that, beside the block's own box, now that of its ink.)
- **A text is called by what it is:** `heading`, `paragraph`, `list-item` (it begins with a number or a bullet), `cell`, `label` (in a
  shape that is no table), `head-line`, `foot-line`, `page-number`, `small-print`, `sign-off`; `name` is the `as=NAME` of the shape
  whose place it stands in.
- **The boxes go with the page's look:** through every step that moves what is on the page (`rotate`, `perspective`, `curl`, `wrinkle`,
  `taped`, `desk`, `stretch`, `pad`, `glyph-jitter`; `fold` only shades it). What a step moved off the image is not told. Where a step
  of your own moves things and cannot say where to (`IImageTransform.Follows`), there are no boxes, and `"drawn_unknown"` names it.
- **The page's number,** where a measured page has one (`--like`), counts on from page to page: a page's place in its document, or
  in its run through the text where each page is a file.

`idrak data measure drawn/ --compare letters.json` (or two statistics files) says how unlike two sets of pages are: one
number a measure with what differs most in it, the worst columns one by one, and one number over all. A column's number is
the share of its weight (its characters, its pages) with no counterpart on the other side: a number has one within the
column's tolerance (`--tolerance` times it), a word only in the same word; 0% is the same, 100% nothing alike. A measure's
number is the mean of its columns', the one over all the mean of the measures' and of the kinds of pages. What one side does
not know is named and not counted.

`idrak data font-complete` gives any font (modern, a hand's, an old one with its own encoding, regular or bold) the
characters asked for that it lacks: `--chars` names character sets (`--list`), characters and ranges, with `-` before
what to take away (`latin,arabic,-currency,U+2022`), `--chars-file` a set of your own and `--text` takes those a text is
written with; every one the library knows unless given. `data fonts --sets`, `data synth --complete` and
`data font-sheet --chars` take the same names and lists.
Each is found in the font under another name, composed from the font's own glyphs, taken from a `--from` donor and
restyled, or drawn from strokes with the font's own pen, heights and slant; every joining form, required ligature and
place for a mark joins the font's layout, and nothing the font has is changed. The table, `--detail` and `--report` say
how every character came to be there, or why it was left out (exit code 1), and `--proof` draws them all, tinted by
how they were made, with lines of text large and small: look at it, drawn glyphs are plain and a donor in the same
style may suit a font better. `--set` and `IDRAK_FONT_COMPLETION` hold the settings.

`idrak data synth` leaves no record out for a character none of its fonts has: a letter any of the fonts has comes
first, and one none has is made to match the page's font, counted on the screen and named in the page's manifest line
(`"made": ["U+2713"]`). A font whose licence forbids changing it keeps its own letters, and what it
lacks is a plain letter of Idrak's own (`"made_unmatched"`): the command says which, and why. `--complete`
completes every font with whole character sets before the first page instead (quicker where the pages need many of
them); `--complete off`, or `IDRAK_FONT_COMPLETION=off`, makes none: a record no font can set is left out.

`idrak data synth --format pdf` writes each page as a scan-like PDF page: its image, look and all, with its text as a
hidden layer on the lines as drawn, so a PDF reader finds and selects it where it shows. `--format pdf-vector` writes
the page as software makes it, before any look: its text as glyphs in its fonts (embedded as subsets) with the text they
stand for, its shapes, rules, emblems and stamps as paths and their words as real text. A page of W x H pixels is
W x H x 72 / `--dpi` points (`IDRAK_DOCUMENT_DPI`, 150). `--pdf-pages N` puts N pages in a file, named after its first
page; each record names its file as its image and the page's index in it, from 0, in `"pages"`. `--writer` picks any
registered document writer, `--pdf-images` and `--pdf-fonts` the image encoding and font embedding
(`IDRAK_DOCUMENT_IMAGE_ENCODING`, `IDRAK_DOCUMENT_EMBED_FONTS`) and `--quality` the JPEG quality
(`IDRAK_DOCUMENT_JPEG_QUALITY`).

**A font of your handwriting.** Print the sheet `idrak data font-sheet` writes, write each character once in its cell
with a dark pen, and scan or photograph the pages, in any order and any way up; `idrak data font-from` finds every
character, traces it and writes the font, which `idrak data synth --fonts` and `idrak data fonts` read like any other.

- What is on the sheet: `--chars latin-letters*2,latin-digits*3,arabic-letters,arabic-marks` (`--list` names the sets;
  `*N` asks for a character N times, and its copies become alternates that drawn text picks from), or `--chars-file` with
  characters of your own (JSON or plain text; give the same file to `font-from`). `--fonts` gives the fonts of the
  labels; a character none of them has is made to look like them (a mark also shown on a letter written with it), or is
  a plain letter of Idrak's own where their licences forbid changing them, and the command says which; one that cannot be made, or any with `IDRAK_FONT_COMPLETION=off`, is labelled by its code.
- How it is printed: `--sheet page=letter,cell=22x26,size=12,guides=0.25` (page, margin, cell, writing size, guides,
  title, note); `-o sheet.pdf` writes vector pages, `-o sheet.png` one image a page (`--dpi`).
- Photographs of the pages and a scanning app's exports, its filter on or off, are read alike, mixed as they come; keep
  all four corner squares in view.
- To write a few letters again, fill in only their boxes on another print of the same page and give it after the others:
  `idrak data font-from page-1.jpg page-2.jpg page-2-again.jpg ...`. The boxes written in it take the place of the same
  boxes before it, the empty ones change nothing, and the command and the report name what was replaced
  (`--again alternates` keeps both copies instead).
- What came of it: the command names the characters left out and why (an empty cell, a cell filled over), `--report FILE.json` lists every page and character, `--proof FILE.png` sets each glyph's own ink beside the
  font's, and `--pages DIR` keeps the straightened pages. A page written on a tablet over the PDF works too, drawn or as
  ink annotations.
- Without a sheet: `--source cells --text FILE` reads characters written apart (digits, printed letters, a table's
  entries) off any page, and `--source words --text FILE --reference FONT` cuts joined writing into its letters. The text
  is the page's, line by line as written, a line of `---` between pages; `--reference` is a font of the same script. Only
  ink that agrees with its text is used, so a wrong text gives no glyphs, and the command says what was left out and why.
  Letters cut out of words are less even than a sheet's and some are left out: prefer the sheet where the writer can fill
  one, and on a page of words write each letter once by itself too: a letter never written alone is shown by one of its
  joined forms, and the command names them.
- Pages of print or typing (`--source words`) give a font of their type: the copies of a letter
  are laid together (those with a dot run into it or a hole full of ink left out), what the scan did is measured and taken
  out, and letters stand as far apart as on the page. Several pages are better than one: a letter shown once or twice comes
  out rough, and the report lists every copy found. `--source-options together=AB:CD` names letters the type sets
  as one piece; `--maker-options copies=typical` takes one copy instead, `most-alternates=N` keeps N more of them, and
  `alternates=off` none. A stroke drawn out between letters (U+0640) is made too.
- Joined letters written one by one in their boxes have long joining strokes at uneven heights. They are shortened to
  what running writing has and made to meet at one height, the letters themselves untouched; `--maker-options
  join-length=0.12` sets how far a stroke reaches (a share of the em), `join-length=written` leaves them as they are.
- Marks written together (a shadda with a vowel mark over it) become one mark of the font. Joined letters run a little
  over each other so no light shows between them; `--maker-options join-overlap=0.03` sets how far (a share of the em;
  `auto` measures it from the strokes' ends).
- A copy that is unlike the others of its character is kept but doubted: `--confidence 0.9` leaves such copies out, and
  `--leave-out` drops characters by name.

#### Data sources and recipes

`idrak data show`, `count`, `download`, `build` and `cache` read sources from files, Hugging Face, GitHub, Kaggle,
Zenodo and URLs and write JSON Lines (one JSON object per line): conversations as `{"messages": [...], "tools": [...]}`
and plain text as `{"text": ...}`, the layout Idrak's fine-tuning, Hugging Face's `datasets` and most training tools
read. A spec is a source with options after `?` (joined with `&`):

| Spec | Source |
|---|---|
| `hf:owner/name?config=main` | A Hugging Face dataset (`config`, `split`, `files`, `max_files`, `revision`) |
| `github:owner/repo[@ref][?files=src/**/*.cs]` | A repository's files as documents |
| `github:owner/repo?files=data/*.jsonl` | Data files in a repository |
| `github:owner/repo?release=latest&asset=*.csv` | Release assets |
| `kaggle:owner/dataset`, `zenodo:123456` | Kaggle and Zenodo datasets |
| `https://host/file.jsonl.gz`, a local file or folder | URLs and local data (JSON Lines, JSON, CSV, text, code, Parquet; compressed or archived) |

Options for any source: `take`, `skip`, `weight`, `columns=a,b`, `text=lines|paragraphs|document`, `documents=true`,
and conversations from columns: `user=...&assistant=...&system=...` (e.g. `user={question}&assistant={answer}`).

```bash
idrak data count "hf:owner/qa-set?config=main" "hf:owner/qa-set?config=main&split=test"
idrak data build "hf:owner/qa-set?config=main&user={question}&assistant={answer}" -o qa.jsonl --eval-fraction 0.02
idrak data show "github:owner/repo?files=src/**/*.cs"
idrak data build recipe.json -o train.jsonl
```

A recipe (also read by `idrak tune` and `idrak data mix`) mixes sources:

```json
{
  "sources": [
    {"source": "hf:owner/qa-set", "config": "main", "user": "{question}", "assistant": "{answer}", "weight": 1, "take": 2000},
    {"source": "hf:owner/instructions", "weight": 2, "take": 4000},
    "my-examples.jsonl?weight=0.5"
  ],
  "system": "You are a helpful assistant.",
  "seed": 1, "min_chars": 20, "eval_fraction": 0.02
}
```

Credentials come from the environment (or `idrak login`): `HF_TOKEN` (or `huggingface-cli login`), `GITHUB_TOKEN`,
`KAGGLE_USERNAME` and `KAGGLE_KEY` (or `~/.kaggle/kaggle.json`), `ZENODO_TOKEN`. Downloads are cached under the
cache folder (`--cache`, the config, `IDRAK_CACHE` or `~/.cache/idrak`), in `downloads/` laid out by source:

```
downloads/huggingface/datasets/<owner>/<name>/<commit>/<path in the repository>
downloads/huggingface/datasets/<owner>/<name>/parquet/<config>/<split>/00000.parquet   (the Hub's Parquet copy)
downloads/github/<owner>/<repo>/<commit>.tar.gz                                     (repository snapshots)
downloads/github/<owner>/<repo>/<commit>/<path>                                     (single files)
downloads/github/<owner>/<repo>/releases/<tag>/<asset>
downloads/kaggle/<owner>/<dataset>/<latest | vN>/<dataset>.zip
downloads/zenodo/<record>/<file>
downloads/urls/<host>/<path>
```

Branches and tags are resolved to their commit first, so new commits are downloaded again rather than read stale.
`idrak data cache` shows the size per source; `idrak data cache --clear` empties it; `download --refresh` fetches
again. The same features are available from code in the `Idrak.Data` library (`DatasetRows`, `HuggingFace`,
`GitHub`, `Kaggle`, `Zenodo`, `ChatRows`, `DatasetSpec`, `DatasetRecipe`).

### Retrieval

A hybrid search index (BM25, and vectors from a model with `-m`) over a folder of text files.

| Command | What it does |
|---|---|
| `idrak rag index` | Chunk a folder's text files and build a search index (BM25, and vectors with --model) |
| `idrak rag search` | The best passages of an index for a query, with scores (no generation) |
| `idrak rag ask` | Answer a question from an index's passages with a chat model, citing them |
| `idrak rag eval` | Retrieval quality of an index (hit rate, MRR) on question/passage pairs |

```bash
idrak rag index ./docs -o docs.idx && idrak rag ask "How do I reset?" --index docs.idx -m qwen
idrak rag search "install on Android" --index docs.idx --top 10 --format md
idrak rag eval --index docs.idx --questions questions.jsonl
```

### Measure

Speed and quality on the chosen device. The kernel benchmarks (`idrak bench` without a model) show each
measurement's first call (`Cold`, what a first token pays) apart from its warm value: the median of the `--repeat`
timed calls after a warm-up that runs rounds until the last few agree within a few percent and the JIT compiles
nothing more, within a budget (`--warmup`, `--warmup-calls`, `--settle`, `--settle-rounds`, `--warmup-round` and
their `IDRAK_BENCH_*` variables). Saved results record the timing method, and `--compare` says when a saved run was
timed another way. When a device's own kernels are unavailable, every operation runs on the host and the numbers are the
CPU's: the results say so, with the reason `idrak devices` gives, and name the operations each measurement ran on the
host (`kernels_unavailable`, `host_fallbacks` and `host_operations` in the JSON and in saved results).
`idrak bench documents` measures the library's document work (opening, text with and without the
layout, text over the cores, images, pages drawn at chosen resolutions, image and vector PDFs written, incremental and
rewritten saves, forms filled, signing and checking) on the sample generator's sets or any folders of PDF files: each
case cold and warm apart, with its time, the managed bytes it allocated and the process's working set at its highest,
the library's `IDRAK_DOCUMENT_*` settings recorded with the limits every run read under (measured from the machine's
memory once, when the bench starts, where no variable sets them). With `--hash` each file's output is hashed: a case
whose runs differ names its files, and `--compare` says when the saved run read under other limits and whether they
explain a changed output. An encrypted output (a fresh random IV every save) is hashed by what it reads back to, after
the run is measured, and each case says how many (`read back: N encrypted`).

| Command | What it does |
|---|---|
| `idrak bench` (`b`) | Speed of a model (tokens per second, GFLOP/s, memory) or of the kernels on a device |
| `idrak bench documents` (`b documents`) | Speed and memory of reading, drawing, writing, editing and signing documents, cold and warm |
| `idrak eval` | Answer metrics of a chat model on held-out conversations (accuracy, exact match, F1) |
| `idrak perplexity` | Perplexity of a text under a model (compare weight formats and fine-tunes) |
| `idrak profile` | Time per layer, operation and kernel of one decoding step |
| `idrak check` | Compare token ids, chat templates, logits and greedy output with a transformers reference |
| `idrak tuning show` | The kernel choices measured on this machine (the tuning caches); --reset clears them |

```bash
idrak b qwen --save laptop && idrak b qwen --compare laptop
idrak b qwen --devices all                     # one table across every device
idrak b --kernels matmul,gemv -d cuda:0 -j     # the kernel benchmarks, without a model
idrak b --devices cpu --warmup 5s --settle 2   # kernels with a longer, stricter warm-up
idrak bench documents --save laptop            # the documents bench on the samples and the large set
idrak b documents --sets ./reports --cases open,text-lines,text-parallel --compare laptop
idrak eval qwen held-out.jsonl --limit 100
idrak perplexity qwen wiki.txt -w int4
```

### Design

`suggest` reads the data, picks the task and writes a network (`network.json`, the builder's JSON), a training
setup (`train.json`) and the data preparation (`prep.json`), or a LoRA setup (`tune.json`) with `--base`, from rules
it explains with `--explain`; `--search N` measures N candidates on the device.

| Command | What it does |
|---|---|
| `idrak suggest` (`sg`) | Design a network and its training setup for a data set |
| `idrak explain` (`x`) | Layers, shapes, parameters, FLOPs and memory of a network.json |
| `idrak viz` | Draw a network.json as text, Mermaid or SVG |

```bash
idrak sg houses.csv -t SalePrice -e -o ./run   # design a network for a CSV, with the reasons
idrak sg ./shapes -n 6 -d vulkan:0             # try 6 CNN variants on the GPU, keep the best
idrak x ./run/network.json                     # parameters, FLOPs, memory
idrak viz ./run/network.json --as mermaid
idrak train ./run/network.json --data houses.csv --config ./run/train.json
```

### Developers

Project templates, the library's tests, ONNX, the generated kernels and telemetry.

| Command | What it does |
|---|---|
| `idrak new` | Writes a new project: console, webapi, rag or plugin |
| `idrak test` | Runs the library's tests from a source checkout |
| `idrak onnx import` | Imports an ONNX model into Idrak layers and saves a model package (.ikm) |
| `idrak onnx export` | Exports a model package (.ikm) or a network JSON to ONNX |
| `idrak onnx check` | Checks an ONNX model: Idrak's import against a round trip and against ONNX Runtime |
| `idrak vlm check` | Compares a vision-language model with a transformers reference folder (`tools/vlm/compare_real.py`): pixels, encoder, image features, logits per position (near-tie or real difference), greedy tokens |
| `idrak kernels` | Which kernel each operation runs on a device: registered, its own, composed, host fallback or none; on a device whose kernels load on first need (`hip:0`'s GCN set, Vulkan's), whether they loaded or why not |
| `idrak kernels dump` | Writes the generated GPU kernels (PTX, SPIR-V, GCN) for debugging; `gcn` writes HIP's kernels as written (virtual registers) and as Idrak's assembler prints them for a target (`--target`, default `hip:0`'s) |
| `idrak trace` | Runs an idrak command with telemetry printed live or written to JSON Lines |
| `idrak demo` | Trains a small built-in sample in seconds on the device, with the speed |
| `idrak shell` | An interactive prompt for idrak commands, with history and completion |

```bash
idrak new plugin MyFormat
idrak test --filter "cli" -d cpu
idrak onnx check model.onnx -d vulkan:0
idrak vlm check ./gemma-ocr --reference ref -d cuda:0 -w bf16        # ref: python tools/vlm/compare_real.py ... --out ref
idrak kernels -d hip:0 --source device                               # HIP's operations on its GCN kernels, and their state
idrak kernels dump gcn -o test-output/kernels                         # gcn/virtual/NAME.s and gcn/TARGET/NAME.s
idrak trace -o train.jsonl --levels training,batches -- train network.json --data houses.csv
idrak demo shapes -d vulkan:0
```

## Arabic messages

`--lang ar` (or `idrak config set lang ar`, or `IDRAK_LANG=ar`) prints the tool's messages in Arabic: `idrak help`
(titles, groups, every command's summary, the common options; a command's own option text stays English), usage
errors, questions, `doctor`, `devices` and the chat's own lines. JSON, CSV and Markdown output are never translated.

Most terminals (Windows' console host, Windows Terminal, VS Code's terminal, xterm, kitty, Alacritty, WezTerm, iTerm2)
draw characters left to right in the order they arrive, so Arabic written as stored shows reversed with its letters
apart. For them the tool shapes Arabic (each letter in its joined form, lam-alef as one ligature) and reorders each
line by the Unicode Bidirectional Algorithm: Arabic reads right to left, English words, numbers and paths inside it
keep their order, and table columns stay aligned. Terminals that do this themselves (GNOME Terminal and other VTE
terminals, Konsole, mlterm, mintty in Git Bash, macOS Terminal) get the text as it is, and so do files and pipes.
`--lang-render` overrides the choice (also the config's `lang-render` and `IDRAK_LANG_RENDER`): `visual` always
reorders, `visual-right` also ends right-to-left lines at the terminal's right edge, `logical` never reorders.

```bash
idrak help --lang ar
idrak doctor --lang ar
idrak devices --lang ar --lang-render visual     # a terminal the tool does not recognize
```

Words in reverse order or letters apart: try `--lang-render visual` (or `logical` if it looked right before). Boxes
instead of letters: the terminal's font has no Arabic; choose one that has (Cascadia Code, Courier New, DejaVu Sans
Mono; the Windows console host's default Consolas has none). `idrak help arabic` has the details.

## Output for scripts

Text goes to the standard output, progress lines and questions to the error output (and only on a terminal), so
pipes stay clean. `--json` prints one document per command, `--format csv` or `--format md` prints the tables (and
name-value results such as `show`, `version`, `doctor` or `eval`) as CSV or Markdown, and `-O FILE` writes the main
output to a file:

```bash
idrak dev -j | jq '.devices[].device'
idrak ls --format csv -O models.csv
idrak b qwen --format md >> results.md
```

Exit codes: 0 success, 1 the operation failed (a failed check, a model that is not cached, a server that does not
answer), 2 a usage error (an unknown option, a missing argument, a question with no terminal to ask on), 4 done, but for
some of what was given, which the command was told to leave out and names (`predict --skip-damaged`). Errors say what to
do next; `IDRAK_TRACE=1` adds the stack.

Files of text and rows may be packed with gzip: every command that reads them looks at what a file holds, not at its name,
and one written as `NAME.jsonl.gz` (or `.csv.gz`, `.txt.gz`) is packed. A name that says another packing (`.zst`, `.bz2`,
`.xz`) is refused before the work. What a long run writes row by row (`predict`, `eval`, `embed`, `batch`) is whole after
every batch, so a run that is cut off keeps what it had.

## Windows: non-ASCII output in PowerShell

On Windows the tool writes UTF-8 to the console for every run (it sets the console's output code page for the run and
restores it after), so Arabic, Chinese or emoji show on the screen. A program that **captures** the output decodes it
itself: PowerShell reads a native command's output (`$a = idrak ...`, `idrak ... | Out-File`, `> file`) with
`[Console]::OutputEncoding`, which is the legacy code page (437, 850, 1252, 1256) unless changed, and turns UTF-8 text
into mojibake. Either set UTF-8 in PowerShell first (once per session, or in `$PROFILE`):

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8          # also what PowerShell sends to a native command's input
```

or let the tool write the file: `idrak run ... -o answer.txt` (the answer, or with `-j` the JSON document) and `-O FILE`
(any command's main output) write UTF-8 without a BOM whatever the console's code page.

## Environment

`idrak env` lists every environment variable the libraries and the tool read, with its value, default and meaning
(`--all` includes unset ones; tokens and keys show only as set). `idrak help env` prints the same reference without
values, and every command's help ends with the variables that affect it.

Setting a variable differs in every shell (`$env:NAME="1"`, `set NAME=1`, `export NAME=1`, `set -x NAME 1`), so
`idrak env set` saves them in the config instead, and every idrak run sets them before it starts, in any terminal.
The programs the tool starts get them too, so `idrak test` runs the tests with them:

```
idrak env set                          # asks: a variable (number, name or part of it; ? lists all), its value
                                       # (Enter takes the suggestion, - removes it), then another or done
idrak env set IDRAK_CUDA_DEBUG 1       # or directly
idrak env set IDRAK_DEVICES cuda:0 --user   # also in the Windows user environment, for programs started without idrak
idrak env                              # the values, and whether each is saved or from the terminal
idrak env unset IDRAK_CUDA_DEBUG
idrak env reset                        # every saved one back to its default (asks; -y, --dry-run, --all-profiles)
```

A variable set in the terminal wins over the saved value; `--config-profile NAME` saves one for a profile only; tokens are
stored by `idrak login`, not here. The most used:

| Variable | Meaning |
|---|---|
| `IDRAK_CACHE` | The cache folder (`--cache` wins) |
| `IDRAK_PACKED_CACHE`, `IDRAK_PACKED_CACHE_DIR` | Whether int8 and int4 weights are kept between loads (default on; `0` or `off`: quantized on every load) and their folder (default `packed` in the cache folder); `--packed-cache` wins |
| `IDRAK_KEEP_PACKED` | Whether weights stored in a format of their own (GGUF block formats such as q4_k, F8 or I8 with scales) stay in it in memory, about the file's size, where the device multiplies it (default on; `0` or `off`: expanded to float32 at load; the same results either way). The load says `weights kept packed: …` or `weights expanded: …` |
| `IDRAK_WEIGHT_PIECE_MB` | How much of a weight is held besides the weight itself while it is read, converted, uploaded or written, in MiB (default 16): a load, a save, an ONNX export, `convert` and `merge` go through a large tensor a piece of this size at a time, never whole. A device that queues smaller uploads is given pieces of that size. Training over packed weights expands at most this much of one at a time, where the device has no kernel that reads it packed |
| `IDRAK_WEIGHT_MAPPING` | Whether a decoder's weights are read in place from the checkpoint's file mapping: `map` (default: a split model's CPU layers and lazily built layers read float32 weights, and formats kept as stored, where the file's pages lie, so the system's page cache holds them once; the same results) or `copy` (every weight copied into memory, as before). The load says `weights mapped: …` |
| `IDRAK_ROW_TABLES` | Where the tables a model reads by rows are held: `file` (the rows a pass needs are read from the checkpoint, which stays open), `memory` (in host memory, in the type `IDRAK_WEIGHT_TYPES` names for the role `memory`, else the file's own) or `auto` (default: in memory when such a type is named and the file stores another, else the file). The load says `token table: …` |
| `IDRAK_DEFAULT_DTYPE` | The element type a run computes in on each device: `auto` (default: what the device computes natively as its backend reports it, bfloat16, else float16, else float32), `float32` (results as before), `bfloat16` (`bf16`) or `float16` (`f16`). A 16-bit run multiplies in its type with float32 sums and chooses its weights among the 16-bit and smaller formats; the load says `element type: bfloat16 on cuda:0 (picked by auto: …)` or `(selected by the user (--dtype))` for each device. `--dtype` (run, serve, ui, tune, pretrain, bench) wins |
| `IDRAK_KV_CACHE_TYPE` | The KV cache format when `--kv` names none: `auto` (default: the run's element type, a bfloat16 cache for a bfloat16 run), `float32`, `bfloat16`, `int8`, a registered format, any element type that can be read and written (`fp8`, `int4`, a plug-in's), or keys and values of two (`fp8/int4`) |
| `IDRAK_AUTO_WEIGHTS_FORMATS` | The formats `-w auto` tries, the largest first, separated by commas: any registered packed format or element type (`bfloat16,fp8,int4`; default `float32,bfloat16,int8,int4`, from bfloat16 down for a bfloat16 checkpoint or a 16-bit run) |
| `IDRAK_WEIGHT_TYPES` | The type each part of a loaded model is stored in, over its one format: rules by role or weight name (`experts=int4_x32; embed=fp8; layers.0.*=float32`; roles `attention`, `mlp`, `experts`, `memory`, `embed`, `head`; the last rule that matches decides) or a policy an app registered (`TypePolicies`). A deferred load encodes them as it places the layers; it refuses the packings made from a whole matrix, `int8` and `int4` (name `int8_x32` or `int4_x32`) |
| `IDRAK_KV_SCRATCH_MB` | The most MiB of cached keys and values a decoding step widens to float32 at once where the cache's type has no attention of its own for the step (rows of different lengths, keys and values of two types; default a sixteenth of the device's free memory) |
| `IDRAK_BLOCK_WRITERS` | The methods values are stored in element types with, by name (`BlockWriters`): a method's name for every type it writes (`generic`), or for one type (`q4_1=generic`), parted by semicolons; `none` leaves only the type's own writing. Not set: each type is written as it says itself, else by the `generic` method, which writes any type it can read. A method that makes no program for devices writes on the CPU, so a device's caches in the type are written there |
| `IDRAK_BLOCK_EFFORT` | How hard such a method searches for the nearest bytes of weights stored to stay (saved, merged, converted, packed at load): `0` its first guess (the fastest), `1` its own search (default), more for a finer one |
| `IDRAK_BLOCK_STEP_EFFORT` | The same for what is written at every step (caches, activations, gradient codes, optimizer state): `0` by default. A finer search makes a longer program for devices: past `IDRAK_BLOCK_PROGRAM_SIZE` the CPU writes for them |
| `IDRAK_BLOCK_PROGRAM_SIZE` | The most instructions of a program a method makes for devices to write a type with (default 16384): a longer one is not made and the CPU writes the type for them; `0`: none |
| `IDRAK_ACTIVATION_TYPE` | The element type a training run holds its activations in where it compresses them (`--bf16-activations`, or the step down when the device runs out of memory; default bfloat16; any type that can be read and written). Steps are recorded as graphs only with a type the device writes and reads itself |
| `IDRAK_CONFIG`, `IDRAK_CONFIG_PROFILE` | The config file and the profile in use |
| `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP` | Backends not looked for |
| `IDRAK_VULKAN_DEFAULT` | A Vulkan GPU may be the default device |
| `IDRAK_MATMUL`, `IDRAK_OFFLOAD`, `IDRAK_LOOKUP_TABLES` | Matrix product precision over the run's element type (bf16, fp16, fp8, fp32); spilling to system memory; where a token table lives (auto, host, device) |
| `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES` | The chunks long-lived GPU blocks share (0: off); each GPU thread's stack |
| `IDRAK_CPU_THREADS`, `IDRAK_CPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_LIMIT_MB` | The most CPU threads (default every core) and the most MiB of tensor memory on the CPU and on each GPU (default unlimited) |
| `IDRAK_DEVICE_MEMORY_LIMITS_MB` | The most MiB on single GPUs, over the limit above for them: `cuda:0=6000,cuda:1=12000` |
| `IDRAK_DEVICE_SHARING`, `IDRAK_MODEL_SHARE` | How models loaded together share a GPU: `turns` (default), `idle`, `none` or a registered policy; and a model's part of it: `priority=1,least=2000,most=6000,keep` (`serve --sharing`, `--share`) |
| `IDRAK_SHARING_MOVE_SHARE`, `IDRAK_SHARING_HOST_COPIES`, `IDRAK_SHARING_IDLE_SECONDS` | The share of time turns may spend moving memory (0.1), whether values stay in system memory once they are back (`keep`, `drop`, auto), and after how long without a request a model leaves the GPU (never) |
| `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE` | MiB kept free on a GPU for the display (default a sixteenth); MiB kept free when offloaded tensors return (an eighth); the share of free memory one operation's working buffers may take (0.5) |
| `IDRAK_PREFILL_CHUNK` | The positions a prompt's pass feeds the model at a time, a long prompt cached piece by piece (default 0: as many as the workspace share of the device's free memory holds) |
| `IDRAK_STATE_SAVES` | How many earlier positions a conversation's cache keeps a copy of its layers' states at, for models whose layers keep a state of the whole sequence (default 2): the next prompt that starts alike goes on from the last one kept; `0`: none |
| `IDRAK_PREFILL_MIN_CHUNK` | The fewest positions a measured piece takes (default 256), so little free memory never makes a long prompt a pass per few positions |
| `IDRAK_MP3_BITRATE`, `IDRAK_MP3_RATE`, `IDRAK_MP3_CHANNELS`, `IDRAK_MP3_QUALITY`, `IDRAK_MP3_LOWPASS`, `IDRAK_MP3_FRAMES_PER_TASK` | the MP3 encoder `speak -o x.mp3` writes with: the bit rate in kbit/s (128 stereo, 64 mono), the rate (the sound's), joint, stereo or mono, the effort a granule (fast, standard, high), the low-pass in Hz, the frames an encoding task takes |
| `IDRAK_AUDIO_CLEAN` | The audio pipeline `transcribe` runs the sound through, files and `--live` (`--audio-clean` wins; `none` turns it off) |
| `IDRAK_FONT_MAPS`, `IDRAK_FONT_MAP_SIDECARS`, `IDRAK_FONT_MAP_DIGITS`, `IDRAK_FONT_MAP_MARKS`, `IDRAK_FONT_MAP_LETTERS` | Legacy fonts (letter forms in the Private Use Area, no shaping tables) used directly: the library's font maps, a `FONT.map.json` beside a font, the digits and combining marks drawn into mapped fonts that lack them, and the letters composed from their own glyphs (each on; `0` or `off` turns it off; `--font-maps` wins in `data synth` and `data fonts`) |
| `IDRAK_FONT_MAP_PAIRS` | The chance (0 to 1; `0.5`) a page drawn in a mapped legacy font joins the font's own letter pairs, drawn per page from its seed (`0` or `off`: never; `--font-maps pairs=` wins) |
| `IDRAK_FONT_MAP_STYLE2`, `IDRAK_FONT_MAP_WORDS` | The chances (0 to 1; `0.5` each) a page drawn in a mapped legacy font writes the font's second style of letter pairs, and the words it draws whole as one glyph, each drawn per page from its seed (`0` or `off`: never; `--font-maps style2=` and `words=` win) |
| `IDRAK_FONT_MAP_ALTERNATES` | The chance (0 to 1; `1`) a page drawn in a font with a hand's alternates (a made font's several fills of a glyph, under its `ALTS` feature) picks among them, one per glyph from the page's seed (`0` or `off`: never; `--font-maps alternates=` wins) |
| `IDRAK_FONT_MAP_SHORT_MARKS` | Which bases take a mapped legacy font's lower marks drawn for short letters: `auto` (the default: bases under the height the font's own lower marks clear, measured per font), a share (0 to 1) of the tall letters' height, or `0` or `off`: never (`--font-maps short-marks=` wins) |
| `IDRAK_FONT_COMPLETION` | Settings of the font completer wherever fonts are completed (a font that stands in on a document's pages, a form field's text, a training page's, a glyph sheet's labels), or `off` for no character made where a command did not ask for it, `KEY=VALUE,...`: `found`, `composed`, `taken`, `drawn`, `symbol`, `anchors`, `rights`, `notdef`, `ends`, `slant`, `pen`, `gap`, `tolerance`, `data`, `threads` (`--set` of `data font-complete` and `--complete-set` of `data synth` win, key by key) |
| `IDRAK_PAGE_MEASURES` | Settings of the page measures `data measure` runs, `MEASURE.KEY=VALUE,...` (`fonts.grey=0.2`; `--list` names them; `--set` wins) |
| `HF_TOKEN`, `HF_ENDPOINT`, `HF_HOME` | The Hugging Face token, hub address and folder |
| `IDRAK_API_KEY` | The key `serve` requires and the client commands send |
| `IDRAK_PORT` | The port `serve` and `ui` listen on and the client commands call (`--port` wins; default 7317) |
| `IDRAK_TRACE`, `NO_COLOR` | Error stacks; no colour |
| `IDRAK_PROFILE`, `IDRAK_PROFILE_OUT`, `IDRAK_PROFILE_FORMAT`, `IDRAK_PROFILE_PROBES` | 1: `--profile` for every command; the file its report is appended to (default the error stream); the report's writer (table, markdown, csv, json); its probes |
| `IDRAK_LANG`, `IDRAK_LANG_RENDER` | The language of the messages; how Arabic reaches the terminal |
| `VK_ICD_FILENAMES`, `DOTNET_GCHeapHardLimit` | The Vulkan driver file and the heap limit a phone needs |

## Inside the tool

- `Program.cs` calls `CommandLine.Run`, which matches the longest run of leading words to a command ("cache info"
  before "cache"), parses the options (long and short forms, `--name=value`, `--` ends the options) and runs it.
  `CommandTable` lists the groups (one file each under `Commands/`, in the order `idrak help` follows).
- A command derives from `Command`: its name (several words for subcommands), aliases, a one-line summary, its usage
  text (the usage line, then "Arguments:", "Options:", "Examples:" and limits or gaps; `Help` adds the common options
  and the environment section), its value options, flags and short forms, and `Run(CommandContext)` returning an exit
  code. A usage error is a `UsageException` (exit code 2); any other exception prints its message and exits with 1.
- `CommandContext` holds the parsed arguments, the common options (`Device`, `CacheFolder`, `Json`, `Format`,
  `Offline`, `Seed`, `Threads`, `Timeout` and `TimeoutToken`, `Plain`, `Quiet`, `Verbose`), the config file and the
  output helpers (`Write`, `Detail`, `Table`, `Fields`, `WriteJson`, `Error`, `Log`).
- `Shared/` holds what several groups use: model arguments and loading (`Models`, `ModelCache`), the network
  (`Http`: downloads with `--offline`, `--timeout`, `--cache` and progress), `Progress` (progress lines and the
  training callback), `Terminal` (colour, questions, `--dry-run`, Ctrl+C), `Units` (sizes, counts, times),
  `EnvironmentVariables` (the variable table), `HelpTopics`, `GenerationSettings`, `ImageFiles`, `RowFiles` and the
  design rules.
- Messages: write a message as `Messages.T("No file {0}.", path)`; the English text is the key, and its Arabic
  translation goes in `Shared/Messages.Arabic.cs` (a test fails for a message without one, and for an entry no longer
  used). `Messages.Begin` sets up the run's language and, for Arabic on a terminal that does not reorder text itself,
  wraps the output in `VisualWriter` (`Shared/VisualText.cs`, on Idrak.Imaging's `Bidi` for the Unicode Bidirectional
  Algorithm and `ArabicPresentationForms` for the shaping, whose tables tools/unicode/make_text_tables.py makes from the
  Unicode Character Database).
- The assembly is named `Idrak.Cli`, not `idrak` (assembly names ignore case, so it would clash with the Idrak
  library); the installed command is still `idrak`. `idrak tune` and `idrak data` keep their own argument parsing
  (`Commands/Train/TuneTool.cs`, `Commands/Data/DataTool.cs`, writing through `Shared/ToolConsole.cs`); `TuneCommand`
  and `DataCommand` turn idrak's options into theirs.
- Tests: `tests/Idrak.Tests` has a CLI group per command group (`Cli*Tests.cs`), all run in-process through
  `CommandLine.Run` with captured output and no network (the hub is a local stand-in; models are the fixtures in
  `tests/Idrak.Tests/data`). They check exit codes, text and JSON, every command's help layout, short forms, the
  environment table against the sources, and that no command, option or help text names a provider:
  `IDRAK_FILTER="cli " IDRAK_DEVICES=cpu dotnet run -c Release --project tests/Idrak.Tests`.
