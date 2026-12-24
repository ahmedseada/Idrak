# The idrak command-line tool: a complete reference

`idrak` is Idrak's one command-line tool. It is the package `Idrak.Cli` (`src/Idrak.Cli`, installed with
`dotnet tool install --global Idrak.Cli`), whose commands live in `src/Idrak.Cli.Commands`, a library any host can run
them from. `src/Idrak.Cli` adds the program and the servers that need ASP.NET Core (`serve`, `ui` and the cluster
dashboard). There is no other command-line program under `src/`: the tuning tool (`TuneTool`) and the dataset tool
(`DataTool`) run inside `idrak` as `idrak tune` and `idrak data`.

This reference was taken from the code: each command's name, aliases, summary and help text (`Name`, `Aliases`,
`Summary`, `Usage`), the options its parser accepts (`ValueOptions`, `Flags`, `ShortForms`), the common options
(`CommandContext`), and the environment table (`EnvironmentVariables.All`). It lists 136 commands in the 13 groups the
tool itself uses. The tool's messages can also be shown in Arabic (`--lang ar`); this reference describes the English
text only. Where the help text names a graphics device generically, this reference names the device kinds (CUDA,
Vulkan or HIP); option and variable names keep their spelling (`--gpu`, `--gpu-memory`, `IDRAK_GPU_MEMORY_LIMIT_MB`).

The companion document [applications.md](applications.md) lists the applications that can be built with the library
and links each one's starting point to its command here.

## Contents

- [How to read this reference](#how-to-read-this-reference)
- [Invocation and parsing](#invocation-and-parsing)
- [Common options](#common-options)
- [Help topics](#help-topics)
- [Exit codes](#exit-codes)
- [Commands by group](#commands-by-group)
  - [Setup and health](#setup-and-health) (20)
  - [Run models](#run-models) (13)
  - [Serve](#serve) (12)
  - [Models](#models) (14)
  - [Voices](#voices) (8)
  - [Audio](#audio) (2)
  - [Train](#train) (15)
  - [Cluster](#cluster) (9)
  - [Data](#data) (18)
  - [Retrieval](#retrieval) (4)
  - [Measure](#measure) (7)
  - [Design](#design) (3)
  - [Developers](#developers) (11)
- [Environment variables](#environment-variables)
- [Help text mismatches](#help-text-mismatches)

## How to read this reference

Each command has one section, in the order `idrak help` lists them, with the same parts:

- **Purpose:** the command's one-line summary, as `idrak help` prints it.
- **Usage:** the usage lines. `UPPER` words are values you give, `[...]` is optional, `a|b` is a choice, `...` repeats.
- **Aliases:** other names that run the same command.
- **What it does:** the command's own description.
- **Arguments:** each positional argument, whether it is required, and what it means.
- **Options:** every option the command's parser accepts besides the common ones: its long and short forms, the value
  it takes (or "flag" when it takes none), its default where the help states one, and what it does. The descriptions
  are the help text's own.
- **Environment variables:** the variables of the environment table that affect the command. Where more than eight
  apply, they are listed by group (as `idrak help COMMAND` does); the [environment table](#environment-variables)
  gives each one's meaning and default. A command's option wins over its variable.
- **Outputs and files:** what the command prints and writes.
- **Examples:** the examples from the command's help.

## Invocation and parsing

```text
idrak COMMAND [arguments] [options]
idrak help [COMMAND | TOPIC]
idrak COMMAND --help
idrak --version
```

How the tool reads a command line (`CommandLine.Parse`):

- The longest run of leading words that names a command selects it (`cache info` before `cache`). A group word alone,
  such as `idrak cache`, lists the group's commands and exits with 2.
- Options and positional arguments then come in any order. An option takes its value as the next argument
  (`--port 8080`) or after `=` (`--port=8080`); a flag takes none, and `--flag=value` is an error.
- A short form is a single dash and one letter (`-p`). The common short forms (`-h`, `-d`, `-j`, `-q`, `-v`, `-P`,
  `-C`, `-O`) mean the same in every command; a command adds its own.
- `--` ends the options: everything after it is positional (used by `cluster sim`, `cluster start` and `trace` to pass
  another command's arguments through).
- `@FILE` is replaced by the file's lines, one argument per line; blank lines and lines starting with `#` are skipped, a
  file may name further `@file`s, and `@@text` stands for the literal argument `@text`. Arguments after `--` are left
  as they are.
- An unknown option, a missing value or a missing argument is a usage error: the tool prints the message and the
  command's usage line and exits with 2.
- The config file (`--config`, `IDRAK_CONFIG`, or `~/.idrak/config.json`) gives defaults; options on the command line
  win. Its keys are `device`, `cache`, `plugins` (a list of paths), `aliases` (NAME: {"model", "kv"}), `lang`,
  `lang-render`, `tokens` (written by `idrak login`, never printed), `profile` and `profiles` (NAME: {keys...}, read
  before the top-level keys; `IDRAK_CONFIG_PROFILE` picks one for a shell).
- Plug-ins: `-P`/`--plugin PATH` (repeatable) or the config's `plugins` list loads an assembly before the command runs.
  The assembly names its plug-ins with `[assembly: IdrakPlugin(typeof(X))]`, `X` an `IIdrakPlugin`; a command walks what
  every plug-in provides (the `-P` assemblies in the order given, then Idrak's own optional packages such as
  `Idrak.Onnx.Runtime`) and takes the first item of the contract it needs. Model families and environment kinds from
  plug-ins come before the tool's own, and a name that no family states is "not registered".
- When `IDRAK_TRACE=1`, a failure also prints the exception's stack.

## Common options

Every command takes these options besides its own; the parser reads them before the command's own.

| Option | Value | What it does |
|---|---|---|
| `-d`, `--device` | `NAME` | cpu, cuda:0, vulkan:1, hip:0 (default: the default device) |
| `-P`, `--plugin` | `PATH` | load an assembly whose plug-ins provide what a command uses (repeatable) |
| `-j`, `--json` | flag | machine-readable output |
| `-q`, `--quiet` | flag | less output; `-v`, `--verbose`: more, and the library's work as it happens (prompt passes, decoding, kernel choices measured, host fallbacks; `IDRAK_VERBOSE`=1) |
| `--cache` | `DIR` | the cache folder (default `IDRAK_CACHE` or ~/.cache/idrak) |
| `-C`, `--config` | `FILE` | the config file (default `IDRAK_CONFIG` or ~/.idrak/config.json) |
| `--log` | `FILE` | also write every line, verbose ones included, to FILE |
| `@FILE` | `@FILE` | read arguments from FILE, one per line (@@text: a literal @text) |
| `-O`, `--output` | `FILE` | write the command's main output to FILE |
| `--format` | `F` | text, json, csv or md (tables) |
| `--columns` | `A,B` | only these table columns, in this order (a header, its start or its number) |
| `--color` | `WHEN` | auto, always or never (`NO_COLOR` still wins); `--plain`: no Unicode or progress line |
| `--offline` | flag | use only what is cached; a download is an error |
| `--threads` | `N` | CPU threads; `--seed` N: one seed for sampling, shuffling and initialization |
| `--timeout` | `D` | give up after a duration (30s, 5m, 1h30m) |
| `--profile` | flag | report where the command's time and memory went, at its end (stderr; `IDRAK_PROFILE_OUT`: a file) |
| `--lang` | `L` | messages in en or ar (config "lang", `IDRAK_LANG`); `--lang-render` auto, visual or logical |
| `-h`, `--help` | flag | this help; idrak `-V`, `--version`: the versions; `idrak help` topics: concept pages |
| `--verbose` | flag | more, and the library's work as it happens (prompt passes, decoding, kernel choices measured, host fallbacks |
| `--plain` | flag | no Unicode or progress line |
| `--seed` | `N` | one seed for sampling, shuffling and initialization |
| `--version` | flag | the versions |

Accepted by the parser: value options `--device`, `--plugin`, `--cache`, `--config`, `--log`, `--threads`, `--seed`, `--format`, `--columns`, `--output`, `--color`, `--timeout`, `--lang`, `--lang-render`; flags `--json`, `--quiet`, `--verbose`, `--help`, `--offline`, `--plain`, `--profile`; short forms `-h` (`--help`), `-d` (`--device`), `-j` (`--json`), `-q` (`--quiet`), `-v` (`--verbose`), `-P` (`--plugin`), `-C` (`--config`), `-O` (`--output`).


## Help topics

`idrak help TOPIC` prints a concept page (`HelpTopics.All`); `idrak help topics` lists them.

| Topic | Also | What it covers |
|---|---|---|
| `devices` | | Device names (`cpu`, `cuda:N`, `vulkan:N`, `hip:N`), the default device, backends and what each device reports |
| `formats` | | KV cache, checkpoint, dataset and tool-call formats |
| `models` | | Model names (hub ids, folders, GGUF, `.ikm`, aliases) and the supported families |
| `plugins` | `plug-ins` | Loading plug-in assemblies, and what their plug-ins provide |
| `config` | | The config file, its keys and profiles |
| `env` | `environment` | Every environment variable Idrak reads (the [environment table](#environment-variables)) |
| `exit-codes` | `exitcodes`, `exit codes` | What the tool's exit codes mean |
| `arabic` | `lang`, `language`, `rtl` | Messages in Arabic (`--lang ar`) and how they are shown right to left in a terminal |
| `audio` | `speech`, `sound` | Sound files, speech recognition and synthesis, voices: the commands |
| `reinforcement` | `rl` | Reinforcement learning: `idrak reinforce` (language models, classic environments, DQN) |

The default device: `-d`/`--device` chooses it for a command and the config's `device` gives a default; otherwise it is
the device whose saved proof runs a model step's work fastest (the CPU among them), else the CPU (no proof recorded, or
`IDRAK_DEVICE_PROOF=off`). Devices a backend can drive but does not list (a software Vulkan driver, a card another
backend already drives) are reached by name only.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | the operation failed (the message says why and what to do next; `IDRAK_TRACE=1` adds the stack); for `idrak doctor`, a check failed; for `idrak report --tests`, a test failed |
| 2 | a usage error: an unknown command or option, a missing argument, or a question with no terminal to ask on (add `--yes`) |
| 3 | not available here: the command needs what the process it runs in does not allow (another program, a network listener, the console's keyboard), as in an app that runs the commands itself |
| 130 | stopped by the process it runs in (an app's Stop) |

Ctrl+C stops long commands cleanly; a second Ctrl+C ends at once.

## Commands by group

The groups and their order are the tool's own (`CommandTable.Groups`, the order of `idrak help`).

### Setup and health

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak doctor`](#idrak-doctor) | `doc` | What works on this machine and what to fix: runtime, backends, devices, caches, disk, environment |
| [`idrak devices`](#idrak-devices) | `dev` | Every device: backend, name, memory, compute units, proof, kernels, types read |
| [`idrak version`](#idrak-version) |  | Versions of the tool, the libraries, the .NET runtime and the device drivers |
| [`idrak report`](#idrak-report) |  | A report (Markdown and JSON) of the machine, devices, drivers, tests and benchmarks |
| [`idrak env`](#idrak-env) | `environment` | Every environment variable Idrak reads: value, default and meaning |
| [`idrak env set`](#idrak-env-set) |  | Save environment variables for every `idrak run`, in any terminal (asks for them, with suggested values) |
| [`idrak env unset`](#idrak-env-unset) |  | Remove environment variables saved by `idrak env set` |
| [`idrak env reset`](#idrak-env-reset) |  | Remove every saved environment variable: all back to their defaults (asks first) |
| [`idrak init`](#idrak-init) |  | Writes the config file: default device, cache folder, model aliases |
| [`idrak cache info`](#idrak-cache-info) |  | Sizes and paths of the caches (models, tuning, kernels, downloads) |
| [`idrak cache clear`](#idrak-cache-clear) |  | Clears one part of the cache (models, tuning, kernels) or all of it |
| [`idrak config get`](#idrak-config-get) |  | Prints a config value (dotted keys, e.g. aliases.qwen.model) |
| [`idrak config set`](#idrak-config-set) |  | Sets a config value (JSON values such as \["a.dll"\] or 4 are kept as JSON) |
| [`idrak config unset`](#idrak-config-unset) |  | Removes a config value |
| [`idrak config list`](#idrak-config-list) |  | Every config value (or a profile's), and the file's path |
| [`idrak completion`](#idrak-completion) |  | Prints a shell completion script (bash, zsh, fish, pwsh) |
| [`idrak update`](#idrak-update) |  | Whether a newer version of the tool exists, and the command to install it |
| [`idrak login`](#idrak-login) |  | Stores a token for the Hugging Face hub, GitHub or Kaggle where the library reads it |
| [`idrak logout`](#idrak-logout) |  | Removes a stored token (Hugging Face hub, GitHub or Kaggle) |
| [`idrak setup android`](#idrak-setup-android) |  | The Android (Termux) setup steps that are safe to automate, then the phone checks |

### Run models

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak chat`](#idrak-chat) | `c` | Interactive chat with a model, streamed with tokens per second |
| [`idrak run`](#idrak-run) | `r` | One answer to a prompt (argument, `--input` file or piped), then exit |
| [`idrak batch`](#idrak-batch) |  | Answers many prompts (JSON Lines) with batched generation, resumable |
| [`idrak compare`](#idrak-compare) |  | The same prompt on two models (or two settings of one), answers side by side with speed |
| [`idrak complete`](#idrak-complete) |  | Raw completion of a text, without the chat template |
| [`idrak embed`](#idrak-embed) |  | Embeddings of lines or files to JSON or .npy |
| [`idrak transcribe`](#idrak-transcribe) |  | Speech to text with a speech recognition model, as text, JSON or subtitles (SRT, WebVTT) |
| [`idrak speak`](#idrak-speak) |  | Text to speech with a text-to-speech model, in its own voice, a speaker or an installed voice |
| [`idrak tokenize`](#idrak-tokenize) |  | Tokens, ids, offsets and type ids of text (`--chat` renders the chat template first, `--count` only counts) |
| [`idrak template`](#idrak-template) |  | The chat template, its tool-call format and a rendered sample conversation with a tool call |
| [`idrak agent`](#idrak-agent) |  | The coding agent: reads, searches, edits files and runs commands in a folder |
| [`idrak tools list`](#idrak-tools-list) |  | The tools an assembly registers: names, descriptions and parameters |
| [`idrak tools test`](#idrak-tools-test) |  | Calls each tool of an assembly with sample arguments and shows the results |

### Serve

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak serve`](#idrak-serve) | `s` | Serve models over the chat API and the OpenAI-style API on one port |
| [`idrak ui`](#idrak-ui) |  | Serve models and open a small web chat page in the browser |
| [`idrak server ps`](#idrak-server-ps) | `ps` | Models of a running server: loaded or not, memory, context, last use |
| [`idrak server stop`](#idrak-server-stop) |  | Stop a running server; open requests finish first |
| [`idrak server load`](#idrak-server-load) |  | Load a model in a running server now, instead of on its first request |
| [`idrak server unload`](#idrak-server-unload) |  | Unload a model from a running server, freeing its memory |
| [`idrak server keys add`](#idrak-server-keys-add) |  | Make an API key for serve (printed once; the config keeps only its hash) |
| [`idrak server keys list`](#idrak-server-keys-list) |  | The API keys serve accepts (names and dates; the keys are not stored) |
| [`idrak server keys rm`](#idrak-server-keys-rm) |  | Remove an API key (servers started afterwards no longer accept it) |
| [`idrak api`](#idrak-api) |  | Call an endpoint of a running server (for scripts and checks) |
| [`idrak ping`](#idrak-ping) |  | Check a running server (Idrak or any compatible one): reachable, APIs, models, latency |
| [`idrak mcp serve`](#idrak-mcp-serve) |  | Serve the tools of an assembly over MCP (standard input/output, or http) |

### Models

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak pull`](#idrak-pull) |  | Download a Hugging Face model or a GGUF file into the cache, with progress and resume |
| [`idrak list`](#idrak-list) | `ls` | Cached models with sizes, formats and last use |
| [`idrak rm`](#idrak-rm) |  | Remove a cached model |
| [`idrak show`](#idrak-show) |  | Family, parameters, layers, context, vocabulary, RoPE, windows, chat template, files and license of a model |
| [`idrak search`](#idrak-search) |  | Search the Hugging Face hub for models Idrak can load |
| [`idrak alias set`](#idrak-alias-set) |  | Give a model (and its weight and KV formats) a short name, kept in the config |
| [`idrak alias list`](#idrak-alias-list) | `alias`, `alias ls` | The model aliases in the config |
| [`idrak alias rm`](#idrak-alias-rm) |  | Remove a model alias from the config |
| [`idrak memory`](#idrak-memory) |  | Memory per KV format at a context length, against each device's memory |
| [`idrak merge`](#idrak-merge) |  | Merge a LoRA or DoRA adapter into the base weights |
| [`idrak inspect`](#idrak-inspect) | `i` | Tensor names, shapes and metadata of a GGUF, safetensors or .ikm file |
| [`idrak verify`](#idrak-verify) |  | Check a cached model's files: sizes, hashes where the hub gives them, readable tensors |
| [`idrak convert`](#idrak-convert) |  | Convert between GGUF and Hugging Face folders |
| [`idrak diff`](#idrak-diff) |  | Which tensors differ between two checkpoints, and by how much |

### Voices

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak voice add`](#idrak-voice-add) |  | Install a person's voice from a few clips of them, with their consent, for `idrak speak` `--voice` |
| [`idrak voice list`](#idrak-voice-list) | `voice ls` | The installed voices: kind, languages, clips and the converter they were made with |
| [`idrak voice show`](#idrak-voice-show) |  | One installed voice: its consent, clips and their agreement, converter and folder |
| [`idrak voice remove`](#idrak-voice-remove) | `voice rm` | Remove an installed voice (its folder: manifest, embedding and kept clips) |
| [`idrak voice export`](#idrak-voice-export) |  | Write an installed voice to a zip (manifest, consent, embedding) for `idrak voice import` |
| [`idrak voice import`](#idrak-voice-import) |  | Install a voice from a zip `idrak voice export` wrote, or from a voice folder |
| [`idrak voice pull`](#idrak-voice-pull) |  | Download a voice folder published on the Hugging Face hub and install it |
| [`idrak voice train`](#idrak-voice-train) |  | Train a voice on a person's recordings (fine-tune a synthesizer, with their consent) and install it |

### Audio

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak audio process`](#idrak-audio-process) |  | Run a sound file through an audio pipeline (filters, dynamics, noise) and write the result |
| [`idrak audio processors`](#idrak-audio-processors) |  | The audio processors a pipeline can name: live or whole recording, and their options |

### Train

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak tune`](#idrak-tune) |  | Fine-tune language models (LoRA, QLoRA, DoRA, DPO/ORPO/SimPO); evaluate, chat, export, download, info |
| [`idrak tune init`](#idrak-tune-init) |  | Write a commented tune.json (model, data, adapter and training settings) for `idrak tune` `--config` |
| [`idrak reinforce`](#idrak-reinforce) |  | Reinforcement learning of a model's adapters: GRPO, PPO, on-policy distillation, DPO, ORPO, SimPO |
| [`idrak train`](#idrak-train) |  | Train a builder JSON network, or fine-tune an image model, on a CSV, image folders or annotated images |
| [`idrak resume`](#idrak-resume) |  | Continue a training run from its last checkpoint (the remaining epochs, or `--epochs` N more) |
| [`idrak runs list`](#idrak-runs-list) | `runs` | Training runs (from their JSON Lines logs): epochs, best epoch and loss, time, status |
| [`idrak runs show`](#idrak-runs-show) |  | One training run: settings, loss curves, epochs, best epoch, time, a cluster run's network share |
| [`idrak runs compare`](#idrak-runs-compare) |  | Training runs side by side: settings, best epoch and loss, time, and their validation curves |
| [`idrak predict`](#idrak-predict) |  | Run a model package (.ikm) or an image model on new rows or images: classes, boxes, masks or features |
| [`idrak package`](#idrak-package) |  | Bundle a network, its weights, scalers and tokenizer from a folder into one model package (.ikm) |
| [`idrak distill`](#idrak-distill) |  | Distil a teacher model into a student: its token probabilities (on the fly or precomputed) or its answers |
| [`idrak create`](#idrak-create) |  | Make a new model from a spec, its weights drawn from a seed, as a checkpoint to pretrain |
| [`idrak create init`](#idrak-create-init) |  | Write a spec file to make a new model from (`idrak create`), every setting explained |
| [`idrak pretrain`](#idrak-pretrain) |  | Train every weight of a model (one made with `idrak create`) on token files and records, in stages |
| [`idrak pretrain init`](#idrak-pretrain-init) |  | Write a pretrain.json (stages, sources and settings) to start a pretraining run from |

### Cluster

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak cluster init`](#idrak-cluster-init) |  | Builds a cluster topology file, asking for each input with a suggestion from this machine |
| [`idrak cluster inspect`](#idrak-cluster-inspect) |  | Shows a topology file: its ranks, its links and the time an all-reduce would take on it |
| [`idrak cluster sim`](#idrak-cluster-sim) |  | Runs training on a simulated cluster: every rank of a topology file in this process |
| [`idrak cluster start`](#idrak-cluster-start) |  | Starts this machine's ranks of a cluster: the command once per rank of its node |
| [`idrak cluster bench`](#idrak-cluster-bench) |  | Measures the bandwidth and latency of every pair of ranks of a cluster, cold and warm apart |
| [`idrak cluster replay`](#idrak-cluster-replay) |  | Replays a simulated run's fault schedule and clock through a step, and reruns the step |
| [`idrak cluster calibrate`](#idrak-cluster-calibrate) |  | Fits each link's bandwidth and latency to a run's or bench's transfers and keeps the profiles |
| [`idrak transports`](#idrak-transports) |  | Every transport the cluster runs may use, its capabilities, and whether it is available here and why |
| [`idrak cluster ui`](#idrak-cluster-ui) |  | Opens the cluster dashboard: set up a topology, start and steer simulated runs, follow real ones |

### Data

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak data`](#idrak-data) |  | Datasets: show, download, build, preview, stats, convert, split, mix, text, fonts, synth, audio, mel, code |
| [`idrak data preview`](#idrak-data-preview) |  | First rows, columns and their types of a data file (Parquet, JSON Lines, CSV) |
| [`idrak data validate`](#idrak-data-validate) |  | Check rows against the shape a command expects (chat, preference or table), with the first bad rows |
| [`idrak data stats`](#idrak-data-stats) |  | Row lengths in characters, words and tokens, a length histogram, and the rows over a context length |
| [`idrak data convert`](#idrak-data-convert) |  | Convert rows between CSV, JSON Lines and JSON (Parquet is read), and chat layouts to chat rows |
| [`idrak data dedupe`](#idrak-data-dedupe) |  | Remove duplicate rows (exact, or near: text compared without case, spacing and punctuation) |
| [`idrak data split`](#idrak-data-split) |  | Split rows into train, validation and test files with a seed (stratified by a column with `-t`) |
| [`idrak data sample`](#idrak-data-sample) |  | A random (or, with `-t`, stratified) sample of rows |
| [`idrak data mix`](#idrak-data-mix) |  | Assemble a training set from several sources with weights (a dataset recipe) |
| [`idrak data text`](#idrak-data-text) |  | Random text in a language (pages, lines or words) to draw training pages from |
| [`idrak data fonts`](#idrak-data-fonts) |  | Check fonts for drawing pages: characters, layout features, and shaping against HarfBuzz |
| [`idrak data redact`](#idrak-data-redact) |  | Remove text, drawings and image pixels under areas of a PDF for real, saved as a clean rewrite |
| [`idrak data synth`](#idrak-data-synth) | `synth` | Tuning pages drawn from text: each record's answer set as scanned-looking pages |
| [`idrak data tokenizer`](#idrak-data-tokenizer) |  | Learn a tokenizer from text files, for a model made from scratch |
| [`idrak data tokens`](#idrak-data-tokens) |  | Encode text files into a token file for pretraining (each document's ids, then a separator) |
| [`idrak data audio`](#idrak-data-audio) |  | Convert, resample and split sound files into a folder of WAV files with a manifest.jsonl |
| [`idrak data mel`](#idrak-data-mel) |  | Log-mel features of sound files as .npy (a model's input features), with the options used |
| [`idrak data code`](#idrak-data-code) |  | Turn a code repository into pretraining rows and proven coding tasks (task families, a manifest) |

### Retrieval

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak rag index`](#idrak-rag-index) |  | Chunk a folder's text files and build a search index (BM25, and vectors with `--model`) |
| [`idrak rag search`](#idrak-rag-search) |  | The best passages of an index for a query, with scores (no generation) |
| [`idrak rag ask`](#idrak-rag-ask) |  | Answer a question from an index's passages with a chat model, citing them |
| [`idrak rag eval`](#idrak-rag-eval) |  | Retrieval quality of an index (hit rate, MRR) on question/passage pairs |

### Measure

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak bench`](#idrak-bench) | `b` | Speed of a model (tokens per second, GFLOP/s, memory) or of the kernels on a device |
| [`idrak bench documents`](#idrak-bench-documents) | `b documents` | Speed and memory of reading, drawing, writing, editing and signing documents, cold and warm |
| [`idrak eval`](#idrak-eval) |  | Answer metrics of a chat model on held-out conversations (accuracy, exact match, F1, error rates) |
| [`idrak score`](#idrak-score) | `perplexity` | Score a text under a model: its perplexity (compare fine-tunes) |
| [`idrak profile`](#idrak-profile) |  | Time per layer, operation and kernel of one decoding step or one prompt pass |
| [`idrak check`](#idrak-check) |  | Compare token ids, chat templates, logits and greedy output with a transformers reference |
| [`idrak tuning show`](#idrak-tuning-show) |  | The kernel choices measured on this machine (the tuning caches); `--reset` clears them |

### Design

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak suggest`](#idrak-suggest) | `sg` | Design a network and its training setup for a data set |
| [`idrak explain`](#idrak-explain) | `x` | Layers, shapes, parameters, FLOPs and memory of a network.json |
| [`idrak viz`](#idrak-viz) |  | Draw a network.json as text, Mermaid or SVG |

### Developers

| Command | Aliases | Purpose |
|---|---|---|
| [`idrak new`](#idrak-new) |  | Writes a new project: console, webapi, rag or plugin |
| [`idrak test`](#idrak-test) |  | Runs the library's tests from a source checkout |
| [`idrak onnx import`](#idrak-onnx-import) |  | Imports an ONNX model into Idrak layers and saves a model package (.ikm) |
| [`idrak onnx export`](#idrak-onnx-export) |  | Exports a model package (.ikm) or a network JSON to ONNX |
| [`idrak onnx check`](#idrak-onnx-check) |  | Checks an ONNX model: Idrak's import against a round trip and against ONNX Runtime |
| [`idrak vlm check`](#idrak-vlm-check) |  | Compares a vision-language model with a transformers reference: pixels, features, logits, tokens |
| [`idrak kernels`](#idrak-kernels) |  | Which kernel each operation runs on a device: its own, composed, host fallback or none |
| [`idrak kernels dump`](#idrak-kernels-dump) |  | Writes the generated CUDA, Vulkan or HIP device kernels (PTX, SPIR-V, GCN) for debugging |
| [`idrak trace`](#idrak-trace) |  | Runs an idrak command with telemetry shown live or written to JSON Lines, or samples its stacks (`--stacks`) |
| [`idrak demo`](#idrak-demo) |  | Trains a small built-in sample in seconds on the device, with the speed |
| [`idrak shell`](#idrak-shell) |  | An interactive prompt for idrak commands, with history and completion |

## Setup and health commands

### idrak doctor

**Purpose:** What works on this machine and what to fix: runtime, backends, devices, caches, disk, environment.

```text
idrak doctor [--android] [--network] [--explain] [--fix [--yes]]
```

**Aliases:** `idrak doc`

**What it does**

Exits with 1 when a check fails; warnings (a backend not installed) leave it at 0.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--android` | flag |  | also the phone checks: the Vulkan driver file (`VK_ICD_FILENAMES`), the CUDA, Vulkan or HIP device device node (/dev/kgsl-3d0) and the .NET heap limit (DOTNET\_GCHeapHardLimit) |
| `--network` | flag |  | also the network: the proxy settings, whether the model hub, the repository API and the package feed answer, and which tokens are set (never their values) |
| `-e`, `--explain` | flag |  | why each check matters |
| `--fix` | flag |  | the exact commands that fix what failed or warned; with `--yes`, the safe ones are done (lines added to ~/.bashrc, or `--rc` FILE) |
| `--rc` | `FILE` | ~/.bashrc | the shell start-up file `--fix` `--yes` adds lines to (default ~/.bashrc) |
| `-y`, `--yes` | flag |  | with `--fix`: do the safe fixes |

The [common options](#common-options) apply as well.

**Environment variables**

103 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_ENDPOINT`, `GITHUB_TOKEN`, `GITHUB_API_URL`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_CONFIG_DIR`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak doctor
idrak doc --android
idrak doctor -e -j
idrak doctor --network
idrak doc --android --fix -y
```

### idrak devices

**Purpose:** Every device: backend, name, memory, compute units, proof, kernels, types read.

```text
idrak devices
```

**Aliases:** `idrak dev`

**What it does**

Lists the CPU and every device of every backend, including devices reached by name only (such as a software Vulkan driver). With `--device`, only that device. Each device but the CPU proves itself as it opens: its operations run on seeded inputs against the CPU's results (`IDRAK_DEVICE_PROOF`), recorded so a warm start reads the record.

Columns: Memory (the device's memory; the CPU: what the process may use), CUs (compute units; the CPU: logical processors), Lanes (subgroup, warp or wavefront size; the CPU: float lanes per vector), Width (threads per workgroup of the kernels, chosen from the device's limits), In a plain run (yes: listed and tested by a plain test run; by name: only when named), Proof (what its proof found: "15 agree", "1 differ: Gather → host" for an operation it refused, "recorded" when read from the record), Kernels (the library's operations it has a kernel of its own for), Types read (the library's stored types its own product reads where they live; the others go through the host), Offload (whether it keeps tensors in system memory when full), Graphs (whether it records work and replays it).

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--prove` | flag |  | run each device's full proof (every case, every type, odd shapes; timed) and list each case with the device's and the CPU's time a call |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak devices
idrak dev -j
idrak devices -d vulkan:0
idrak devices --prove -d cuda:0
```

### idrak version

**Purpose:** Versions of the tool, the libraries, the .NET runtime and the device drivers.

```text
idrak version
```

**What it does**

The drivers are those of every device found (each backend that found none says why).

**Arguments**

None.

**Options**

Only the [common options](#common-options).

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak version
idrak -V
idrak --version -j
```

### idrak report

**Purpose:** A report (Markdown and JSON) of the machine, devices, drivers, tests and benchmarks.

```text
idrak report [--tests] [--bench] [--readme] [-o FILE] [--zip] [--source DIR]
```

**What it does**

Without `--tests` and `--bench` the report has the machine, devices and drivers only. The benchmarks are the kernel products only; model speeds come from `idrak bench`.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--tests` | flag |  | run the library's test list (from a source checkout, on `--device` or every listed device) and add the results; `IDRAK_FILTER` and `IDRAK_TIMEOUT` pass through to the test runner |
| `--bench` | flag |  | time matrix products on each device (GFLOP/s) and add the results |
| `--readme` | flag |  | print the README's tested-on rows for this machine, ready to paste (files only with `-o` or `--zip`) |
| `-o`, `--out` | `FILE` | idrak-report.md, with idrak-report.json beside it | where to write (default idrak-report.md, with idrak-report.json beside it; a .zip name implies `--zip`) |
| `--zip` | flag |  | one .zip with report.md, report.json and the test log |
| `--source` | `DIR` | found from the current folder upwards | the source checkout for `--tests` (default: found from the current folder upwards) |

The [common options](#common-options) apply as well.

**Environment variables**

93 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Tests and diagnostics: `IDRAK_DEVICES`, `IDRAK_FILTER`, `IDRAK_TIMEOUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--out`: where to write (default idrak-report.md, with idrak-report.json beside it; a .zip name implies `--zip`)

**Examples**

```text
idrak report
idrak report --bench -d vulkan:0
idrak report --tests --readme
idrak report --tests --bench --zip -o phone-report.zip
```

### idrak env

**Purpose:** Every environment variable Idrak reads: value, default and meaning.

```text
idrak env [--all] [NAME...]
```

**Aliases:** `idrak environment`

**What it does**

Tokens and keys are shown as set or not set, never their values. From says where a value comes from: the terminal, or saved (`idrak env set` saves variables for every `idrak run`, in any terminal; `idrak env unset` removes them).

*Every variable:*

(the whole environment table: see [Environment variables](#environment-variables))

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | optional | only these variables (e.g. `IDRAK_CACHE`) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--all` | flag |  | also the variables that are not set |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|

Also named in its help: `IDRAK_CACHE`.

**Outputs and files**

- From says where a value comes from: the terminal, or saved (`idrak env set` saves variables for every `idrak run`, in any terminal; `idrak env unset` removes them).

**Examples**

```text
idrak env
idrak env --all -j
idrak env IDRAK_CACHE VK_ICD_FILENAMES
idrak env set
```

### idrak env set

**Purpose:** Save environment variables for every `idrak run`, in any terminal (asks for them, with suggested values).

```text
idrak env set [NAME [VALUE]] [--user] [--config-profile NAME]
```

**What it does**

Saves variables in the config ("env"). Every idrak command sets them before it starts, and the programs it starts (`idrak test`'s test runner, the agent's commands) get them too, the same in PowerShell, cmd, bash, zsh or fish. A variable already set in the terminal wins over the saved value.

With no NAME, it asks: pick a variable (its number, its name or part of it; ? lists all), then its value (Enter takes the suggested one, - removes it), then whether to set another. With NAME and no VALUE, it asks for the value only.

Tokens and keys cannot be saved here (`idrak login` stores them).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | optional | the variable (`idrak help` env lists them) |
| `VALUE` | optional | its value; - or an empty value removes it |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--user` | flag |  | also set it in the Windows user environment, for programs started without idrak (other systems: prints the line for the shell's profile) |
| `--config-profile` | `NAME` |  | save it in the named profile (applies when that profile is in use) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|

Also named in its help: `IDRAK_CUDA_DEBUG`, `IDRAK_DEVICES`, `IDRAK_WINDOW_KERNELS`.

**Outputs and files**

- A variable already set in the terminal wins over the saved value.
- - or an empty value removes it Options: `--user` also set it in the Windows user environment, for programs started without idrak (other systems: prints the line for the shell's profile) `--config-profile` NAME save it in the named profile (applies when that profile is in use) Tokens and keys cannot be saved here (`idrak login` stores them).

**Examples**

```text
idrak env set
idrak env set IDRAK_DEVICES cuda:0
idrak env set IDRAK_CUDA_DEBUG
idrak env set IDRAK_WINDOW_KERNELS 0 --config-profile laptop
idrak env unset IDRAK_CUDA_DEBUG
```

### idrak env unset

**Purpose:** Remove environment variables saved by `idrak env set`.

```text
idrak env unset NAME... [--user] [--config-profile NAME]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME...` | required | the variables to remove from the tool's saved environment |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--user` | flag |  | also remove them from the Windows user environment |
| `--config-profile` | `NAME` |  | remove them from the named profile |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|

Also named in its help: `IDRAK_CUDA_DEBUG`, `IDRAK_DEVICES`, `IDRAK_FILTER`.

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak env unset IDRAK_CUDA_DEBUG
idrak env unset IDRAK_DEVICES IDRAK_FILTER --user
```

### idrak env reset

**Purpose:** Remove every saved environment variable: all back to their defaults (asks first).

```text
idrak env reset [--all-profiles] [--config-profile NAME] [--user] [--yes] [--dry-run]
```

**What it does**

Removes the variables `idrak env set` saved, so each one is back to its default (or to the terminal's value). Lists them and asks first.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--config-profile` | `NAME` |  | only the named profile's saved variables |
| `--all-profiles` | flag |  | the top-level ones and every profile's |
| `--user` | flag |  | also remove them from the Windows user environment |
| `-y`, `--yes` | flag |  | no question |
| `--dry-run` | flag |  | list what would be removed, change nothing |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Removes the variables `idrak env set` saved, so each one is back to its default (or to the terminal's value).
- Options: `--config-profile` NAME only the named profile's saved variables `--all-profiles` the top-level ones and every profile's `--user` also remove them from the Windows user environment `-y`, `--yes` no question `--dry-run` list what would be removed, change nothing Examples:

**Examples**

```text
idrak env reset
idrak env reset -y --user
idrak env reset --all-profiles --dry-run
```

### idrak init

**Purpose:** Writes the config file: default device, cache folder, model aliases.

```text
idrak init [--yes] [--dry-run] [--config-profile NAME]
```

**What it does**

Keys already in the file are kept; the ones asked for are replaced. The file is `--config`, `IDRAK_CONFIG` or ~/.idrak/config.json.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-y`, `--yes` | flag | device and the cache folder doctor finds | no questions: the default device and the cache folder doctor finds |
| `--dry-run` | flag |  | print what would be written, write nothing |
| `--config-profile` | `NAME` |  | write the values into a named profile (e.g. phone) instead of the top level |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

Also named in its help: `IDRAK_CONFIG`.

**Outputs and files**

- Options: `-y`, `--yes` no questions: the default device and the cache folder doctor finds `--dry-run` print what would be written, write nothing `--config-profile` NAME write the values into a named profile (e.g. phone) instead of the top level Keys already in the file are kept; the ones asked for are replaced.

**Examples**

```text
idrak init
idrak init -y
idrak init --yes --config-profile phone -d vulkan:0
```

### idrak cache info

**Purpose:** Sizes and paths of the caches (models, tuning, kernels, downloads).

```text
idrak cache info
```

**What it does**

The cache folder is `--cache`, the config's "cache", `IDRAK_CACHE` or ~/.cache/idrak.

**Arguments**

None.

**Options**

Only the [common options](#common-options).

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_TUNING_CACHE` | on, under the cache folder | 0, false, off or no: measured choices are not kept (CPU, CUDA, HIP, Vulkan and the cluster's); a path: the CUDA and HIP choices' folder, with Vulkan's file vulkan-tuning.tsv (unless `IDRAK_VULKAN_TUNING_CACHE` names one). Processes saving at once both keep their choices (a lock beside each file) |
| `IDRAK_VULKAN_TUNING_CACHE` | follows `IDRAK_TUNING_CACHE` (`<cache>`/vulkan/tuning.tsv) | 0, false, off or no: no Vulkan tuning file; a path: the file, over `IDRAK_TUNING_CACHE` |
| `IDRAK_HIP_KERNEL_CACHE` | `<cache>`/hip/kernels | 0, false, off or no: HIP's kernel set is not kept (assembled at every start); a path: the folder |

Also named in its help: `IDRAK_CACHE`.

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak cache info
idrak cache info -j
idrak cache info --cache /data/idrak
```

### idrak cache clear

**Purpose:** Clears one part of the cache (models, tuning, kernels) or all of it.

```text
idrak cache clear [models|tuning|kernels|all] [--yes] [--dry-run]
```

**What it does**

```text
  models   downloaded models
  tuning   kernel choices measured on each device (measured again at the next run)
  kernels  compiled kernels (compiled again when needed)
  all      the whole cache folder (the default)
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `models\|tuning\|kernels\|all` | optional | what to clear: downloaded models, the kernel choices measured on each device, the compiled kernels, or the whole cache folder (the default) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-y`, `--yes` | flag |  | no question |
| `--dry-run` | flag |  | say what would be deleted, delete nothing |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_TUNING_CACHE` | on, under the cache folder | 0, false, off or no: measured choices are not kept (CPU, CUDA, HIP, Vulkan and the cluster's); a path: the CUDA and HIP choices' folder, with Vulkan's file vulkan-tuning.tsv (unless `IDRAK_VULKAN_TUNING_CACHE` names one). Processes saving at once both keep their choices (a lock beside each file) |
| `IDRAK_VULKAN_TUNING_CACHE` | follows `IDRAK_TUNING_CACHE` (`<cache>`/vulkan/tuning.tsv) | 0, false, off or no: no Vulkan tuning file; a path: the file, over `IDRAK_TUNING_CACHE` |
| `IDRAK_HIP_KERNEL_CACHE` | `<cache>`/hip/kernels | 0, false, off or no: HIP's kernel set is not kept (assembled at every start); a path: the folder |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak cache clear tuning
idrak cache clear --dry-run
idrak cache clear models -y
```

### idrak config get

**Purpose:** Prints a config value (dotted keys, e.g. aliases.qwen.model).

```text
idrak config get KEY [--config-profile NAME]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `KEY` | required | the config key to print (device, cache, plugins, aliases, lang, lang-render, tokens, profile, profiles) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--config-profile` | `NAME` |  | read the named profile (e.g. phone, desktop) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `HOME` | the user's home folder | The folder ~ stands for (the config file, the shell's history); an app with none sets its own |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak config get device
idrak config get aliases.qwen --config-profile phone
```

### idrak config set

**Purpose:** Sets a config value (JSON values such as \["a.dll"\] or 4 are kept as JSON).

```text
idrak config set KEY VALUE [--config-profile NAME]
```

**What it does**

Keys the tool reads: device, cache, plugins (a list of paths), aliases (NAME: `{model, kv}`), profile, serve.port (the port of serve and ui, and of the server the client commands call), and any key another command documents.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `VALUE` | required | text, or JSON when it is a number, true/false, null, an array or an object |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--config-profile` | `NAME` |  | write to the named profile (`idrak config set` profile NAME makes it the one in use) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `HOME` | the user's home folder | The folder ~ stands for (the config file, the shell's history); an app with none sets its own |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak config set device vulkan:0
idrak config set plugins '["./Idrak.Onnx.Runtime.dll"]'
idrak config set device cpu --config-profile phone
idrak config set aliases.qwen.model Qwen/Qwen3-0.6B
```

### idrak config unset

**Purpose:** Removes a config value.

```text
idrak config unset KEY [--config-profile NAME]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `KEY` | required | the config key to remove |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--config-profile` | `NAME` |  | remove it from the named profile instead of the top level |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak config unset device
idrak config unset aliases.qwen
idrak config unset device --config-profile phone
```

### idrak config list

**Purpose:** Every config value (or a profile's), and the file's path.

```text
idrak config list [--config-profile NAME]
```

**What it does**

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--config-profile` | `NAME` |  | only the named profile's values |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak config list
idrak config list --config-profile phone
idrak config list -j
```

### idrak completion

**Purpose:** Prints a shell completion script (bash, zsh, fish, pwsh).

```text
idrak completion bash|zsh|fish|pwsh
```

**What it does**

*Install:*

```text
  bash   echo 'eval "$(idrak completion bash)"' >> ~/.bashrc
  zsh    echo 'eval "$(idrak completion zsh)"' >> ~/.zshrc
  fish   idrak completion fish > ~/.config/fish/completions/idrak.fish
  pwsh   idrak completion pwsh >> $PROFILE
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `bash\|zsh\|fish\|pwsh` | required | the shell to print a completion script for |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--complete` | flag |  | the candidates for the last word (what the scripts call) |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak completion bash
idrak completion --complete -- cache c
```

### idrak update

**Purpose:** Whether a newer version of the tool exists, and the command to install it.

```text
idrak update [--prerelease]
```

**What it does**

Reads the versions published on the package feed (`IDRAK_UPDATE_INDEX` names another list: a URL or a file); `--offline` and `--timeout` apply. Installing stays with dotnet tool update.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--prerelease` | flag |  | also count preview versions |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_UPDATE_INDEX` | the package feed | Where `idrak update` reads the published versions (a URL or a local file; mirrors and tests) |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak update
idrak update --prerelease -j
```

### idrak login

**Purpose:** Stores a token for the Hugging Face hub, GitHub or Kaggle where the library reads it.

```text
idrak login hf|github|kaggle
```

**What it does**

```text
The token is read from piped input or typed without echo, and never printed:
  hf       written to the Hugging Face token file (HF_TOKEN_PATH, or HF_HOME/token: ~/.cache/huggingface/token)
  github   kept in the config as tokens.github; idrak passes it on as GITHUB_TOKEN (the library reads only that)
  kaggle   asks for the user name too; written to kaggle.json (KAGGLE_CONFIG_DIR, or ~/.kaggle)
A token in the environment (HF_TOKEN, GITHUB_TOKEN, KAGGLE_KEY) still wins over the stored one.
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `hf\|github\|kaggle` | required | the service whose token is stored |

**Options**

Only the [common options](#common-options).

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | the saved login | The Hugging Face access token for gated and private models and datasets |
| `HF_TOKEN_PATH` | `<HF_HOME>`/token | The file holding the saved Hugging Face token |
| `HF_HOME` | ~/.cache/huggingface | The Hugging Face folder (its hub cache is searched for models; its token file is read) |
| `GITHUB_TOKEN` | not set | A token for private repositories and higher rate limits (github: data sources) |
| `KAGGLE_USERNAME` | from kaggle.json | The Kaggle account name (kaggle: data sources) |
| `KAGGLE_KEY` | from kaggle.json | The Kaggle API key |
| `KAGGLE_CONFIG_DIR` | ~/.kaggle | The folder holding kaggle.json |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak login hf
echo "$TOKEN" | idrak login github
idrak logout hf
```

### idrak logout

**Purpose:** Removes a stored token (Hugging Face hub, GitHub or Kaggle).

```text
idrak logout hf|github|kaggle [--yes] [--dry-run]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `hf\|github\|kaggle` | required | the service whose stored token is removed |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-y`, `--yes` | flag |  | no question |
| `--dry-run` | flag |  | say what would be removed |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | the saved login | The Hugging Face access token for gated and private models and datasets |
| `HF_TOKEN_PATH` | `<HF_HOME>`/token | The file holding the saved Hugging Face token |
| `HF_HOME` | ~/.cache/huggingface | The Hugging Face folder (its hub cache is searched for models; its token file is read) |
| `GITHUB_TOKEN` | not set | A token for private repositories and higher rate limits (github: data sources) |
| `KAGGLE_USERNAME` | from kaggle.json | The Kaggle account name (kaggle: data sources) |
| `KAGGLE_KEY` | from kaggle.json | The Kaggle API key |
| `KAGGLE_CONFIG_DIR` | ~/.kaggle | The folder holding kaggle.json |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak logout hf
idrak logout kaggle -y
```

### idrak setup android

**Purpose:** The Android (Termux) setup steps that are safe to automate, then the phone checks.

```text
idrak setup android [--yes] [--dry-run] [--rc FILE]
```

**What it does**

Run inside the Ubuntu of proot-distro on the phone (installation/android-termux.md). After `--yes`, run source ~/.bashrc so the current shell has the variables.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-y`, `--yes` | flag |  | add the lines to the shell start-up file (each only once) |
| `--dry-run` | flag | without `--yes` | print the lines, change nothing (the default without `--yes`) |
| `--rc` | `FILE` | ~/.bashrc | the start-up file (default ~/.bashrc) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `VK_ICD_FILENAMES` | the loader's search | The Vulkan loader: which driver (ICD) files to use (needed for Turnip on a phone) |
| `VK_DRIVER_FILES` | the loader's search | The Vulkan loader: the newer name of `VK_ICD_FILENAMES` |

**Outputs and files**

- Options: `-y`, `--yes` add the lines to the shell start-up file (each only once) `--dry-run` print the lines, change nothing (the default without `--yes`) `--rc` FILE the start-up file (default ~/.bashrc) Run inside the Ubuntu of proot-distro on the phone (installation/android-termux.md).

**Examples**

```text
idrak setup android
idrak setup android -y
```

## Run models commands

### idrak chat

**Purpose:** Interactive chat with a model, streamed with tokens per second.

```text
idrak chat MODEL [options]
```

**Aliases:** `idrak c`

**What it does**

MODEL is a Hugging Face id, a model folder, a .gguf file or an alias. Type a message and press Enter; end a line with \\ to continue it on the next. An empty input (Ctrl+D) or /exit ends the chat; Ctrl+C stops an answer.

*Slash commands:*

```text
  /help                 these commands
  /system [TEXT]        show or set the system prompt (/system none removes it)
  /reset                start over (the system prompt stays)
  /save FILE            save the conversation (chat JSON); /load FILE: continue a saved one
  /file FILE            add a text file's content to the next message
  /image FILE           add an image to the next message (a vision-language model)
  /audio FILE           add a sound to the next message (an audio-language model)
  /stats                speed, tokens, context used and memory
  /think on|off|default reasoning mode
  /tools                the tools the model may call
  /set [NAME VALUE]     show or change temperature, top-k, top-p, max-tokens, seed, think
  /copy                 copy the last answer (to the clipboard on a terminal that allows it)
  /retry                answer the last message again
  /exit                 end the chat (also /quit, or Ctrl+D)
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `FORMAT` |  | KV cache format |
| `--context` | `N` | 4096, at most the model's | context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read; one tuned on images (`idrak tune`) brings its trained projector and image preparation too |
| `--history` | `FILE` |  | load the conversation from FILE if it exists, and save it there after every answer |
| `--file` | `FILE` |  | add a text file's content to the first message (repeatable; /file adds more later) |
| `--image` | `FILE` |  | give a vision-language model an image with the first message (repeatable; /image adds more later); turned upright by its EXIF orientation |
| `--grayscale` | flag |  | turn the images grey first (some OCR fine-tunes ask for it; an alias can keep it); the same as the grayscale image transform first |
| `--audio` | `FILE` |  | give an audio-language model a sound with the first message (repeatable; /audio adds more later) |
| `-w`, `--weights` | `TYPE` |  | every projection's weight and the token table written as TYPE by its type's encoder (a built-in type's name: q4\_k, q8\_0, int8, bfloat16, float8\_e4m3, ...; int8 and int16 rows carry a float32 scale a row; the alias's "weights"); kept as its checkpoint stores it when not given |
| `--image-transform` | `P` |  | image transforms run on every image first, in order, as Pillow does them (P such as grayscale,max\_width=1024,contrast=1.5; also max\_height=N, resample=lanczos\|bicubic\| bilinear\|box\|hamming after a size, brightness=F, sharpness=F, autocontrast\[=CUT\], invert, jpeg=Q; for poor scans scale=F, pad=N, equalize, gamma=G, blur=R, unsharp=R, median=N, min\_filter=N, max\_filter=N, binarize\[=T\]); "none" for none; an alias can keep them ("image\_transforms") |
| `--vision-option` | `K=V` |  | an option of the model's vision family for its images (repeatable; the family names the keys it takes and refuses others; Gemma 3's do\_pan\_and\_scan=true adds crops of a tall or wide page); an alias can keep them ("vision\_options") |
| `--mcp` | `SERVER` |  | let the model call an MCP server's tools: an http(s) URL, or a command that starts the server ("npx `-y` some-server"); repeatable |
| `--mcp-token` | `TOKEN` |  | the bearer token sent to http(s) MCP servers (`idrak mcp serve` `--transport` http prints its own) |
| `-s`, `--system` | `TEXT` |  | the system prompt |
| `--temperature` | `T` | 0.6 | sampling temperature (default 0.6; 0 picks the most likely token) |
| `--top-k` | `N` | 20 | sample among the N most likely tokens (default 20; 0 = all) |
| `--top-p` | `P` | 0.95 | nucleus sampling (default 0.95; 1 = off) |
| `--min-p` | `P` | 0 = off | drop tokens less than P times as likely as the best (default 0 = off) sampling not given is the model's own (its generation\_config.json), else these defaults |
| `--max-tokens` | `N` | until the model stops, at most 4096 | longest answer in tokens (default: until the model stops, at most 4096) |
| `--seed` | `N` |  | random seed for reproducible answers (a common option) |
| `--repeat-penalty`, `--repeat-last-n` | `F` | 1 = off | divides the scores of tokens seen in the last  tokens (default 1 = off) |
| `--presence-penalty`, `--frequency-penalty` | `F,` | 0 = off | F subtracted once from each recent token's score, or once per time it was seen (default 0 = off); `--repeat-last-n` N: how far back they look (default 64) |
| `--repeat-stop` | `N` | 0 = off | end the answer when one phrase repeats N times in a row (default 0 = off) |
| `--think` | flag | the model's own | ask for reasoning (shown apart); `--no-think`: suppress it (default: the model's own) |
| `--tools` | `FILE.dll` |  | tools the model may call: the tools an assembly declares (repeatable) |
| `--repeat-last-n` | `N` | 64 | how far back they look (default 64 |
| `--no-think` | flag | the model's own | suppress it (default: the model's own |

The [common options](#common-options) apply as well.

**Environment variables**

114 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_KV_SHARE_PREFIX`, `IDRAK_KV_PAGE_TOKENS`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak chat Qwen/Qwen3-0.6B
idrak c qwen -d vulkan:0 -s "Answer briefly." --history talk.json
idrak chat ./model.gguf --temperature 0 --think
idrak chat qwen --file notes.md --file todo.txt
idrak chat google/gemma-3-4b-it --image scan.jpg
Images stay in the conversation and are read again with each answer (encoded once per turn, not once per
conversation, for now).
```

### idrak run

**Purpose:** One answer to a prompt (argument, `--input` file or piped), then exit.

```text
idrak run MODEL ["prompt"] [options]
```

**Aliases:** `idrak r`

**What it does**

The prompt is the arguments after MODEL, followed by the text of the `--input` files in their order. Piped standard input is the prompt when neither is given; with them it is read only where `-i` - stands, so `cat notes.txt | idrak run MODEL "Summarize" -i -` asks about the notes. The answer streams to the output; `--json` prints one document with the text, the token counts and the speed instead; `-v` adds the figures on the error output, with where the device's memory went (weights by part, image encoder, KV cache, activations at the peak; with `--json`, a "memory" object) and what crossed the bus a token (offloaded weights staged or read in place, activations between the CUDA, Vulkan or HIP device's layers and the CPU's when the model is split; with `--json`, a "bus" object). `--image` gives a vision-language model (Gemma 3 4B and larger) images, before the prompt's text; `--audio` gives an audio-language model sounds, after the images. An encoder-decoder (a folder whose architecture is an encoder-decoder family) answers its source text directly, without a chat template: the generation settings sample its answer (`--temperature` 0: greedy), or `--beams` N searches N beams; images, sounds, `--system`, `--tools`, `--mcp` and `--schema` are for chat models.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |
| `"prompt"` | optional | the prompt: the arguments after MODEL, then the text of the `--input` files; piped standard input when neither is given |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | read (more of) the prompt from FILE (repeatable); - reads piped standard input there (once, at the first -; a file named - is ./-) |
| `-o`, `--out` | `FILE` |  | also write the answer (with `--json`, the JSON document) to FILE as UTF-8 without a BOM, whatever the console's code page (Arabic stays readable when a shell would garble it) |
| `--image` | `FILE` |  | an image for the model to read (PNG, JPEG, BMP, PPM/PGM; repeatable), turned upright by its EXIF orientation |
| `--grayscale` | flag |  | turn the images grey first (some OCR fine-tunes ask for it; an alias can keep it); the same as the grayscale image transform first |
| `--audio` | `FILE` |  | a sound for an audio-language model to hear (WAV, FLAC, MP3, ...: its family decodes it; repeatable) |
| `--image-transform` | `P` |  | image transforms run on every image first, in order, as Pillow does them (P such as grayscale,max\_width=1024,contrast=1.5; also max\_height=N, resample=lanczos\|bicubic\| bilinear\|box\|hamming after a size, brightness=F, sharpness=F, autocontrast\[=CUT\], invert, jpeg=Q; for poor scans scale=F, pad=N, equalize, gamma=G, blur=R, unsharp=R, median=N, min\_filter=N, max\_filter=N, binarize\[=T\]); "none" for none; an alias can keep them ("image\_transforms") |
| `--vision-option` | `K=V` |  | an option of the model's vision family for its images (repeatable; the family names the keys it takes and refuses others; Gemma 3's do\_pan\_and\_scan=true adds crops of a tall or wide page); an alias can keep them ("vision\_options") |
| `-k`, `--kv` | `FORMAT` |  | KV cache format |
| `--context` | `N` | 4096, at most the model's | context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read; one tuned on images (`idrak tune`) brings its trained projector and image preparation too |
| `-w`, `--weights` | `TYPE` |  | every projection's weight and the token table written as TYPE by its type's encoder (a built-in type's name: q4\_k, q8\_0, int8, bfloat16, float8\_e4m3, ...; int8 and int16 rows carry a float32 scale a row; the alias's "weights"); kept as its checkpoint stores it when not given |
| `--device-layers` | `N` |  | decoder layers kept on the CUDA, Vulkan or HIP device when the model does not fit it; the rest are computed by the CPU from system memory (auto: as the CUDA, Vulkan or HIP device's free memory allows; `IDRAK_DEVICE_LAYERS`; `IDRAK_WEIGHT_PLACEMENT` device, split, stream or auto chooses how) |
| `--moe-experts` | `P` | resident when it fits | where a mixture-of-experts model's experts live: resident (all on the CUDA, Vulkan or HIP device), offload (the most used on the CUDA, Vulkan or HIP device, the rest in system memory, copied in when picked) or auto (the default: resident when it fits; `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`=cpu computes cold experts on the CPU) |
| `--schema` | `FILE` |  | ask for JSON matching this JSON schema and check the answer (exit 1 when it is not) |
| `--mcp` | `SERVER` |  | let the model call an MCP server's tools (an http(s) URL or a command; repeatable) |
| `--mcp-token` | `TOKEN` |  | the bearer token sent to http(s) MCP servers (`idrak mcp serve` `--transport` http prints it) |
| `-s`, `--system` | `TEXT` |  | the system prompt |
| `--temperature` | `T` | 0.6 | sampling temperature (default 0.6; 0 picks the most likely token) |
| `--top-k` | `N` | 20 | sample among the N most likely tokens (default 20; 0 = all) |
| `--top-p` | `P` | 0.95 | nucleus sampling (default 0.95; 1 = off) |
| `--min-p` | `P` | 0 = off | drop tokens less than P times as likely as the best (default 0 = off) sampling not given is the model's own (its generation\_config.json), else these defaults |
| `--max-tokens` | `N` | until the model stops, at most 4096 | longest answer in tokens (default: until the model stops, at most 4096) |
| `--seed` | `N` |  | random seed for reproducible answers (a common option) |
| `--repeat-penalty`, `--repeat-last-n` | `F` | 1 = off | divides the scores of tokens seen in the last  tokens (default 1 = off) |
| `--presence-penalty`, `--frequency-penalty` | `F,` | 0 = off | F subtracted once from each recent token's score, or once per time it was seen (default 0 = off); `--repeat-last-n` N: how far back they look (default 64) |
| `--repeat-stop` | `N` | 0 = off | end the answer when one phrase repeats N times in a row (default 0 = off) |
| `--think` | flag | the model's own | ask for reasoning (shown apart); `--no-think`: suppress it (default: the model's own) |
| `--tools` | `FILE.dll` |  | tools the model may call: the tools an assembly declares (repeatable) |
| `--beams` | `N` | 1: the sampler | beam search with N beams (an encoder-decoder; default 1: the sampler) |
| `--length-penalty` | `F` | 1: the mean log-probability | the beams' length penalty (default 1: the mean log-probability; 0: the sum) |
| `--repeat-last-n` | `N` | 64 | how far back they look (default 64 |
| `--no-think` | flag | the model's own | suppress it (default: the model's own |

The [common options](#common-options) apply as well.

**Environment variables**

114 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_KV_SHARE_PREFIX`, `IDRAK_KV_PAGE_TOKENS`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: also write the answer (with `--json`, the JSON document) to FILE as UTF-8 without a BOM, whatever the console's code page (Arabic stays readable when a shell would garble it)
- `--json` prints one document with the text, the token counts and the speed instead;

**Examples**

```text
idrak run Qwen/Qwen3-0.6B "Why is the sky blue?"
cat notes.txt | idrak r qwen "Summarize in three bullets" -i -
idrak run ./model.gguf -i question.txt --temperature 0 --json
idrak run qwen "Extract the name and age: Sara is 31." --schema person.json
idrak run google/gemma-3-4b-it --image scan.jpg --grayscale "Extract the text of this page." -j -o page.json
idrak run ocr --image scan.jpg --image-transform grayscale,max_width=1024,contrast=1.5 -j
idrak run ./encoder-decoder "translate English to German: The house is wonderful." --beams 4
Gap: the library has no JSON-schema constrained sampling yet (a logits processor; plans/done/plug-in.md gap 13), so
--schema gives the schema to the model as an instruction and checks the answer afterwards (it is JSON, has the
required properties and their types) instead of guaranteeing it while generating.
```

### idrak batch

**Purpose:** Answers many prompts (JSON Lines) with batched generation, resumable.

```text
idrak batch MODEL --input prompts.jsonl --out answers.jsonl [options]
```

**What it does**

Each input line is a prompt: a JSON string, `{"prompt": "...", "id": ...}` or `{"messages": [...]}` in the chat layout (a plain text line is a prompt too). Each answer is appended to `--out` as one line with the line's index, its id when given, the prompt, the answer and the figures, as soon as its group is done; run the same command again after an interruption and the lines already answered are skipped.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | the prompts (JSON Lines) |
| `-o`, `--out` | `FILE` |  | the answers (JSON Lines; appended to) |
| `--batch-size` | `N` | 8 | prompts generated together (default 8; 1 when the model cannot batch) |
| `-k`, `--kv` | `FORMAT` |  | KV cache format |
| `--context` | `N` | 4096, at most the model's | context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read |
| `-s`, `--system` | `TEXT` |  | the system prompt |
| `--temperature` | `T` | 0.6 | sampling temperature (default 0.6; 0 picks the most likely token) |
| `--top-k` | `N` | 20 | sample among the N most likely tokens (default 20; 0 = all) |
| `--top-p` | `P` | 0.95 | nucleus sampling (default 0.95; 1 = off) |
| `--min-p` | `P` | 0 = off | drop tokens less than P times as likely as the best (default 0 = off) sampling not given is the model's own (its generation\_config.json), else these defaults |
| `--max-tokens` | `N` | until the model stops, at most 4096 | longest answer in tokens (default: until the model stops, at most 4096) |
| `--seed` | `N` |  | random seed for reproducible answers (a common option) |
| `--repeat-penalty`, `--repeat-last-n` | `F` | 1 = off | divides the scores of tokens seen in the last  tokens (default 1 = off) |
| `--presence-penalty`, `--frequency-penalty` | `F,` | 0 = off | F subtracted once from each recent token's score, or once per time it was seen (default 0 = off); `--repeat-last-n` N: how far back they look (default 64) |
| `--repeat-stop` | `N` | 0 = off | end the answer when one phrase repeats N times in a row (default 0 = off) |
| `--think` | flag | the model's own | ask for reasoning (shown apart); `--no-think`: suppress it (default: the model's own) |
| `--repeat-last-n` | `N` | 64 | how far back they look (default 64 |
| `--no-think` | flag | the model's own | suppress it (default: the model's own |

The [common options](#common-options) apply as well.

**Environment variables**

104 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the answers (JSON Lines; appended to)

**Examples**

```text
idrak batch Qwen/Qwen3-0.6B --input prompts.jsonl --out answers.jsonl
idrak batch qwen -i prompts.jsonl -o answers.jsonl --batch-size 16 --temperature 0
```

### idrak compare

**Purpose:** The same prompt on two models (or two settings of one), answers side by side with speed.

```text
idrak compare MODEL_A MODEL_B ["prompt"] [options]
```

**What it does**

Loads each model in turn (one in memory at a time), answers the prompt with the same settings and seed, and prints both answers with their speed. `MODEL_B` may be the same model as `MODEL_A` with other settings: aliases carry their own `--kv`, and `--kv-b` changes B only. The prompt is the arguments after `MODEL_B`, then the `--input` files in their order. Piped standard input is the prompt when neither is given; with them it is read only where `-i` - stands.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL_A` | required | the first model (a Hugging Face id, a folder, a .gguf file or an alias) |
| `MODEL_B` | required | the second model; may be `MODEL_A` with other settings (an alias with its own `--kv`, or `--kv-b`) |
| `"prompt"` | optional | the prompt: the arguments after `MODEL_B`, then the `--input` files |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | read (more of) the prompt from FILE (repeatable); - reads piped standard input there (once, at the first -; a file named - is ./-) |
| `-k`, `--kv` | `FORMAT` |  | KV cache format of both; `--kv-b` FORMAT: of B only |
| `--context` | `N` | 4096, at most the model's | context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights of both |
| `--width` | `N` | 100 | width of the side-by-side text (default 100; 0 prints the answers one after the other) |
| `-s`, `--system` | `TEXT` |  | the system prompt |
| `--temperature` | `T` | 0.6 | sampling temperature (default 0.6; 0 picks the most likely token) |
| `--top-k` | `N` | 20 | sample among the N most likely tokens (default 20; 0 = all) |
| `--top-p` | `P` | 0.95 | nucleus sampling (default 0.95; 1 = off) |
| `--min-p` | `P` | 0 = off | drop tokens less than P times as likely as the best (default 0 = off) sampling not given is the model's own (its generation\_config.json), else these defaults |
| `--max-tokens` | `N` | until the model stops, at most 4096 | longest answer in tokens (default: until the model stops, at most 4096) |
| `--seed` | `N` |  | random seed for reproducible answers (a common option) |
| `--repeat-penalty`, `--repeat-last-n` | `F` | 1 = off | divides the scores of tokens seen in the last  tokens (default 1 = off) |
| `--presence-penalty`, `--frequency-penalty` | `F,` | 0 = off | F subtracted once from each recent token's score, or once per time it was seen (default 0 = off); `--repeat-last-n` N: how far back they look (default 64) |
| `--repeat-stop` | `N` | 0 = off | end the answer when one phrase repeats N times in a row (default 0 = off) |
| `--think` | flag | the model's own | ask for reasoning (shown apart); `--no-think`: suppress it (default: the model's own) |
| `--kv-b` | `FORMAT` |  | of B only |
| `--repeat-last-n` | `N` | 64 | how far back they look (default 64 |
| `--no-think` | flag | the model's own | suppress it (default: the model's own |

The [common options](#common-options) apply as well.

**Environment variables**

104 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Loads each model in turn (one in memory at a time), answers the prompt with the same settings and seed, and prints both answers with their speed.

**Examples**

```text
idrak compare Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B "Explain recursion in one paragraph"
```

### idrak complete

**Purpose:** Raw completion of a text, without the chat template.

```text
idrak complete MODEL ["text"] [options]
```

**What it does**

Continues the text as written (no chat template, no system prompt); the text is the arguments after MODEL, then the `--input` files in their order. Piped standard input is the text when neither is given; with them it is read only where `-i` - stands. The continuation streams to the output; `--json` prints it with the token counts and speed.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |
| `"text"` | optional | the text to continue as written: the arguments after MODEL, then the `--input` files; piped standard input when neither is given |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | read (more of) the text from FILE (repeatable); - reads piped standard input there (once, at the first -; a file named - is ./-) |
| `--stop` | `TEXT` |  | end at this text (repeatable) |
| `-k`, `--kv` | `FORMAT` |  | KV cache format |
| `--context` | `N` | 4096, at most the model's | context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read |
| `-w`, `--weights` | `TYPE` |  | every projection's weight and the token table written as TYPE, as for run |
| `--temperature` | `T` |  | sampling, as for run; also `--top-k` N, `--top-p` P, `--max-tokens` N and `--seed` N |
| `--top-k` | `N` |  | as the help puts it: also `--top-k` N, `--top-p` P, `--max-tokens` N and `--seed` N |
| `--top-p` | `P` |  | as the help puts it: also `--top-k` N, `--top-p` P, `--max-tokens` N and `--seed` N |
| `--max-tokens` | `N` |  | as the help puts it: also `--top-k` N, `--top-p` P, `--max-tokens` N and `--seed` N |

The [common options](#common-options) apply as well.

**Environment variables**

106 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_KV_SHARE_PREFIX`, `IDRAK_KV_PAGE_TOKENS`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Continues the text as written (no chat template, no system prompt); the text is the arguments after MODEL, then the `--input` files in their order.
- `--json` prints it with the token counts and speed.

**Examples**

```text
idrak complete Qwen/Qwen3-0.6B "def fibonacci(n):"
idrak complete ./model.gguf "Once upon a time" --max-tokens 100 --seed 1
```

### idrak embed

**Purpose:** Embeddings of lines or files to JSON or .npy.

```text
idrak embed MODEL ["text" ...] [options]
```

**What it does**

Each text is embedded as the mean of the model's last hidden states over its tokens, scaled to length 1 (so a dot product is the cosine similarity). Texts are the arguments after MODEL and every line of the `--input` files (or each whole file with `--whole`). Without `--out` the vectors are printed as JSON.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |
| `"text" ...` | optional | texts to embed; every line of the `--input` files is one more (each whole file with `--whole`) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | texts, one per line (repeatable) |
| `--whole` | flag |  | each `--input` file is one text instead of one per line |
| `-o`, `--out` | `FILE` |  | write the vectors: FILE.npy (float32, one row per text) or FILE.json |
| `--max-length` | `N` | 512, at most the model's context | tokens per text (default 512, at most the model's context) |
| `--batch-size` | `N` | 32 | texts per batch (default 32) |
| `--context` | `N` | the model's own | the longest input the model is loaded for (default: the model's own) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: write the vectors: FILE.npy (float32, one row per text) or FILE.json
- Without `--out` the vectors are printed as JSON.

**Examples**

```text
idrak embed Qwen/Qwen3-0.6B "first text" "second text"
idrak embed qwen -i sentences.txt -o vectors.npy
idrak embed ./model.gguf -i ./docs/a.md -i ./docs/b.md --whole -o docs.json
Gap: the library has no pooling head for decoder models trained as embedders (last-token pooling, instruction
prefixes); mean pooling of the hidden states is what this command does.
```

### idrak transcribe

**Purpose:** Speech to text with a speech recognition model, as text, JSON or subtitles (SRT, WebVTT).

```text
idrak transcribe MODEL AUDIO... [options]
idrak transcribe MODEL --live [-|FILE] [options]
idrak transcribe --list-inputs
```

**What it does**

Transcribes each sound file with the model's family (Idrak.Audio.Plugins' families, Whisper and IdrakAudio's; another architecture is not registered), in the order given; a progress line shows the file, the stage and the segment. Sound of any rate and channels is mixed to one and resampled to the model's. Without `-o` the result is printed; with `-o` it is written: a file for one input, else a folder of NAME.txt, .json, .srt or .vtt. `-j` prints one JSON document (every file's text, language, segments and stage times). `-v` adds each file's stage times (the first file cold, the others warm; one file is transcribed again for its warm times) and the device's peak memory. Subtitles take the segments' times, so `--format` srt and vtt ask the model for timestamps.

`--live` transcribes as the sound comes: from the microphone (the system's audio, `--capture` and `--input` to choose; `--list-inputs` shows them), from standard input with - (a recorder's WAV or raw PCM: ffmpeg, arecord, sox), or a FILE streamed through the same path. The live line shows the words heard so far, the uncertain ones last; each segment, ended by a pause, by `--window` or by the end, is printed as a line with its times. Ctrl+C (or `--timeout`) stops the sound: the last segment is finished, then `-o` writes the whole transcript and `-j` prints it.

`--audio-clean` PIPELINE runs the sound through an audio pipeline before the model hears it (`IDRAK_AUDIO_CLEAN` gives one when the option is not given; none turns it off): steps comma-separated, each a processor, its value and KEY=VALUE options after a space ("highpass=80, dehum=50, presence=3, agc"; a JSON array or @FILE too; `idrak audio processors` lists them). A file is cleaned whole before it is read; `--live` cleans the sound as it comes, so a step that needs the whole recording (normalize, trim, denoise, loudness) is refused, naming its live alternative (agc, loudness-live).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a model folder (config.json, weights, tokenizer, preprocessor\_config.json), a hub id in the cache or an alias |
| `AUDIO` | required | sound files (WAV, FLAC, MP3), folders, globs, or - for standard input |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-l`, `--language` | `CODE` | detected by the model when it can | the spoken language (en, ar, ...; default: detected by the model when it can) |
| `--task` | `T` |  | transcribe (default) or translate (into the family's target language) |
| `--timestamps` | flag |  | segments with the model's times |
| `--beam` | `N` | greedy | beams kept while decoding (1, the default: greedy) |
| `--length-penalty` | `P` | 1 | the beam search's length penalty (default 1) |
| `--max-tokens` | `N` | the model's longest | new tokens at most per segment (default: the model's longest) |
| `--chunk-seconds` | `S` | the model's segment length | seconds of sound decoded at a time (default: the model's segment length) |
| `--overlap-seconds` | `S` | 1 | seconds each chunk overlaps the one before with `--chunk-seconds` (default 1) |
| `--no-carry` | flag |  | do not give a chunk's text to the next as its prompt |
| `--prompt` | `TEXT` |  | text given to the model before the first segment (names, spellings) |
| `--temperature` | `T` | greedy or beam | the first decoding's temperature (0, the default: greedy or beam; above 0: sampling) |
| `--fallback` | `T,T...` | 0.2,0.4,0.6,0.8,1.0, as Whisper's own tool | temperatures tried in turn when a segment's text loops (compresses better than `--compression-ratio-threshold`) or the model is unsure of it (mean log-probability under `--logprob-threshold`); default 0.2,0.4,0.6,0.8,1.0, as Whisper's own tool |
| `--no-fallback` | flag |  | decode each segment once (at `--temperature`) |
| `--best-of` | `N` | 5 | samples drawn at a temperature above 0, the likeliest kept (default 5) |
| `--compression-ratio-threshold` | `C` | 2.4 | the text's compression ratio that counts as a loop (default 2.4) |
| `--logprob-threshold` | `L` | `-1` | the mean log-probability under which a decoding is tried again (default `-1`) |
| `--no-speech-threshold` | `P` | 0.6 | leave out a segment the model takes for silence: its no-speech probability above P while unsure of its text (default 0.6; what it writes there is often invented) |
| `--keep-silence` | flag |  | no no-speech check: every segment's text is kept |
| `--batch` | `N` | measured on the device | segments encoded together at most (default: measured on the device) |
| `--memory-fraction` | `F` | 0.5 | the share of the device's free memory a batch of segments may take (default 0.5) |
| `--no-timestamp-rules` | flag | the family's rules over them | the model's raw timestamp choices (default: the family's rules over them) |
| `--no-suppress` | flag | the family's lists of tokens never chosen | the model's raw choices (default: the family's lists of tokens never chosen) |
| `-k`, `--kv` | `FORMAT` |  | the decoder's key/value cache |
| `-o`, `--out` | `FILE\|DIR` |  | write the result: FILE for one input, else a folder of NAME.EXT |
| `--format` | `F` |  | text (default), json, srt or vtt (also taken from `-o` FILE's extension) (a common option) |
| `--no-warm` | flag |  | with `-v`, report the cold times only (one file is not transcribed again) |
| `--audio-clean` | `P` | `IDRAK_AUDIO_CLEAN`, else none | the sound through the audio pipeline P first (default `IDRAK_AUDIO_CLEAN`, else none) |
| `--live` | flag |  | transcribe as the sound comes (the microphone; - for standard input; a FILE streamed) |
| `--capture` | `NAME` | this machine's | the system's audio interface (winmm on Windows, alsa on Linux; default: this machine's) |
| `--input` | `DEVICE` | the system's | the input device: a number or name part from `--list-inputs` (default: the system's) |
| `--input-rate` | `R` |  | the sound's rate in Hz: the rate recorded, or raw PCM's on standard input (16000) |
| `--input-channels`, `--input-rate` | `C` |  | the sound's channels, as  (1) |
| `--input-format` | `F` |  | raw PCM's samples on standard input: s16le (default) or f32le (a WAV header is read) |
| `--step` | `S` |  | seconds of new sound before the segment is read again (1) |
| `--window` | `S` |  | the longest segment in seconds (20) |
| `--silence` | `S` |  | seconds of quiet after speech that end a segment (0.6) |
| `--silence-db` | `D` |  | a frame is quiet this many dB under the loudest heard (35) |
| `--silence-floor-db` | `D` |  | and always under this level, dB of full scale (`-50`) |
| `--min-speech` | `S` |  | seconds of speech a segment needs to be read: a click or a breath is left out (0.3) |
| `--agreement` | `N` |  | readings in a row a word must keep before it is final (2) |
| `--commit` | `NAME` |  | the commit policy (agreement) |
| `--every-step` | flag |  | read every step of the sound even when behind (a recording piped in; a FILE does) |
| `--list-inputs` | flag |  | list the audio interfaces and their input devices, then exit |

The [common options](#common-options) apply as well.

**Environment variables**

105 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_STFT_PATH`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_AUDIO_CLEAN`, `IDRAK_RNNOISE_MODEL`, `IDRAK_FLAC_VERIFY_MD5`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: write the result: FILE for one input, else a folder of NAME.EXT
- Without `-o` the result is printed; with `-o` it is written: a file for one input, else a folder of NAME.txt, .json, .srt or .vtt.
- `-j` prints one JSON document (every file's text, language, segments and stage times).
- The live line shows the words heard so far, the uncertain ones last; each segment, ended by a pause, by `--window` or by the end, is printed as a line with its times.
- Ctrl+C (or `--timeout`) stops the sound: the last segment is finished, then `-o` writes the whole transcript and `-j` prints it.

**Examples**

```text
idrak transcribe ./whisper-small talk.wav
idrak transcribe ./whisper-small lecture.flac -l ar --timestamps -o lecture.srt
idrak transcribe ./whisper-small recordings/ -o texts/ --format vtt -d cuda
idrak transcribe ./whisper-small talk.wav --beam 4 -j -v
cat talk.wav | idrak transcribe ./whisper-small -
idrak transcribe ./whisper-small --live -l ar -o live.srt
ffmpeg -f dshow -i audio="Microphone" -ac 1 -ar 16000 -f s16le - | idrak transcribe ./whisper-small --live -
idrak transcribe ./whisper-small --live talk.wav --step 2
idrak transcribe ./whisper-small noisy.wav --audio-clean "highpass=80, denoise=1.5, normalize=-20"
idrak transcribe ./whisper-small --live --audio-clean "highpass=80, dehum=50, presence=3, agc"
```

### idrak speak

**Purpose:** Text to speech with a text-to-speech model, in its own voice, a speaker or an installed voice.

```text
idrak speak MODEL TEXT|-|--input FILE -o OUT [options]
```

**What it does**

Speaks the text with the model's family (Idrak.Audio.Plugins' families, IdrakAudio's and VITS; another architecture is not registered) and writes the sound with the encoder of OUT's extension: .wav and .mp3 are built in (`IDRAK_MP3_`\* set the MP3 encoder's bit rate, rate, channels and quality). `--voice` names a speaker of the checkpoint or a voice installed with `idrak voice add`; an embedding voice speaks in the model's voice and is converted to the voice's timbre by the converter it was made with (OpenVoice is built in too). `-v` adds the stage times, cold (the first call compiles and loads) and warm (a second call), and the device's peak memory. The library plays no sound: open the file in any player.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a model folder (config.json and its weights), a hub id in the cache or an alias |
| `TEXT` | required | the text (the words after MODEL); - reads it from standard input |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | read the text from FILE (UTF-8) |
| `-o`, `--out` | `FILE` |  | the sound to write (.wav or .mp3) |
| `--voice` | `NAME` |  | a speaker of the checkpoint (`--list-voices`) or an installed voice (`idrak voice list`) |
| `--voice-conversion` | `M` |  | auto (convert an embedding voice with its converter), off (the model's own voice, to compare) or a converter family's name (refused when the voice was made by another) |
| `--tau` | `T` | 0.3 | how loosely the conversion copies the speech's detail (0: deterministic; default 0.3) |
| `--rate` | `R` | 1 | the speaking rate: 2 is twice as fast, 0.5 half as fast (default 1) |
| `--noise` | `X` | the model's | the noise scale of the acoustic latents (0: the same samples every time; default: the model's) |
| `--duration-noise` | `X` | the model's | the noise scale of the durations (0: deterministic; default: the model's) |
| `--vocoder` | `NAME` | the model's own | a vocoder by its name for a model that makes a spectrogram (default: the model's own) |
| `--sample-rate` | `R` | the model's, or the converter's for a converted voice | resample the sound to R Hz (default: the model's, or the converter's for a converted voice) |
| `--split` | `N` | pass | speak sentences in pieces of at most N characters (memory follows the piece; 0: one pass, the default) |
| `--decoder-seconds` | `S` | the model's | the seconds of sound the decoder makes at a time (memory follows the piece, the samples are the same; 0: one pass; default: the model's) |
| `--bits` | `B` |  | the samples written: 16 (default), 24, 32, 8 or float |
| `--audio-clean` | `P` |  | the speech through the audio pipeline P before it is written ("highpass=60, presence=2, loudness=`-16`"; a JSON array or @FILE; `idrak audio processors` lists them) |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |
| `--list-voices` | flag |  | list the checkpoint's speakers and the installed voices, then exit |
| `--no-warm` | flag |  | with `-v`, report the cold call only (no second, warm call) |
| `--seed` | `N` |  | the seed of the noise (the same text and seed give the same sound) (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

112 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_VOICES`, `IDRAK_ESPEAK`, `IDRAK_ESPEAK_VOICE`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_MP3_BITRATE`, `IDRAK_MP3_RATE`, `IDRAK_MP3_CHANNELS`, `IDRAK_MP3_QUALITY`, `IDRAK_MP3_LOWPASS`, `IDRAK_MP3_FRAMES_PER_TASK`, `IDRAK_RNNOISE_MODEL`, `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

Also named in its help: `IDRAK_MP3_`.

**Outputs and files**

- `--out`: the sound to write (.wav or .mp3)
- Speaks the text with the model's family (Idrak.Audio.Plugins' families, IdrakAudio's and VITS; another architecture is not registered) and writes the sound with the encoder of OUT's extension: .wav and .mp3 are built in (`IDRAK_MP3_`\* set the MP3 encoder's bit rate, rate, channels and quality).

**Examples**

```text
idrak speak facebook/mms-tts-eng "Hello, world." -o hello.wav
idrak speak ./mms-tts-ara "مرحبا" -o hello.mp3 -d cuda
idrak speak ./mms-tts-eng "Hi" --voice alex -o alex.wav -v
cat chapter.txt | idrak speak ./mms-tts-eng - --split 400 -o chapter.wav
idrak speak ./vits-vctk --list-voices
idrak speak ./mms-tts-eng "Hello." -o hello.wav --audio-clean "highpass=60, loudness=-16"
```

### idrak tokenize

**Purpose:** Tokens, ids, offsets and type ids of text (`--chat` renders the chat template first, `--count` only counts).

```text
idrak tokenize MODEL ["text"] [options]
```

**What it does**

The text is the arguments after MODEL, then the `--input` files in their order. Piped standard input is the text when neither is given; with them it is read only where `-i` - stands. Only the tokenizer is read, not the weights. Without `--offsets`, `--pair`, `--special`, `--max-length` and `--truncation`, the tokens are the tokenizer's plain encoding (no special tokens, not cut).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias (only its tokenizer is read) |
| `"text"` | optional | the text: the arguments after MODEL, then the `--input` files; piped standard input when neither is given |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | read (more of) the text from FILE (repeatable); - reads piped standard input there (once, at the first -; a file named - is ./-) |
| `--chat` | flag |  | render the text as a user message in the model's chat template (with the assistant's turn opened) and tokenize that |
| `-s`, `--system` | `TEXT` |  | with `--chat`: a system message first |
| `--count` | flag |  | print only the number of tokens |
| `--offsets` | flag |  | show where each token comes from: its UTF-16 start and end in its text, and the text it covers (a special token covers none) |
| `--pair` | `TEXT` |  | encode TEXT as the second text of a pair; shows each token's type id and sequence (0 for the text, 1 for the pair, `-1` for a special token) |
| `--special` | flag | none are added, as a chat template writes its own | add the tokenizer's special tokens where its post-processor puts them (\[CLS\] ... \[SEP\], `<s>` ... `</s>`); by default none are added, as a chat template writes its own |
| `--max-length` | `N` | not cut | cut the encoding to N tokens, special tokens included (default: not cut); the tokenizer.json's own truncation and padding are not applied |
| `--truncation` | `S` |  | with `--max-length`, which text loses tokens: longest\_first (default), only\_first or only\_second |

The [common options](#common-options) apply as well.

**Environment variables**

20 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak tokenize Qwen/Qwen3-0.6B "Hello, world"
idrak tokenize qwen --chat -s "Be brief." "Hi"
cat essay.txt | idrak tokenize ./model.gguf --count
idrak tokenize ./bert-base-uncased "Hello, World!" --pair "Second" --special
idrak tokenize ./t5-small "Hello, world" --offsets --max-length 8
```

### idrak template

**Purpose:** The chat template, its tool-call format and a rendered sample conversation with a tool call.

```text
idrak template MODEL [options]
```

**What it does**

Prints the template's source, its stop sequences and reasoning tags, then a sample conversation (system, user, a tool call, its result, the answer) rendered by the template. Only the tokenizer files are read, not the weights.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias (only its tokenizer files are read) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--source` | flag |  | print only the template's source |
| `--think` | flag | the template's own default | render the sample with reasoning on (default: the template's own default) |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Options: `--source` print only the template's source `--think` render the sample with reasoning on (default: the template's own default) Examples:

**Examples**

```text
idrak template Qwen/Qwen3-0.6B
idrak template ./model.gguf --source > template.jinja
idrak template qwen --json
```

### idrak agent

**Purpose:** The coding agent: reads, searches, edits files and runs commands in a folder.

```text
idrak agent MODEL ["task"] [options]
```

**What it does**

The model works in the folder (`--workspace`, default the current one) with the coding tools: list\_files, read\_file, search, edit\_file, write\_file and run\_command (allowlisted programs started without a shell: git and the coding languages' build and test runners, such as dotnet, npm, tsc; `--commands` or `IDRAK_AGENT_COMMANDS` names others, such as node; paths cannot leave the folder, nor follow a link out of it). Commands run in the sandbox `--sandbox` names (`IDRAK_SANDBOX`, default process: a plain process with your rights, nothing isolated, said in the first line; container runs each in Docker or Podman, for a model you do not trust). The coding languages (Idrak.Text.Plugins' C\#, TypeScript, Angular and Python) set the programs, the folders skipped and the prompt's build and test commands (`--languages`: all, detected or names; a folder no chosen language detects gets a note). With a task it works on it and exits; without one it reads tasks line by line, as chat does, keeping the conversation (/exit ends). Every command the model wants to run, every file it wants to write or edit and every call of a `--tools` tool is shown and asked about (y to go on) unless `--yes` is given; without a terminal and without `--yes`, they are refused. Calls the model writes as text (markdown json fences, JSON in its prose) naming an offered tool are read and run unless `--strict-calls` is given; a reply that looks like calls none of which can be read gets a correction showing the template's call format, at most `--nudges` in a row, then the task ends saying so.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |
| `"task"` | optional | the task for the agent; without it the agent asks for tasks interactively |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--workspace` | `DIR` | the current folder | the folder to work in (default: the current folder) |
| `-y`, `--yes` | flag |  | run commands, write files and call `--tools` tools without asking |
| `--sandbox` | `NAME` | a plain process | where commands run: process (a plain process, the default) or container (Docker or Podman; `IDRAK_SANDBOX`) |
| `--commands` | `LIST` | `IDRAK_AGENT_COMMANDS`, else the languages' build and test runners and git | the programs commands may start, such as dotnet,npm,node,git (default: `IDRAK_AGENT_COMMANDS`, else the languages' build and test runners and git) |
| `--read-only` | flag |  | only the reading tools (no edits, writes or commands) |
| `--rounds` | `N` | 40 | model replies allowed per task (default 40) |
| `--nudges` | `N` | 2 | corrections in a row for calls that could not be read (default 2; 0: none) |
| `--strict-calls` | flag |  | read calls only as the chat template writes them, not from fences or bare JSON |
| `--languages` | `LIST` | `IDRAK_CODING_LANGUAGES`, else all | the coding languages: all, detected, none or names such as csharp,typescript (default: `IDRAK_CODING_LANGUAGES`, else all) |
| `-k`, `--kv` | `FORMAT` |  | KV cache format |
| `--context` | `N` | 4096, at most the model's | context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read |
| `-s`, `--system` | `TEXT` |  | instructions instead of the agent's own |
| `--temperature` | `T` | 0.6 | sampling temperature (default 0.6; 0 picks the most likely token) |
| `--top-k` | `N` | 20 | sample among the N most likely tokens (default 20; 0 = all) |
| `--top-p` | `P` | 0.95 | nucleus sampling (default 0.95; 1 = off) |
| `--min-p` | `P` | 0 = off | drop tokens less than P times as likely as the best (default 0 = off) sampling not given is the model's own (its generation\_config.json), else these defaults |
| `--max-tokens` | `N` | until the model stops, at most 4096 | longest answer in tokens (default: until the model stops, at most 4096) |
| `--seed` | `N` |  | random seed for reproducible answers (a common option) |
| `--repeat-penalty`, `--repeat-last-n` | `F` | 1 = off | divides the scores of tokens seen in the last  tokens (default 1 = off) |
| `--presence-penalty`, `--frequency-penalty` | `F,` | 0 = off | F subtracted once from each recent token's score, or once per time it was seen (default 0 = off); `--repeat-last-n` N: how far back they look (default 64) |
| `--repeat-stop` | `N` | 0 = off | end the answer when one phrase repeats N times in a row (default 0 = off) |
| `--think` | flag | the model's own | ask for reasoning (shown apart); `--no-think`: suppress it (default: the model's own) |
| `--tools` | `FILE.dll` |  | tools the model may call: the tools an assembly declares (repeatable) |
| `--repeat-last-n` | `N` | 64 | how far back they look (default 64 |
| `--no-think` | flag | the model's own | suppress it (default: the model's own |

The [common options](#common-options) apply as well.

**Environment variables**

124 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_KV_SHARE_PREFIX`, `IDRAK_KV_PAGE_TOKENS`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Command sandbox: `IDRAK_SANDBOX`, `IDRAK_SANDBOX_PROGRAM`, `IDRAK_SANDBOX_IMAGE`, `IDRAK_SANDBOX_NETWORK`, `IDRAK_CODING_LANGUAGES`, `IDRAK_AGENT_COMMANDS`, `IDRAK_WRITE_POLICY`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- Tests and diagnostics: `PATH`, `PATHEXT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`
- Set for the coding tools' commands: `DOTNET_CLI_TELEMETRY_OPTOUT`, `DOTNET_NOLOGO`, `DOTNET_SKIP_FIRST_TIME_EXPERIENCE`, `CI`, `FORCE_COLOR`, `NG_CLI_ANALYTICS`, `npm_config_yes`, `npm_config_fund`, `npm_config_audit`

**Outputs and files**

- Every command the model wants to run, every file it wants to write or edit and every call of a `--tools` tool is shown and asked about (y to go on) unless `--yes` is given; without a terminal and without `--yes`, they are refused.
- Calls the model writes as text (markdown json fences, JSON in its prose) naming an offered tool are read and run unless `--strict-calls` is given; a reply that looks like calls none of which can be read gets a correction showing the template's call format, at most `--nudges` in a row, then the task ends saying so.
- Options: `--workspace` DIR the folder to work in (default: the current folder) `-y`, `--yes` run commands, write files and call `--tools` tools without asking `--sandbox` NAME where commands run: process (a plain process, the default) or container (Docker or Podman;

**Examples**

```text
idrak agent Qwen/Qwen3-8B "Add a unit test for Parse" --workspace ./src
idrak agent qwen -y --context 16384
```

### idrak tools list

**Purpose:** The tools an assembly registers: names, descriptions and parameters.

```text
idrak tools list TOOLS.dll [TOOLS.dll ...]
```

**What it does**

Tools are what the assembly declares with \[assembly: ToolProvider(typeof(X))\], X an IToolProvider (Idrak.Abstraction.Generation) whose Tools are ITool: its methods marked \[Tool(name, description)\] (ToolProviders.FromMethods) or types of its own; chat, run and agent take the same assemblies with `--tools.`

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `TOOLS.dll ...` | required | assemblies that declare tools with \[assembly: ToolProvider(typeof(X))\] |

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak tools list ./MyTools.dll
idrak tools list ./MyTools.dll --json
```

### idrak tools test

**Purpose:** Calls each tool of an assembly with sample arguments and shows the results.

```text
idrak tools test TOOLS.dll [TOOLS.dll ...] [options]
```

**What it does**

Each tool is called once with arguments made from its schema (defaults, examples, the first enum value, or "test", 1, 1.5, true, \[\] by type), through the same validation the model's calls go through. Exits with 1 when a call fails.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `TOOLS.dll ...` | required | assemblies whose declared tools are each called once with arguments made from their schemas |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--tool` | `NAME` |  | test only this tool (repeatable) |
| `--args` | `JSON` |  | the arguments to use instead of the samples (with one `--tool`) |
| `--timeout` | `DURATION` | 30 s | each call's limit (the common option; default 30 s) (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

11 variables from the [environment table](#environment-variables) affect this command, by group:

- Tests and diagnostics: `PATH`, `PATHEXT`
- Set for the coding tools' commands: `DOTNET_CLI_TELEMETRY_OPTOUT`, `DOTNET_NOLOGO`, `DOTNET_SKIP_FIRST_TIME_EXPERIENCE`, `CI`, `FORCE_COLOR`, `NG_CLI_ANALYTICS`, `npm_config_yes`, `npm_config_fund`, `npm_config_audit`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak tools test ./MyTools.dll
idrak tools test ./MyTools.dll --tool get_weather --args '{"city": "Cairo"}'
```

## Serve commands

### idrak serve

**Purpose:** Serve models over the chat API and the OpenAI-style API on one port.

```text
idrak serve MODEL [MODEL...] [options]
```

**Aliases:** `idrak s`

**Needs from its host:** CommandNeeds . NetworkListener

**What it does**

Serves each MODEL (a Hugging Face id, a folder, a GGUF file, a .ikm package or an alias; NAME=MODEL serves it as NAME) on one port. Each model loads on its first request and unloads after `--keep-alive` without use.

*Endpoints:*

```text
  chat API           POST /api/chat (streamed lines, tool calls, think, keep_alive), GET /api/tags,
                     GET /api/ps, GET /api/version
  OpenAI-style API   GET /v1/models, POST /v1/chat/completions (stream, tools, image_url parts as data
                     URLs), POST /v1/completions; POST /v1/embeddings answers 404 (no embedding model
                     can be served yet)
  image upload       POST /v1/chat/upload, a multipart/form-data form: image (one or more files),
                     prompt, and optionally system, stream (true: server-sent events), max_tokens,
                     temperature, grayscale, vision_options (a JSON object), image_transforms,
                     model; answers as
                     /v1/chat/completions
  web chat           GET /ui
  control            GET /idrak/ps, POST /idrak/load, /idrak/unload, /idrak/stop, GET /idrak/status
  metrics            GET /metrics (with --metrics)
A vision-language model (Gemma 3, such as an OCR fine-tune) takes images on /v1/chat/completions,
/v1/chat/upload and /api/chat (PNG, JPEG, BMP, PPM/PGM; turned upright by their EXIF orientation); a
text-only model answers an image with 400. An encoder-decoder (a folder whose architecture is an encoder-decoder
family's) answers prompts on /v1/completions and MCP generate (num_beams, length_penalty and early_stopping per
request, --beams and --length-penalty for every request); the chat routes answer it with 400 and the web chat
leaves it out. Tool calls are returned to the client, which runs the tools. A request field the OpenAI-style API
does not implement (response_format other than text, json_schema, logprobs, top_logprobs, logit_bias, a
tool_choice other than auto or none, functions, n above 1, best_of, echo, suffix, audio output) is answered
with 400 naming it, never ignored. JSON routes take Content-Type: application/json (curl -H "Content-Type:
application/json"; --any-content-type for clients that send none). Point clients at http://127.0.0.1:7317 (the
chat API's base address, or http://127.0.0.1:7317/v1 for the OpenAI-style API), or serve on the port they
expect with -p.
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL ...` | required | the model: a Hugging Face id, a model folder, a .gguf file, a .ikm package or an alias; NAME=MODEL serves it under NAME; repeat for several models on one port |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-H`, `--host` | `NAME` | 127.0.0.1 | address to listen on (default 127.0.0.1; 0.0.0.0 for every interface: without a key the server prints a warning first) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else the config's serve.port, else 7317 | port (default `IDRAK_PORT`, else the config's serve.port, else 7317; 0 picks a free one; `-p` 11434 for clients that expect that port) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` when set | require "Authorization: Bearer KEY" (default `IDRAK_API_KEY` when set); keys added with '`idrak server keys add`' are accepted too; an empty key is refused |
| `--require-key` | flag | `IDRAK_SERVE_REQUIRE_KEY` | refuse to listen on an address other machines reach (0.0.0.0, a LAN address) without a key, instead of the warning (default `IDRAK_SERVE_REQUIRE_KEY`) |
| `--metrics` | flag |  | GET /metrics: requests, tokens, tokens per second, latency, queue and memory in the plain text format monitoring tools scrape |
| `--log-requests` | `FILE` |  | one JSON line per model request (time, model, status, tokens, speed) |
| `--log-content` | flag |  | add the request bodies (prompts) to that log |
| `--cors` | `ORIGIN` |  | allow browser pages from ORIGIN (repeatable or comma-separated; \* for any) |
| `--control-origins` | `O` | `IDRAK_SERVE_CONTROL_ORIGINS`, else only the server's own page and the origins `--cors` names ... | browser pages from O may also call the control endpoints (POST /idrak/load, /idrak/unload, /idrak/stop; repeatable or comma-separated; \* for any); default `IDRAK_SERVE_CONTROL_ORIGINS`, else only the server's own page and the origins `--cors` names (not `--cors` \*); a page from another origin gets 403, and the command-line client and scripts (no Origin) are not affected |
| `--any-content-type` | flag | `IDRAK_SERVE_ANY_CONTENT_TYPE` | read a JSON body whatever its Content-Type says (curl `-d` without `-H`); off, a JSON route answers another type with 415, so a cross-site form cannot post to it (default `IDRAK_SERVE_ANY_CONTENT_TYPE`) |
| `--max-concurrency` | `N` | 0: no limit | model requests answered at once; the rest wait (default 0: no limit) |
| `--keep-alive` | `DURATION` | 5m | unload a model after this long without use: 30s, 5m, 1h, 0 (after each request) or `-1` (never) (default 5m) |
| `--max-request-mb` | `N` | 32 | the largest request body, images included (default 32); larger is a 413 |
| `--max-images` | `N` | 8 | the most images in one request (default 8) |
| `--grayscale` | flag |  | read a vision model's images grey (some OCR fine-tunes ask for it; an alias can keep it); a request can also ask with "grayscale": true |
| `--image-transform` | `P` |  | image transforms run on every image first, in order, as Pillow does them (such as grayscale,max\_width=1024,contrast=1.5; an alias can keep them); a request gives its own as "image\_transforms" (they replace these; "none": none) |
| `--vision-option` | `K=V` |  | an option of a vision model's family for every image (repeatable; the family names the keys it takes; Gemma 3's do\_pan\_and\_scan=true adds crops of a tall or wide page); a request gives its own as "vision\_options": `{"KEY": VALUE}`, over these |
| `--allow-image-urls` | flag |  | let image\_url parts name http(s) addresses the server downloads (off: data URLs and uploads only; each download is held to `--max-request-mb` and 30 s); loopback, link-local, private, multicast and reserved addresses are refused, redirects included; through a proxy, https only, by a tunnel to the address checked |
| `--allow-private-image-urls` | flag | `IDRAK_SERVE_PRIVATE_IMAGE_URLS` |  with `--allow-image-urls`, let downloads reach those addresses too (default `IDRAK_SERVE_PRIVATE_IMAGE_URLS`) |
| `--refuse-proxied-image-urls` | flag | `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS` |  refuse every image URL a proxy would carry (default `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS`) |
| `--beams` | `N` | 1: the sampler | an encoder-decoder's beam search for every request (default 1: the sampler); a /v1/completions request or an MCP generate call gives its own as num\_beams |
| `--length-penalty` | `F` | 1: the mean log-probability | the beams' length penalty (default 1: the mean log-probability; 0: the sum) |
| `-k`, `--kv` | `FORMAT` |  | the KV cache format |
| `--context` | `N` |  | the longest context to allocate |
| `--adapter` | `DIR` |  | merge a LoRA or DoRA adapter into the weights (one tuned on images: its trained projector and image preparation too) |
| `--device-layers` | `N` |  | decoder layers kept on the CUDA, Vulkan or HIP device when a model does not fit it; the rest are computed by the CPU from system memory (auto: as the CUDA, Vulkan or HIP device's free memory allows; `IDRAK_DEVICE_LAYERS`, `IDRAK_WEIGHT_PLACEMENT`) |
| `--moe-experts` | `P` |  | where a mixture-of-experts model's experts live: resident, offload (the most used on the CUDA, Vulkan or HIP device, the rest in system memory) or auto (the default; `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`) |
| `--mcp` | flag |  | serve over the Model Context Protocol instead of the chat API: the models as the tools generate and chat (each takes a "model" argument when several are served), on standard input/output until the client disconnects (or with `--transport` http, at a printed address with a printed token, until Ctrl+C); status lines go to the error output |
| `--tools` | `FILE.dll` |  | with `--mcp`, also serve the tools an assembly declares (repeatable) |
| `--transport` | `NAME` | the client starts this command and talks over its input and output | how clients connect: stdio (default: the client starts this command and talks over its input and output) or http (streamable HTTP on this machine, for a client that connects to a running server) |
| `--mcp-address` | `H:P` | 127.0.0.1:0: a port the system picks, printed | where http listens (default 127.0.0.1:0: a port the system picks, printed) |
| `--mcp-token` | `TOKEN` | a random one, printed | the bearer token http requires (default: a random one, printed); none: no token |
| `--mcp-allow-remote` | flag |  | let http listen on an address other machines reach (off: loopback only) |
| `--mcp-max-sessions` | `N` | 1024 | the most http sessions open at once (default 1024; 0: no limit); a new one over it is answered 503 with Retry-After (clients of the 2026-07-28 revision hold no session and are not counted) |
| `--mcp-replace-idle` | flag |  | at that limit, close the idle session unused the longest for the new one |
| `--verbose` | flag |  | print each session, request (method, tool, status, bytes, time), tool call and refusal on the error output (never on the output: over stdio it is the protocol); `--quiet` keeps them and drops the status lines (a common option) |
| `--profile` | flag |  | at exit, the profile report with the session's requests and tool calls by method and tool (counts, errors, p50 and p99 times, bytes) and refusals (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

128 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_KV_SHARE_PREFIX`, `IDRAK_KV_PAGE_TOKENS`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_ESPEAK`, `IDRAK_ESPEAK_VOICE`, `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- The tool: `IDRAK_PORT`, `IDRAK_MCP_TRANSPORT`, `IDRAK_MCP_ADDRESS`, `IDRAK_MCP_TOKEN`, `IDRAK_MCP_MAX_SESSIONS`, `IDRAK_MCP_REPLACE_IDLE`, `IDRAK_API_KEY`, `IDRAK_SERVE_REQUIRE_KEY`, `IDRAK_SERVE_CONTROL_ORIGINS`, `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS`, `IDRAK_SERVE_PRIVATE_IMAGE_URLS`, `IDRAK_SERVE_ANY_CONTENT_TYPE`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--log-requests`: one JSON line per model request (time, model, status, tokens, speed)
- Options: `-H`, `--host` NAME address to listen on (default 127.0.0.1; 0.0.0.0 for every interface: without a key the server prints a warning first) `-p`, `--port` N port (default `IDRAK_PORT`, else the config's serve.port, else 7317; 0 picks a free one;

**Examples**

```text
idrak serve Qwen/Qwen3-0.6B
idrak serve qwen -p 11434                      # for clients that expect the chat API on port 11434
idrak s qwen phi -p 8080 --api-key $KEY        # two models on one port
idrak serve tiny=./tiny.gguf -d vulkan:0 --keep-alive 30m --cors http://localhost:3000
idrak serve ocr=your-org/your-ocr-model -d cuda:0 --grayscale
idrak serve ocr --image-transform "grayscale,max_width=1024,contrast=1.5"
idrak serve qwen --mcp --tools ./MyTools.dll  # an MCP client's configuration starts it this way
idrak serve qwen --mcp --transport http        # MCP for clients that connect to it (address and token printed)
```

### idrak ui

**Purpose:** Serve models and open a small web chat page in the browser.

```text
idrak ui MODEL [MODEL...] [options]
```

**Needs from its host:** CommandNeeds . NetworkListener

**What it does**

Starts the same server as '`idrak serve`' (every serve option applies) and opens its chat page (/ui) in the browser; the page streams answers from the OpenAI-style API.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL ...` | required | the model: a Hugging Face id, a model folder, a .gguf file, a .ikm package or an alias; NAME=MODEL serves it under NAME |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--no-browser` | flag |  | print the page's address instead of opening it |
| `-H`, `--host` | `NAME` | 127.0.0.1 | address to listen on (default 127.0.0.1; 0.0.0.0 for every interface: without a key the server prints a warning first) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else the config's serve.port, else 7317 | port (default `IDRAK_PORT`, else the config's serve.port, else 7317; 0 picks a free one; `-p` 11434 for clients that expect that port) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` when set | require "Authorization: Bearer KEY" (default `IDRAK_API_KEY` when set); keys added with '`idrak server keys add`' are accepted too; an empty key is refused |
| `--require-key` | flag | `IDRAK_SERVE_REQUIRE_KEY` | refuse to listen on an address other machines reach (0.0.0.0, a LAN address) without a key, instead of the warning (default `IDRAK_SERVE_REQUIRE_KEY`) |
| `--metrics` | flag |  | GET /metrics: requests, tokens, tokens per second, latency, queue and memory in the plain text format monitoring tools scrape |
| `--log-requests` | `FILE` |  | one JSON line per model request (time, model, status, tokens, speed) |
| `--log-content` | flag |  | add the request bodies (prompts) to that log |
| `--cors` | `ORIGIN` |  | allow browser pages from ORIGIN (repeatable or comma-separated; \* for any) |
| `--control-origins` | `O` | `IDRAK_SERVE_CONTROL_ORIGINS`, else only the server's own page and the origins `--cors` names ... | browser pages from O may also call the control endpoints (POST /idrak/load, /idrak/unload, /idrak/stop; repeatable or comma-separated; \* for any); default `IDRAK_SERVE_CONTROL_ORIGINS`, else only the server's own page and the origins `--cors` names (not `--cors` \*); a page from another origin gets 403, and the command-line client and scripts (no Origin) are not affected |
| `--any-content-type` | flag | `IDRAK_SERVE_ANY_CONTENT_TYPE` | read a JSON body whatever its Content-Type says (curl `-d` without `-H`); off, a JSON route answers another type with 415, so a cross-site form cannot post to it (default `IDRAK_SERVE_ANY_CONTENT_TYPE`) |
| `--max-concurrency` | `N` | 0: no limit | model requests answered at once; the rest wait (default 0: no limit) |
| `--keep-alive` | `DURATION` | 5m | unload a model after this long without use: 30s, 5m, 1h, 0 (after each request) or `-1` (never) (default 5m) |
| `--max-request-mb` | `N` | 32 | the largest request body, images included (default 32); larger is a 413 |
| `--max-images` | `N` | 8 | the most images in one request (default 8) |
| `--grayscale` | flag |  | read a vision model's images grey (some OCR fine-tunes ask for it; an alias can keep it); a request can also ask with "grayscale": true |
| `--image-transform` | `P` |  | image transforms run on every image first, in order, as Pillow does them (such as grayscale,max\_width=1024,contrast=1.5; an alias can keep them); a request gives its own as "image\_transforms" (they replace these; "none": none) |
| `--vision-option` | `K=V` |  | an option of a vision model's family for every image (repeatable; the family names the keys it takes; Gemma 3's do\_pan\_and\_scan=true adds crops of a tall or wide page); a request gives its own as "vision\_options": `{"KEY": VALUE}`, over these |
| `--allow-image-urls` | flag |  | let image\_url parts name http(s) addresses the server downloads (off: data URLs and uploads only; each download is held to `--max-request-mb` and 30 s); loopback, link-local, private, multicast and reserved addresses are refused, redirects included; through a proxy, https only, by a tunnel to the address checked |
| `--allow-private-image-urls` | flag | `IDRAK_SERVE_PRIVATE_IMAGE_URLS` |  with `--allow-image-urls`, let downloads reach those addresses too (default `IDRAK_SERVE_PRIVATE_IMAGE_URLS`) |
| `--refuse-proxied-image-urls` | flag | `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS` |  refuse every image URL a proxy would carry (default `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS`) |
| `--beams` | `N` | 1: the sampler | an encoder-decoder's beam search for every request (default 1: the sampler); a /v1/completions request or an MCP generate call gives its own as num\_beams |
| `--length-penalty` | `F` | 1: the mean log-probability | the beams' length penalty (default 1: the mean log-probability; 0: the sum) |
| `-k`, `--kv` | `FORMAT` |  | the KV cache format |
| `--context` | `N` |  | the longest context to allocate |
| `--adapter` | `DIR` |  | merge a LoRA or DoRA adapter into the weights (one tuned on images: its trained projector and image preparation too) |
| `--device-layers` | `N` |  | decoder layers kept on the CUDA, Vulkan or HIP device when a model does not fit it; the rest are computed by the CPU from system memory (auto: as the CUDA, Vulkan or HIP device's free memory allows; `IDRAK_DEVICE_LAYERS`, `IDRAK_WEIGHT_PLACEMENT`) |
| `--moe-experts` | `P` |  | where a mixture-of-experts model's experts live: resident, offload (the most used on the CUDA, Vulkan or HIP device, the rest in system memory) or auto (the default; `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`) |

The [common options](#common-options) apply as well.

**Environment variables**

113 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_KV_SHARE_PREFIX`, `IDRAK_KV_PAGE_TOKENS`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- The tool: `IDRAK_PORT`, `IDRAK_API_KEY`, `IDRAK_SERVE_REQUIRE_KEY`, `IDRAK_SERVE_CONTROL_ORIGINS`, `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS`, `IDRAK_SERVE_PRIVATE_IMAGE_URLS`, `IDRAK_SERVE_ANY_CONTENT_TYPE`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--log-requests`: one JSON line per model request (time, model, status, tokens, speed)
- Options: `--no-browser` print the page's address instead of opening it `-H`, `--host` NAME address to listen on (default 127.0.0.1; 0.0.0.0 for every interface: without a key the server prints a warning first) `-p`, `--port` N port (default `IDRAK_PORT`, else the config's serve.port, else 7317; 0 picks a free one;

**Examples**

```text
idrak ui Qwen/Qwen3-0.6B
idrak ui qwen -p 8080 --no-browser
```

### idrak server ps

**Purpose:** Models of a running server: loaded or not, memory, context, last use.

```text
idrak server ps [options]
```

**Aliases:** `idrak ps`

**What it does**

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-H`, `--host` | `NAME` | the server started last on this machine, else 127.0.0.1 | the server's address (default: the server started last on this machine, else 127.0.0.1) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else as above, else the config's serve.port, else 7317 | the server's port (default: `IDRAK_PORT`, else as above, else the config's serve.port, else 7317) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` | the server's API key (default `IDRAK_API_KEY`) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak ps
idrak server ps -p 8080 --json
```

### idrak server stop

**Purpose:** Stop a running server; open requests finish first.

```text
idrak server stop [options]
```

**What it does**

Open requests finish first; `--timeout` bounds how long the call waits.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-H`, `--host` | `NAME` | the server started last on this machine, else 127.0.0.1 | the server's address (default: the server started last on this machine, else 127.0.0.1) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else as above, else the config's serve.port, else 7317 | the server's port (default: `IDRAK_PORT`, else as above, else the config's serve.port, else 7317) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` | the server's API key (default `IDRAK_API_KEY`) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak server stop
idrak server stop -p 8080
```

### idrak server load

**Purpose:** Load a model in a running server now, instead of on its first request.

```text
idrak server load MODEL [options]
```

**What it does**

MODEL is a name the server serves (see '`idrak ps`').

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a name the running server serves (as `idrak server ps` lists them) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-H`, `--host` | `NAME` | the server started last on this machine, else 127.0.0.1 | the server's address (default: the server started last on this machine, else 127.0.0.1) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else as above, else the config's serve.port, else 7317 | the server's port (default: `IDRAK_PORT`, else as above, else the config's serve.port, else 7317) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` | the server's API key (default `IDRAK_API_KEY`) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak server load qwen
idrak server load qwen -p 8080 --json
```

### idrak server unload

**Purpose:** Unload a model from a running server, freeing its memory.

```text
idrak server unload MODEL [options]
```

**What it does**

MODEL is a name the server serves (see '`idrak ps`').

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a name the running server serves |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-H`, `--host` | `NAME` | the server started last on this machine, else 127.0.0.1 | the server's address (default: the server started last on this machine, else 127.0.0.1) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else as above, else the config's serve.port, else 7317 | the server's port (default: `IDRAK_PORT`, else as above, else the config's serve.port, else 7317) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` | the server's API key (default `IDRAK_API_KEY`) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak server unload qwen
idrak server unload qwen -p 8080 --json
```

### idrak server keys add

**Purpose:** Make an API key for serve (printed once; the config keeps only its hash).

```text
idrak server keys add NAME [options]
```

**What it does**

Makes a random key named NAME, prints it once and stores its SHA-256 hash in the config file; '`idrak serve`' then accepts it (as "Authorization: Bearer KEY"), along with `--api-key` and the other stored keys.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | the key's name; the key itself is random and printed once |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--key` | `KEY` |  | store this key instead of a random one |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Makes a random key named NAME, prints it once and stores its SHA-256 hash in the config file; '`idrak serve`' then accepts it (as "Authorization: Bearer KEY"), along with `--api-key` and the other stored keys.

**Examples**

```text
idrak server keys add laptop
idrak server keys add ci --json
```

### idrak server keys list

**Purpose:** The API keys serve accepts (names and dates; the keys are not stored).

```text
idrak server keys list [options]
```

**What it does**

**Arguments**

None.

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak server keys list
idrak server keys list --json
```

### idrak server keys rm

**Purpose:** Remove an API key (servers started afterwards no longer accept it).

```text
idrak server keys rm NAME [options]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | the name of the stored key to remove |

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak server keys rm laptop
```

### idrak api

**Purpose:** Call an endpoint of a running server (for scripts and checks).

```text
idrak api PATH [JSON] [options]
```

**What it does**

GET PATH, or POST JSON to it ('-' reads the JSON from standard input). The answer is printed as it arrives (streamed answers line by line); an error status exits with 1. `--timeout` bounds the whole call, a streamed answer included.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `PATH` | required | the server path to call, such as /v1/models or /v1/chat/completions |
| `JSON` | optional | a body to POST ('-' reads it from standard input); without it the call is a GET |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--method` | `NAME` | GET, or POST with JSON | GET, POST, DELETE, ... (default GET, or POST with JSON) |
| `-H`, `--host` | `NAME` | the server started last on this machine, else 127.0.0.1 | the server's address (default: the server started last on this machine, else 127.0.0.1) |
| `-p`, `--port` | `N` | `IDRAK_PORT`, else as above, else the config's serve.port, else 7317 | the server's port (default: `IDRAK_PORT`, else as above, else the config's serve.port, else 7317) |
| `--api-key` | `KEY` | `IDRAK_API_KEY` | the server's API key (default `IDRAK_API_KEY`) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- The answer is printed as it arrives (streamed answers line by line); an error status exits with 1.

**Examples**

```text
idrak api /api/tags
idrak api /v1/chat/completions '{"model":"qwen","messages":[{"role":"user","content":"Hi"}]}'
idrak api /api/chat '{"model":"qwen","messages":[{"role":"user","content":"Hi"}]}' -p 8080
```

### idrak ping

**Purpose:** Check a running server (Idrak or any compatible one): reachable, APIs, models, latency.

```text
idrak ping [URL] [options]
```

**What it does**

Asks URL (default: the server started last on this machine, else http://127.0.0.1:7317) for its models over the OpenAI-style API (GET /v1/models) and the chat API (GET /api/tags, /api/version), and reports which answer, the models and the time each answer took. Exits with 1 when neither API answers.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `URL` | optional | the server to ask (default: the server started last on this machine, else http://127.0.0.1:7317) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--api-key` | `KEY` | `IDRAK_API_KEY` | the server's API key (default `IDRAK_API_KEY`) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given |
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak ping
idrak ping http://192.168.1.20:8080 --json
```

### idrak mcp serve

**Purpose:** Serve the tools of an assembly over MCP (standard input/output, or http).

```text
idrak mcp serve TOOLS.dll [TOOLS.dll...] [options]
```

**Needs from its host:** CommandNeeds . ConsoleInput

**What it does**

Loads each assembly and serves the tools it declares (\[assembly: ToolProvider(typeof(X))\], X an IToolProvider of Idrak.Abstraction.Generation, whose tools are ITool: its \[Tool\] methods or types of its own) to MCP clients. Over stdio (the default) it serves the client that started it, until that client disconnects; over http it serves any client on this machine that sends its token, until Ctrl+C or `--timeout`, and prints its address and token. Status lines go to the error output, since the output carries the protocol over stdio. To serve models as MCP tools too (generate, chat): `idrak serve` MODEL `--mcp` \[`--tools` TOOLS.dll\].

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `TOOLS.dll ...` | required | assemblies whose declared tools are served to MCP clients |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--list` | flag |  | print the tools (name and description) and exit, without serving |
| `--transport` | `NAME` | the client starts this command and talks over its input and output | how clients connect: stdio (default: the client starts this command and talks over its input and output) or http (streamable HTTP on this machine, for a client that connects to a running server) |
| `--mcp-address` | `H:P` | 127.0.0.1:0: a port the system picks, printed | where http listens (default 127.0.0.1:0: a port the system picks, printed) |
| `--mcp-token` | `TOKEN` | a random one, printed | the bearer token http requires (default: a random one, printed); none: no token |
| `--mcp-allow-remote` | flag |  | let http listen on an address other machines reach (off: loopback only) |
| `--mcp-max-sessions` | `N` | 1024 | the most http sessions open at once (default 1024; 0: no limit); a new one over it is answered 503 with Retry-After (clients of the 2026-07-28 revision hold no session and are not counted) |
| `--mcp-replace-idle` | flag |  | at that limit, close the idle session unused the longest for the new one |
| `--verbose` | flag |  | print each session, request (method, tool, status, bytes, time), tool call and refusal on the error output (never on the output: over stdio it is the protocol); `--quiet` keeps them and drops the status lines (a common option) |
| `--profile` | flag |  | at exit, the profile report with the session's requests and tool calls by method and tool (counts, errors, p50 and p99 times, bytes) and refusals (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_MCP_TRANSPORT` | stdio | MCP's transport without `--transport`: stdio or http (streamable HTTP, local) |
| `IDRAK_MCP_ADDRESS` | 127.0.0.1:0 (the system picks a port, printed) | The http transport's host:port without `--mcp-address`; a remote host needs `--mcp-allow-remote` |
| `IDRAK_MCP_TOKEN` | a random token, printed | The bearer token the http MCP transport requires when `--mcp-token` is not given; none: no token |
| `IDRAK_MCP_MAX_SESSIONS` | 1024 | Most open http MCP sessions without `--mcp-max-sessions` (0: no limit); over it 503, Retry-After |
| `IDRAK_MCP_REPLACE_IDLE` | 0 | 1: at the limit a new http session closes the longest-idle one (`--mcp-replace-idle`); 0: 503 |

**Outputs and files**

- Over stdio (the default) it serves the client that started it, until that client disconnects; over http it serves any client on this machine that sends its token, until Ctrl+C or `--timeout`, and prints its address and token.

**Examples**

```text
idrak mcp serve ./MyTools.dll
idrak mcp serve ./MyTools.dll --list --json
idrak mcp serve ./MyTools.dll --transport http --mcp-address 127.0.0.1:8765
A client's configuration starts it as: {"command": "idrak", "args": ["mcp", "serve", "/path/MyTools.dll"]};
over http it takes the printed URL and sends "Authorization: Bearer TOKEN" (idrak chat MODEL --mcp URL
--mcp-token TOKEN).
```

## Models commands

### idrak pull

**Purpose:** Download a Hugging Face model or a GGUF file into the cache, with progress and resume.

```text
idrak pull MODEL [--file NAME] [--revision REV] [--token TOKEN] [-f] [--dry-run]
```

**What it does**

An interrupted pull (Ctrl+C, a lost connection) keeps its partial files; pulling again resumes them.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | owner/name (a transformers model: config, tokenizer, chat template, safetensors weights, else one PyTorch checkpoint, read without running it), owner/name/FOLDER (a model kept below the top level, e.g. myshell-ai/OpenVoiceV2/converter), owner/name:TAG or owner/name/FILE.gguf (one GGUF file of a repository), a URL of a .gguf file, or an alias; a local folder or .gguf file needs no download (a GGUF file's description is prepared in the cache) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--file` | `NAME` |  | the GGUF file to take from a repository holding several |
| `--revision` | `REV` | main | a branch, tag or commit (default main) |
| `--token` | `TOKEN` | the config's hf\_token, `HF_TOKEN` or the saved login | for gated and private models (default: the config's hf\_token, `HF_TOKEN` or the saved login) |
| `-f`, `--force` | flag |  | download again even when cached |
| `--dry-run` | flag |  | list what would be downloaded, and its size, without downloading |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak pull Qwen/Qwen3-0.6B
idrak pull Qwen/Qwen3-0.6B-GGUF:Q8_0
idrak pull unsloth/Qwen3-0.6B-GGUF --file Qwen3-0.6B-Q4_K_M.gguf --dry-run
```

### idrak list

**Purpose:** Cached models with sizes, formats and last use.

```text
idrak list [FILTER] [--all] [--sort used|name|size]
```

**Aliases:** `idrak ls`

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILTER` | optional | only models whose name contains this text |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--all` | flag |  | also the folders prepared from GGUF files and the models in Hugging Face's own cache |
| `--sort` | `KEY` | most recent first | used (most recent first, the default), name or size (largest first) |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak ls
idrak list qwen --sort size
idrak list --all --json
```

### idrak rm

**Purpose:** Remove a cached model.

```text
idrak rm MODEL... [-y] [--dry-run] [-f]
```

**What it does**

A GGUF file's prepared folders go with it. Models in Hugging Face's own cache are not removed (another tool owns them).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a name as '`idrak list`' shows it: owner/name (every revision), owner/name@REVISION, owner/name/FILE.gguf, a partial download, or the path of a cached folder or file |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-y`, `--yes` | flag |  | remove without asking |
| `--dry-run` | flag |  | show what would be removed |
| `-f`, `--force` | flag |  | no error when a name matches nothing |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak rm Qwen/Qwen3-0.6B --dry-run
idrak rm Qwen/Qwen3-0.6B -y
```

### idrak show

**Purpose:** Family, parameters, layers, context, vocabulary, RoPE, windows, chat template, files and license of a model.

```text
idrak show MODEL [--template]
```

**What it does**

Reads the config, the tokenizer files and the weights' headers; the model is not loaded.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a cached Hugging Face id, a folder, a .gguf file or an alias |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--template` | flag |  | also print the chat template's source |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Arguments: MODEL a cached Hugging Face id, a folder, a .gguf file or an alias Options: `--template` also print the chat template's source Reads the config, the tokenizer files and the weights' headers; the model is not loaded.

**Examples**

```text
idrak show Qwen/Qwen3-0.6B
idrak show ./model.gguf --json
```

### idrak search

**Purpose:** Search the Hugging Face hub for models Idrak can load.

```text
idrak search QUERY [--limit N] [--kind safetensors|gguf] [--all] [--token TOKEN]
```

**What it does**

A model is loadable when one of the tool's families states its config.json "architectures" entry, or, for GGUF, its general.architecture (`idrak help` models lists them). Then: `idrak pull` NAME.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `QUERY` | required | words in the model's name (e.g. qwen3 0.6b) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--limit` | `N` | 20 | at most N results (default 20) |
| `--kind` | `K` |  | only transformers models with safetensors weights, or only GGUF repositories |
| `--all` | flag |  | also models Idrak cannot load (marked) |
| `--token` | `TOKEN` | the config's hf\_token, `HF_TOKEN` or the saved login | for private models (default: the config's hf\_token, `HF_TOKEN` or the saved login) |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak search qwen3
idrak search llama --kind gguf --limit 5 --json
```

### idrak alias set

**Purpose:** Give a model (and its weight and KV formats) a short name, kept in the config.

```text
idrak alias set NAME MODEL [-k FORMAT] [--grayscale] [--image-transform P] [--vision-option K=V]
```

**What it does**

Options given to a command override the alias's.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | the short name (letters, digits, '.', '-', '\_') |
| `MODEL` | required | a Hugging Face id, a folder, a .gguf file |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `F` |  | the KV cache format |
| `--grayscale` | flag |  | turn images to grayscale before the model reads them (run and chat `--image`), for vision-language models fine-tuned on grey scans |
| `--image-transform` | `P` |  | image transforms run on every image first, in order (kept as "image\_transforms"; such as grayscale,max\_width=1024,contrast=1.5, a model card's preprocessing) |
| `--vision-option` | `K=V` |  | an option of a vision-language model's family for its images (repeatable; kept as "vision\_options"; the family checks the keys when the model loads) |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak alias set qwen Qwen/Qwen3-0.6B
idrak c qwen
idrak alias set ocr your-org/your-ocr-model --grayscale
idrak alias set ocr-crops your-org/your-ocr-model --grayscale --vision-option do_pan_and_scan=true
idrak alias set ocr-card your-org/your-ocr-model --image-transform grayscale,max_width=1024,contrast=1.5
```

### idrak alias list

**Purpose:** The model aliases in the config.

```text
idrak alias list
```

**Aliases:** `idrak alias`, `idrak alias ls`

**What it does**

**Arguments**

None.

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak alias list
idrak alias --json
```

### idrak alias rm

**Purpose:** Remove a model alias from the config.

```text
idrak alias rm NAME...
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME...` | required | the aliases to remove |

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak alias rm qwen
```

### idrak memory

**Purpose:** Memory per KV format at a context length, against each device's memory.

```text
idrak memory MODEL [-k FORMAT...] [--context N] [--batch N] [--memory SIZE]
```

**What it does**

Activations and the runtime add a little more (a few hundred MB), so a total close to a device's memory may still not fit.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a cached Hugging Face id, a folder, a .gguf file or an alias |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `F` |  | KV cache formats (repeatable or comma-separated): float32 |
| `--context` | `N` | the model's longest | the context length (default the model's longest) |
| `--batch` | `N` | 1 | sequences decoded together (default 1) |
| `--memory` | `SIZE` |  | also compare with this much memory (e.g. 8G, 512M) |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak memory Qwen/Qwen3-0.6B
idrak memory Qwen/Qwen3-8B --context 32768 -d vulkan:0
Gap: the library reports a CUDA, Vulkan or HIP device's total memory only when a limit is set (ComputeResources.GpuMemoryLimit); for
other CUDA, Vulkan or HIP devices pass --memory with the card's memory.
```

### idrak merge

**Purpose:** Merge a LoRA or DoRA adapter into the base weights.

```text
idrak merge MODEL ADAPTER -o DIR [-f] [--float32] [--dry-run]
```

**What it does**

The merge runs on the chosen device (`-d`); the merged model loads like any other (`idrak chat` DIR).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the base model: a cached Hugging Face id, a folder, a .gguf file or an alias |
| `ADAPTER` | required | the adapter folder (adapter\_config.json, adapter\_model.safetensors) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` |  | the merged model, in the Hugging Face layout (model.safetensors, config, tokenizer) |
| `-f`, `--force` | flag |  | write into a folder that is not empty |
| `--float32` | flag | each in the type the model stores it in | write every weight as float32 (default: each in the type the model stores it in; a type safetensors does not hold, such as a GGUF file's blocks, needs it) |
| `--dry-run` | flag |  | check the adapter and say what would be written |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the merged model, in the Hugging Face layout (model.safetensors, config, tokenizer)

**Examples**

```text
idrak merge Qwen/Qwen3-0.6B ./run/adapter -o ./qwen-tuned
idrak merge ./base ./adapter -o ./merged -d cpu
```

### idrak inspect

**Purpose:** Tensor names, shapes and metadata of a GGUF, safetensors or .ikm file.

```text
idrak inspect FILE [--filter TEXT] [--limit N] [--no-tensors]
```

**Aliases:** `idrak i`

**What it does**

Long metadata arrays (a GGUF vocabulary) are shown by their length.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | a .gguf file, a .safetensors file, a model folder (its safetensors, or sharded index), or an .ikm package |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--filter` | `TEXT` |  | only tensors (and metadata keys) whose name contains this text |
| `--limit` | `N` | all | at most N tensors in the text output (default all; JSON has all) |
| `--no-tensors` | flag |  | only the metadata and totals |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak i ./model.gguf --filter blk.0.
idrak inspect ./model/model.safetensors --json
idrak inspect houses.ikm
```

### idrak verify

**Purpose:** Check a cached model's files: sizes, hashes where the hub gives them, readable tensors.

```text
idrak verify MODEL [--read] [--hub] [--token TOKEN]
```

**What it does**

Exit code 1 when a check fails; the failed checks name the file. A damaged download is fixed with `idrak pull` MODEL `--force.`

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a cached Hugging Face id, a folder, a .gguf file or an alias |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--read` | flag |  | read every tensor and check that all values are finite (slower: reads the whole model) |
| `--hub` | flag |  | compare each file's size and SHA-256 with the hub's (needs the network; hub models only) |
| `--token` | `TOKEN` |  | for gated and private models |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak verify Qwen/Qwen3-0.6B
idrak verify ./model.gguf --read --json
```

### idrak convert

**Purpose:** Convert between GGUF and Hugging Face folders.

```text
idrak convert IN OUT [-f] [--float32] [--dry-run]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `IN` | required | a .gguf file, a model folder, a cached Hugging Face id or an alias |
| `OUT` | required | a folder: the model in the Hugging Face layout (model.safetensors, config, tokenizer, template) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` |  | OUT as an option |
| `-f`, `--force` | flag |  | write into a folder that is not empty |
| `--float32` | flag | each in the type the model stores it in | write every weight as float32 (default: each in the type the model stores it in; a type safetensors does not hold, such as a GGUF file's q8\_0 or q4\_k blocks, needs it) |
| `--dry-run` | flag |  | say what would be written |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: OUT as an option

**Examples**

```text
idrak convert ./qwen3-0.6b-q8_0.gguf ./qwen3-0.6b
Gaps: writing GGUF files (the library reads GGUF but has no writer) and language models as .ikm packages (a
package holds a network built from a builder description; a pretrained decoder is not loaded from one yet).
```

### idrak diff

**Purpose:** Which tensors differ between two checkpoints, and by how much.

```text
idrak diff A B [--limit N] [--tolerance X] [--filter TEXT]
```

**What it does**

```text
  A, B  model folders, .gguf or .safetensors files, cached Hugging Face ids or aliases
```

Relative difference: \|\|a - b\|\| / \|\|a\|\|. Every tensor is read in float32, one pair at a time.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `A` | required | the first model: a folder, a .gguf or .safetensors file, a cached Hugging Face id or an alias |
| `B` | required | the second model, in the same forms |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--limit` | `N` | 20 | show the N tensors that differ most (default 20; JSON has all) |
| `--tolerance` | `X` | 0 | a relative L2 difference at most X counts as equal (default 0) |
| `--filter` | `TEXT` |  | only tensors whose name contains this text |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak diff ./base ./merged
idrak diff ./model.gguf ./model-hf --tolerance 1e-3 --json
```

## Voices commands

### idrak voice add

**Purpose:** Install a person's voice from a few clips of them, with their consent, for `idrak speak` `--voice`.

```text
idrak voice add NAME --from CLIP|DIR... --converter DIR --consent TEXT|--consent-file F [options]
```

**What it does**

Decodes the clips (WAV, FLAC, MP3), cuts the silence at their ends, embeds them with the voice converter's own speaker encoder, and installs the voice: voice.json (the consent, the clips' hashes, lengths and agreement, the converter) and the embedding. Each clip's agreement is the cosine of its embedding with the voice's: a clip far below the others is another speaker or noise, and is flagged. A voice is a person's likeness: `--consent` (who agreed, to what) is required, stored and shown by voice show; the library cannot verify it. The converter is a family's model (Idrak.Audio.Plugins' OpenVoice, found by the architecture its config.json states): its folder holds config.json and the weights.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | the voice's name (letters, digits, . - \_) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--from` | `CLIP\|DIR` |  | a clip, a folder of clips or a glob (repeatable; clips after NAME count too); 1 to 3 minutes of one person's normal speech in all |
| `--converter` | `DIR` |  | the voice converter's folder (or a hub id in the cache), read by its family |
| `--consent` | `TEXT` |  | the speaker's agreement, in their words |
| `--consent-file` | `F` |  | the agreement read from a UTF-8 file |
| `--speaker` | `WHO` | NAME | who is speaking (default: NAME) |
| `-l`, `--language` | `CODE` |  | a language the voice is meant for (repeatable; informational: conversion works on any) |
| `--keep-clips` | flag |  | copy the clips into the voice's folder (they are the person's recordings: off by default) |
| `--no-trim` | flag |  | keep the silence at the clips' ends |
| `--silence-db` | `D` | 40 | how far under a clip's peak its end counts as silence, dB (default 40) |
| `--min-seconds` | `S` | 1 | refuse a clip shorter than S seconds after trimming (default 1) |
| `--min-agreement` | `A` | 0: none is refused | refuse a clip whose agreement is under A (default 0: none is refused) |
| `--warn-agreement` | `A` | 0.8 | flag a clip whose agreement is under A (default 0.8) |
| `--overwrite` | flag |  | replace an installed voice of the same name |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

103 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_VOICES`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak voice add alex --from clips/ --converter ./openvoice-v2 -l ar -l en --consent "I, Alex, agree that this voice is used for speech made with Idrak."
idrak voice add sara --from a.wav --from b.flac --converter ./openvoice-v2 --consent-file sara-consent.txt -d cuda
```

### idrak voice list

**Purpose:** The installed voices: kind, languages, clips and the converter they were made with.

```text
idrak voice list [options]
```

**Aliases:** `idrak voice ls`

**What it does**

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_VOICES` | voices/ under `IDRAK_CACHE` or ~/.cache/idrak | The installed voices' folder (`--voices` wins; with `--cache` given and this unset: voices/ under it) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak voice list
idrak voice ls --format csv
idrak voice list -j
```

### idrak voice show

**Purpose:** One installed voice: its consent, clips and their agreement, converter and folder.

```text
idrak voice show NAME [options]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | an installed voice |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--warn-agreement` | `A` | 0.8 | flag a clip whose agreement is under A (default 0.8) |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_VOICES` | voices/ under `IDRAK_CACHE` or ~/.cache/idrak | The installed voices' folder (`--voices` wins; with `--cache` given and this unset: voices/ under it) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak voice show alex
idrak voice show alex -j
```

### idrak voice remove

**Purpose:** Remove an installed voice (its folder: manifest, embedding and kept clips).

```text
idrak voice remove NAME [options]
```

**Aliases:** `idrak voice rm`

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | an installed voice |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_VOICES` | voices/ under `IDRAK_CACHE` or ~/.cache/idrak | The installed voices' folder (`--voices` wins; with `--cache` given and this unset: voices/ under it) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak voice remove alex
idrak voice rm old-voice
```

### idrak voice export

**Purpose:** Write an installed voice to a zip (manifest, consent, embedding) for `idrak voice import`.

```text
idrak voice export NAME -o ZIP [options]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | an installed voice; `-o` names the zip to write |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `ZIP` |  | the zip to write |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_VOICES` | voices/ under `IDRAK_CACHE` or ~/.cache/idrak | The installed voices' folder (`--voices` wins; with `--cache` given and this unset: voices/ under it) |

**Outputs and files**

- `--out`: the zip to write
- Options: `-o`, `--out` ZIP the zip to write `--voices` DIR the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) Examples:

**Examples**

```text
idrak voice export alex -o alex-voice.zip
```

### idrak voice import

**Purpose:** Install a voice from a zip `idrak voice export` wrote, or from a voice folder.

```text
idrak voice import ZIP|DIR [options]
```

**What it does**

A voice without a consent record is refused.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `ZIP\|DIR` | required | a voice zip or folder as `idrak voice export` writes it (voice.json with its consent record, the embedding, any kept clips) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--overwrite` | flag |  | replace an installed voice of the same name |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_VOICES` | voices/ under `IDRAK_CACHE` or ~/.cache/idrak | The installed voices' folder (`--voices` wins; with `--cache` given and this unset: voices/ under it) |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak voice import alex-voice.zip
idrak voice import ./shared/voices/sara --overwrite
```

### idrak voice pull

**Purpose:** Download a voice folder published on the Hugging Face hub and install it.

```text
idrak voice pull OWNER/NAME[/FOLDER] [options]
```

**What it does**

The repository (or its folder) holds one voice folder: voice.json with the consent record, the embedding and any kept clips, as `idrak voice export` writes them. Its files are downloaded into the cache (resumed when interrupted), then installed as `idrak voice import` installs a folder; a voice without a consent record is refused.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `OWNER/NAME[/FOLDER]` | required | a Hugging Face repository (or a folder in it) that holds one voice folder |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--revision` | `REV` | main | a branch, tag or commit (default main) |
| `--token` | `TOKEN` | the config's hf\_token, `HF_TOKEN` or the saved login | for gated and private repositories (default: the config's hf\_token, `HF_TOKEN` or the saved login) |
| `--overwrite` | flag |  | replace an installed voice of the same name |
| `-f`, `--force` | flag |  | download again even when cached |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|

Also named in its help: `IDRAK_VOICES`.

**Outputs and files**

- The repository (or its folder) holds one voice folder: voice.json with the consent record, the embedding and any kept clips, as `idrak voice export` writes them.
- Options: `--revision` REV a branch, tag or commit (default main) `--token` TOKEN for gated and private repositories (default: the config's hf\_token, `HF_TOKEN` or the saved login) `--overwrite` replace an installed voice of the same name `-f`, `--force` download again even when cached `--voices` DIR the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) Examples:

**Examples**

```text
idrak voice pull someone/voices/sara
idrak voice pull someone/sara-voice --overwrite
```

### idrak voice train

**Purpose:** Train a voice on a person's recordings (fine-tune a synthesizer, with their consent) and install it.

```text
idrak voice train NAME --from DATA --base MODEL --consent TEXT|--consent-file F [options]
idrak voice train --resume RUN [options]
```

**What it does**

Fine-tunes the synthesizer MODEL (a VITS checkpoint, Idrak.Audio.Plugins' family) on one person's speech, 30 to 60 minutes for a natural voice, against discriminators (VITS's losses: mel, KL, duration, adversarial, feature matching), then installs the last checkpoint as the voice NAME (kind checkpoint) for `idrak speak` `--voice` NAME. The decoder trains on random segments, so memory follows the batch, not an utterance's length; a batch the device has no memory for is split in two and the step run again. A voice is a person's likeness: `--consent` (who agreed, to what) is required, stored with the voice and shown by voice show; the library cannot verify it.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | required | the voice's name (letters, digits, . - \_) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--from` | `DATA` |  | transcripts (JSON lines of `{"audio", "text"}`) or a folder or zip of name.wav + name.txt |
| `--audio` | `DIR\|ZIP` | beside the transcripts | where the transcripts' sound files are (default: beside the transcripts) |
| `--eval` | `DATA` |  | held-out speech, scored by its mel error every `--eval-every` steps and at the end |
| `--base` | `MODEL` |  | the synthesizer to start from: a folder or a hub id in the cache |
| `--consent` | `TEXT` |  | the speaker's agreement, in their words |
| `--consent-file` | `F` |  | the agreement read from a UTF-8 file |
| `--speaker` | `WHO` | NAME | who is speaking (default: NAME) |
| `-l`, `--language` | `CODE` |  | a language the voice speaks (repeatable; the base model's) |
| `--steps` | `N` | 2000 | optimizer steps (default 2000) |
| `--lr` | `X` | 2e-4 | the learning rate of the generator (default 2e-4) |
| `--discriminator-lr` | `X` | `--lr` |  the discriminators' learning rate (default: `--lr`) |
| `--batch-seconds` | `S` | auto: as many as the device holds, measured on the longest recording before the run | audio seconds a step, padding included (default auto: as many as the device holds, measured on the longest recording before the run; the run's notes name the value) |
| `--segment-frames` | `N` | 32 | the latent frames of each utterance's slice the decoder makes sound of (default 32) |
| `--mel-weight` | `W` | 45 | the mel loss's weight (default 45) |
| `--kl-weight` | `W` | 1 | the KL term's weight (default 1) |
| `--duration-weight` | `W` | 1 | the duration loss's weight (default 1) |
| `--adversarial-weight` | `W` | 1 |  the adversarial loss's weight (default 1) |
| `--feature-weight` | `W` | 2 | the feature-matching loss's weight (default 2) |
| `--mels` | `N` | 80 | the mel loss's bands (default 80) |
| `--discriminator` | `F` | the base's, else VITS's | new discriminators' description (JSON; default the base's, else VITS's) |
| `--discriminator-weights` | `FILE` |  |  trained discriminators to start from when the base ships none: a discriminator.safetensors, or the VITS and MMS releases' D\_\*.pth (new discriminators tell nothing apart for thousands of steps, and the voice trains on the mel loss alone) |
| `--freeze` | `PARTS` | none | parts kept as the base has them, comma-separated (VITS: decoder keeps its waveform generator; text\_encoder, flow, duration\_predictor, posterior\_encoder; default none) |
| `--clean` | `STAGES\|PIPELINE` | none |  every recording cleaned before its features: stages, comma-separated, in order: highpass (DC and rumble out), denoise (the noise floor gated off), trim (silence at the ends cut), normalize (speech levelled); or an audio pipeline with values and options ("highpass=80, dehum=50, denoise=1.5, normalize=`-20`"; a JSON array or @FILE; `idrak audio processors` lists them; default none) |
| `--clean-settings` | `F` | the library's | the stages' settings as JSON, a file or inline (default the library's; not with a pipeline, which carries its own) |
| `--schedule` | `NAME` | constant | the rate's schedule: constant, cosine, linear, wsd (default constant) |
| `--warmup` | `F` | 0 | the share of the steps the rate warms up over (default 0) |
| `--optimizer` | `NAME` | adamw, betas 0.8 and 0.99 | adamw, adam, sgd (default adamw, betas 0.8 and 0.99) |
| `--clip` | `N` | 0: none, as VITS | the gradients' norm clipped to N (default 0: none, as VITS) |
| `--save-every` | `N` | 500 | a checkpoint every N steps (default 500; the last step always) |
| `--keep` | `N` | all | keep only the newest N checkpoints (default: all) |
| `--eval-every` | `N` | at the end | score `--eval` every N steps (default: at the end) |
| `--log-every` | `N` | 10 | a line every N steps where the live line is not drawn (`--plain`, `--quiet`, not a terminal; default 10); the live line carries the losses, and a line stays at each held-out score |
| `--feature-cache` | `C` | disk: a second pass takes no spectra | disk, memory or none (default disk: a second pass takes no spectra) `--checkpointing`, `--no-checkpointing` keep only each block's output in the forward pass and run the block again in the backward pass (less memory, a longer step; default on), or keep every activation |
| `--seed` | `N` | 0 | the draws' and the order's seed (default 0) (a common option) |
| `--resume` | `RUN` |  | continue a voice run from its latest checkpoint (`--steps` N: N more) |
| `-o`, `--out` | `RUN` | CACHE/runs/DATE-voice-NAME | the run folder (default CACHE/runs/DATE-voice-NAME) |
| `--no-install` | flag |  | train only; install later with `--resume` RUN `--steps` 0 |
| `--time-steps` | flag |  | time steps instead of training: after a first pass over the recordings, 3 timed and 2 with every CUDA, Vulkan or HIP device kernel timed (wall time, launches, kernel times; nothing installed) |
| `--overwrite` | flag |  | replace an installed voice of the same name |
| `--voices` | `DIR` | `IDRAK_VOICES`, else voices/ under the cache | the installed voices' folder (default `IDRAK_VOICES`, else voices/ under the cache) |
| `--checkpointing` | flag |  | as the help puts it: `--checkpointing`, `--no-checkpointing` keep only each block's output in the forward pass and run the block again in the backward pass (less memory, a longer step; |
| `--no-checkpointing` | flag |  | as the help puts it: `--checkpointing`, `--no-checkpointing` keep only each block's output in the forward pass and run the block again in the backward pass (less memory, a longer step; |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_RNNOISE_MODEL` | rnnoise/rnnoise.rnnn under `IDRAK_CACHE` or ~/.cache/idrak | The rnnoise processor's model file when a step gives no model=PATH (RNNoise's classic format) |

Also named in its help: `IDRAK_VOICES`.

**Outputs and files**

- `--out`: the run folder (default CACHE/runs/DATE-voice-NAME)

**Examples**

```text
idrak voice train alex --from rec/transcripts.jsonl --base facebook/mms-tts-ara -l ar
--consent "I, Alex, agree that this voice is trained for speech made with Idrak." -d cuda
idrak voice train sara --from clips/ --base ./mms-tts-eng --consent-file sara.txt -o runs/sara
idrak voice train --resume runs/sara --steps 1000 -d cuda
idrak speak facebook/mms-tts-ara "مرحبا" --voice alex -o alex.wav
```

## Audio commands

### idrak audio process

**Purpose:** Run a sound file through an audio pipeline (filters, dynamics, noise) and write the result.

```text
idrak audio process IN -o OUT --pipeline P [options]
```

**What it does**

Decodes IN (WAV, FLAC, MP3), runs it through the audio pipeline P and writes OUT with the encoder of its extension (.wav or .mp3), to hear what the pipeline does. Prints each step that ran, the sound's length before and after, the time taken and the real-time factor; `-v` runs it again warm and prints both (the first call compiles the code). P names processors in order, comma-separated, each with its value and KEY=VALUE options after a space ("highpass=80, dehum=50, denoise=1.5 quantile=0.2, normalize=`-20` peak=0.9"); `idrak audio processors` lists them with their options.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `IN` | required | the sound file, or - for standard input |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the file to write (its extension chooses the encoder) |
| `--pipeline` | `P` |  | the pipeline: its text, a JSON array of steps (\["highpass=80", `{"name": "normalize", "value": -20}`\]) or @FILE holding either |
| `--bits` | `B` |  | the samples written: 16 (default), 24, 32, 8 or float |
| `--block-seconds` | `S` | 0: all at once | run the sound through the pipeline in blocks of S seconds, as live sound goes (a whole-recording step waits for the end; the same samples); default 0: all at once |
| `--no-warm` | flag |  | with `-v`, the cold run only |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_RNNOISE_MODEL` | rnnoise/rnnoise.rnnn under `IDRAK_CACHE` or ~/.cache/idrak | The rnnoise processor's model file when a step gives no model=PATH (RNNoise's classic format) |

**Outputs and files**

- `--out`: the file to write (its extension chooses the encoder)
- Decodes IN (WAV, FLAC, MP3), runs it through the audio pipeline P and writes OUT with the encoder of its extension (.wav or .mp3), to hear what the pipeline does.
- `-v` runs it again warm and prints both (the first call compiles the code).

**Examples**

```text
idrak audio process in.wav -o out.wav --pipeline "denoise=1.5, normalize=-20"
idrak audio process phone.mp3 -o clear.wav --pipeline "highpass=80, dehum=50, presence=3, agc"
idrak audio process talk.flac -o talk.wav --pipeline "loudness=-16 ceiling=-1" --bits 24
idrak audio process mic.wav -o live.wav --pipeline "highpass=80, agc, limit" --block-seconds 0.1
idrak audio process in.wav -o out.wav --pipeline @clean.json
```

### idrak audio processors

**Purpose:** The audio processors a pipeline can name: live or whole recording, and their options.

```text
idrak audio processors [NAME...]
```

**What it does**

Lists every audio processor a pipeline can name (the library's filters, dynamics and cleaning stages, then Idrak.Audio.Plugins' rnnoise): its name and label, whether it runs on live sound as it comes or needs the whole recording (and then the live processor to use instead), and each input: the value written after '=' (shown as =VALUE) and the options written KEY=VALUE after a space, with the kind, the range and unit, the default and what it changes. `-j` prints the same as JSON.

A pipeline names processors in order, comma-separated: "highpass=80, dehum=50, denoise=1.5 quantile=0.2, normalize=`-20` peak=0.9". After a comma a processor's name starts a new step, so an option goes after a space. `idrak audio process`, `idrak transcribe` `--audio-clean`, `idrak speak` `--audio-clean` and `--clean` on pretrain, voice train and data audio take one.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | optional | only these processors (default: all) |

**Options**

Only the [common options](#common-options).

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_RNNOISE_MODEL` | rnnoise/rnnoise.rnnn under `IDRAK_CACHE` or ~/.cache/idrak | The rnnoise processor's model file when a step gives no model=PATH (RNNoise's classic format) |

**Outputs and files**

- `-j` prints the same as JSON.

**Examples**

```text
idrak audio processors
idrak audio processors denoise agc
idrak audio processors -j
```

## Train commands

### idrak tune

**Purpose:** Fine-tune language models (LoRA, QLoRA, DoRA, DPO/ORPO/SimPO); evaluate, chat, export, download, info.

```text
idrak tune COMMAND MODEL [DATA...] [options]
```

**What it does**

Fine-tune pretrained language models (LoRA) on any dataset, evaluate, chat and export.

```text
  idrak tune train <model> <data…> --out <dir>    tune adapters on the data and write them (PEFT format) with
                                                  idrak-tuning.json (base model, system prompt, max length)
  idrak tune evaluate <model> <data…>             loss and answer scores on held-out conversations (greedy answers against
                                                  the references); with --adapter DIR, the base model and the adapter side by side
  idrak tune chat <model> [message…]              chat, streamed (the messages given, else one per line typed)
  idrak tune export <model> --out <dir>           merge the adapter into the weights and write a Hugging Face checkpoint
  idrak tune download <model id…>                 download models and print their folders
  idrak tune info <model>                         what the loader made of a model
```

`<model>`: any chat or base model the library loads (its own tokenizer and chat template): a Hugging Face id (owner/name, found in a cache or downloaded once; `HF_TOKEN` for gated models), a model folder, a .gguf file, store:name (the local model store), or an adapter folder written by train (its base model and the adapter).

```text
<data…>: files, folders, hf:, github:, kaggle:, zenodo: or URLs (JSON Lines, JSON, CSV, Parquet, text), or a recipe
(.json with "sources"), as idrak data reads them. Conversations train the assistant's turns; text rows every token. Map
columns into a conversation with user / assistant / system templates after "?" (joined with "&"):
  idrak tune train owner/model "data.csv?user={question}&assistant={answer}" --out adapters/qa
```

```text
Data:      --eval F|spec (evaluation data), --eval-fraction F (hold out a fraction; evaluate with the same data and
           fraction scores that part), --system S (added to conversations without one), --kind auto|chat|text,
           --max-rows N, --seed N, --min-chars N, --max-chars N, --no-dedup, --mix, --no-shuffle, --balance N (answers from a
           short list, such as labels: rarer answers repeated, up to N times, towards the most common one's count)
Training:  --rank 16, --alpha 32, --lr 2e-4, --epochs 1, --max-length 2048, --batch-tokens 4096, --accumulate 1,
           --targets q,k,v,o,gate,up,down, --save-every N, --eval-every N, --resume-from DIR (a stopped cluster
           run's checkpoint-STEP: its adapters, optimizer state and step), --checkpointing | --no-checkpointing
           (default: off, turned on if a step runs out of device memory even with --recompute), --recompute (recompute the
           feed-forward activations in the backward pass: a fifth less activation memory for one kernel per block;
           default: turned on first when a step runs out of device memory), --no-activation-estimate
           (start from these settings and step down only when a step runs out of device memory; default: each
           batch shape starts at the rung its estimated memory fits, IDRAK_ACTIVATION_ESTIMATE), --no-packing,
           --no-graphs,
           --adapter DIR (continue training an adapter), --time-steps (time a few steps instead of training),
           --cpu-optimizer (the optimizer's update on the CPU, its state in system memory),
           --optimizer adamw|adam|sgd, --weight-decay 0, --momentum 0.9 (sgd),
           --schedule cosine|linear|constant|wsd, --warmup 0.03
           (fraction of the steps), --min-lr 0,
           --loss sft|dpo|orpo|simpo (dpo, orpo, simpo: preference rows with prompt, chosen and rejected), --beta B
           (dpo 0.1, orpo's lambda 0.1, simpo 2), --margin G (simpo 1), --adapter-type lora|dora
Images:    a vision-language model tunes on conversations with images: messages
           or ShareGPT files (JSON or JSON Lines; LlamaFactory's "images" list and <image> placeholders), --data-format
           auto|messages|sharegpt (default: told from the first record), --images DIR|ZIP (where relative image paths are
           found; default: the data file's folder; a zip is read in place), --image-transform P (as run's), --vision
           K=V[,K=V] (the family's options, as run's --vision-option), --grayscale, --train-projector or --parts projector
           (the projector trains beside the adapters and is saved with them), --feature-cache NAME (the frozen tower's
           output kept between steps and epochs: memory, the default, or disk). The adapter keeps tuning_images.json,
           which run, chat and serve apply with --adapter; -v shows the images, blocks, image tokens, cache hits and memory
Audio:     an audio-language model tunes on conversations with sounds (messages
           audio parts, ShareGPT <audio> markers with an "audios" list) or speech transcripts ({"audio", "text"} rows,
           --data-format transcripts), --audio DIR|ZIP (where relative sound paths are found), --audio-prompt TEXT
           (a transcript's prompt after the sound; "Transcribe."), --parts audio-projector (or audio-encoder: the
           model's audio part trains beside the adapters and is saved with them; frozen otherwise)
Scores:    --metric cer|wer (answers generated on the evaluation data and scored against the references),
           --metric-every N (steps; default: each epoch), --metric-samples K (the first
           K; 0: all)
Evaluate:  --adapter DIR, --samples 100 (0: all), --batch 8, --max-new 512, --metric auto|number|exact|contains|f1|cer|wer
           (auto: number for "#### n" references, else f1), --out F.jsonl,
           --choices a,b,c | auto (the answer is one of these: each is scored as the model's answer, the most likely one
           taken, nothing generated; auto: the distinct answers in the data; accuracy and recall per answer)
Chat:      --system S, --max-new N, --temperature T (0: greedy)
Model:     --cuda | --gpu | --cpu | --device cuda:N | vulkan:N (default: the best CUDA, Vulkan or HIP device found, else the CPU; any CUDA
           CUDA, Vulkan or HIP device works, the faster kernels load where the CUDA, Vulkan or HIP device has them), --context N,
           --kv FORMAT, --no-think, --offload, --gpu-memory GiB,
           --device-layers N | auto (chat and evaluate of a model larger than the CUDA, Vulkan or HIP device: N layers on it, the rest computed by
           the CPU from system memory; training keeps every layer on the device, --offload staging what does not fit),
           --moe-experts resident | offload | auto (chat and evaluate of a mixture-of-experts model: offload keeps the
           most used experts on the CUDA, Vulkan or HIP device and the rest in system memory; training keeps every expert resident)
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `COMMAND` | required | train, evaluate, chat, export, download or info |
| `MODEL` | required | any chat or base model the library loads: a Hugging Face id, a model folder, a .gguf file, store:name, or an adapter folder written by train |
| `DATA...` | optional | files, folders, hf:, github:, kaggle:, zenodo: or URLs (JSON Lines, JSON, CSV, Parquet, text), or a recipe .json; train and evaluate need it |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-b`, `--base` | `MODEL` |  | the model as an option (then every argument after the command is data) |
| `--data` | `FILE` |  | data as an option (repeatable); with no command given, train |
| `-k`, `--kv` | `F` |  | the KV cache format (chat, evaluate) |
| `-o`, `--out` | `DIR` |  | where train writes the adapter, export the merged model, evaluate the answers |
| `-s`, `--system` | `TEXT` |  | a system message for conversations without one |
| `-C`, `--config` | `FILE` |  | a tune.json (`idrak tune init` writes one): its keys are these options without the dashes, plus "command", "model" and "data" (image\_transform, feature\_cache and the like may be written with underscores; "format" may name the data's format; "vision" may be an object of the family's options); options on the command line win and the options of each command above (Data, Training, Evaluate, Chat, Model). MODEL may be an alias from the config (its KV format applies unless given); `--json` prints one JSON document at the end with the command's output lines. (a common option) |
| `--cluster` | `FILE` |  | train as one rank of a real cluster of the topology file (`idrak cluster init` writes one): its device count is the world size, and this host's node (`--node`) gives the rank; on a node of several workers `IDRAK_RANK` names this process's (`--rank` stays the adapter's rank) |
| `--node` | `NAME` |  | this machine's node of the file (the node named after this host; `IDRAK_CLUSTER_NODE`) |
| `--coordinator` | `H:P` |  | where rank 0 listens (the file's first node's address; `IDRAK_COORDINATOR`) |
| `--world-size` | `N` |  | the ranks of a cluster without a file, with `--coordinator` and `IDRAK_RANK` (`IDRAK_WORLD_SIZE`) |
| `--context` | `N` |  | one of the Model settings in the description above |
| `--eval` | `F\|spec` |  | evaluation data |
| `--adapter` | `DIR` |  | as the help puts it: with `--adapter` DIR, the base model and the adapter side by side `idrak tune` chat `<model>` \[message…\] chat, streamed (the messages given, else one per line typed) `idrak tune` export `<model>` `--out` `<dir>` merge the adapter into the weights and write a Hugging ... |
| `--rank` | `16` | 16 | one of the Training settings in the description above |
| `--alpha` | `32` | 32 | one of the Training settings in the description above |
| `--lr` | `2e-4` | 2e-4 | one of the Training settings in the description above |
| `--epochs` | `1` | 1 | one of the Training settings in the description above |
| `--max-length` | `2048` | 2048 | one of the Training settings in the description above |
| `--batch-tokens` | `4096` | 4096 | one of the Training settings in the description above |
| `--accumulate` | `1` | 1 | one of the Training settings in the description above |
| `--save-every` | `N` |  | one of the Training settings in the description above |
| `--eval-every` | `N` |  | one of the Training settings in the description above |
| `--targets` | `q,k,v,o,gate,up,down` | q,k,v,o,gate,up,down | one of the Training settings in the description above |
| `--optimizer` | `adamw\|adam\|sgd` |  | one of the Training settings in the description above |
| `--weight-decay` | `0` | 0 | one of the Training settings in the description above |
| `--momentum` | `0.9` | 0.9 | sgd |
| `--schedule` | `cosine\|linear\|constant\|wsd` |  | one of the Training settings in the description above |
| `--warmup` | `0.03` | 0.03 | fraction of the steps |
| `--min-lr` | `0` | 0 | one of the Training settings in the description above |
| `--loss` | `sft\|dpo\|orpo\|simpo` |  | dpo, orpo, simpo: preference rows with prompt, chosen and rejected |
| `--beta` | `B` |  | dpo 0.1, orpo's lambda 0.1, simpo 2 |
| `--margin` | `G` |  | simpo 1 |
| `--adapter-type` | `lora\|dora` |  | one of the Training settings in the description above |
| `--gpu-memory` | `GiB` |  | one of the Model settings in the description above |
| `--samples` | `100` | 100 | 0: all |
| `--batch` | `8` | 8 | one of the Evaluate settings in the description above |
| `--max-new` | `512` | 512 | one of the Evaluate settings in the description above |
| `--metric` | `cer\|wer` |  | answers generated on the evaluation data and scored against the references |
| `--choices` | `a,b,c` | a,b,c | one of the Evaluate settings in the description above |
| `--temperature` | `T` |  | 0: greedy |
| `--eval-fraction` | `F` |  | hold out a fraction; evaluate with the same data and fraction scores that part |
| `--kind` | `auto\|chat\|text` |  | one of the Data settings in the description above |
| `--max-rows` | `N` |  | one of the Data settings in the description above |
| `--min-chars` | `N` |  | one of the Data settings in the description above |
| `--max-chars` | `N` |  | one of the Data settings in the description above |
| `--balance` | `N` |  | answers from a short list, such as labels: rarer answers repeated, up to N times, towards the most common one's count |
| `--data-format` | `auto\|messages\|sharegpt` | told from the first record | default: told from the first record |
| `--images` | `DIR\|ZIP` | the data file's folder | where relative image paths are found; default: the data file's folder; a zip is read in place |
| `--image-transform` | `P` |  | as run's |
| `--vision` | `K=V[,K=V]` |  | the family's options, as run's `--vision-option` |
| `--vision-option` | value |  | one of the Images settings in the description above |
| `--parts` | value |  | the projector trains beside the adapters and is saved with them |
| `--feature-cache` | `NAME` | memory | the frozen tower's output kept between steps and epochs: memory, the default, or disk |
| `--metric-every` | `N` | each epoch | steps; default: each epoch |
| `--metric-samples` | `K` |  | the first K; 0: all |
| `--audio` | `DIR\|ZIP` |  | where relative sound paths are found |
| `--audio-prompt` | `TEXT` |  | a transcript's prompt after the sound; "Transcribe." |
| `--resume-from` | `DIR` |  | a stopped cluster run's checkpoint-STEP: its adapters, optimizer state and step |
| `--device-layers` | `N` |  | one of the Model settings in the description above |
| `--moe-experts` | value |  | one of the Model settings in the description above |
| `--cuda` | flag |  | one of the Model settings in the description above |
| `--gpu` | flag |  | one of the Model settings in the description above |
| `--cpu` | flag |  | one of the Model settings in the description above |
| `--no-think` | flag |  | one of the Model settings in the description above |
| `--no-checkpointing` | flag | off, turned on if a step runs out of device memory even with `--recompute` | default: off, turned on if a step runs out of device memory even with `--recompute` |
| `--checkpointing` | flag |  | one of the Training settings in the description above |
| `--recompute` | flag |  | one of the Training settings in the description above |
| `--no-activation-estimate` | flag | each batch shape starts at the rung its estimated memory fits, `IDRAK_ACTIVATION_ESTIMATE` | start from these settings and step down only when a step runs out of device memory; default: each batch shape starts at the rung its estimated memory fits, `IDRAK_ACTIVATION_ESTIMATE` |
| `--no-packing` | flag |  | one of the Training settings in the description above |
| `--no-graphs` | flag |  | one of the Training settings in the description above |
| `--time-steps` | flag |  | time a few steps instead of training |
| `--offload` | flag |  | one of the Model settings in the description above |
| `--cpu-optimizer` | flag |  | the optimizer's update on the CPU, its state in system memory |
| `--no-shuffle` | flag |  | one of the Data settings in the description above |
| `--no-dedup` | flag |  | one of the Data settings in the description above |
| `--mix` | flag |  | one of the Data settings in the description above |
| `--train-projector` | flag |  | one of the Images settings in the description above |
| `--grayscale` | flag |  | one of the Images settings in the description above |

The [common options](#common-options) apply as well.

**Environment variables**

194 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_ACTIVATION_ESTIMATE`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_ESPEAK`, `IDRAK_ESPEAK_VOICE`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_API_URL`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_CONFIG_DIR`, `ZENODO_TOKEN`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: where train writes the adapter, export the merged model, evaluate the answers
- `HF_TOKEN` for gated models), a model folder, a .gguf file, store:name (the local model store), or an adapter folder written by train (its base model and the adapter). `<data…>`: files, folders, hf:, github:, kaggle:, zenodo: or URLs (JSON Lines, JSON, CSV, Parquet, text), or a recipe (.json with "sources"), as `idrak data` reads them.
- `--json` prints one JSON document at the end with the command's output lines.
- `--cluster` FILE train as one rank of a real cluster of the topology file (`idrak cluster init` writes one): its device count is the world size, and this host's node (`--node`) gives the rank; on a node of several workers `IDRAK_RANK` names this process's (`--rank` stays the adapter's rank) `--node` NAME this machine's node of the file (the node named after this host;

**Examples**

```text
idrak tune init -b Qwen/Qwen3-0.6B --data chats.jsonl && idrak tune --config tune.json
idrak tune train Qwen/Qwen3-0.6B chats.jsonl -o adapters/chat --epochs 2
idrak tune train -b qwen prefs.jsonl --loss dpo -o adapters/dpo -d cuda:0
idrak tune evaluate adapters/chat held-out.jsonl --adapter adapters/chat
idrak tune export adapters/chat -o merged
idrak tune -b owner/vlm --data train.json --eval val.json --images images.zip
--train-projector --metric cer --metric-every 100 -o adapters/ocr
idrak tune evaluate owner/vlm val.json --images images.zip --adapter adapters/ocr --metric cer
idrak tune train -b qwen chats.jsonl -o adapters/chat --rank 16 --cluster lan.json
```

### idrak tune init

**Purpose:** Write a commented tune.json (model, data, adapter and training settings) for `idrak tune` `--config`.

```text
idrak tune init [-b MODEL] [--data FILE]... [-o tune.json] [--loss sft|dpo|orpo|simpo] [-f]
```

**What it does**

The values are the library's defaults (rank, alpha, learning rate, lengths); the device given with `-d` is written too. Sizing them to the data and the device's memory is what `idrak suggest` does, when it is available. With a base model folder one of the tool's vision families reads, the example tunes on images: train.json and val.json as LlamaFactory writes them, the image settings (images, image-transform, vision, train-projector, feature-cache) and a score of generated answers (metric cer).

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-b`, `--base` | `MODEL` |  | the model to tune (a Hugging Face id, a folder, a .gguf file or an alias) |
| `--data` | `FILE` |  | the data (repeatable): files, folders, hf:... specs or a recipe .json |
| `-o`, `--out` | `FILE` | tune.json | where to write the settings (default tune.json) |
| `--adapter-out` | `DIR` | adapters/\<model name\> | where `idrak tune` writes the adapter (default adapters/\<model name\>) |
| `--loss` | `NAME` |  | sft (default), or dpo, orpo, simpo for preference rows |
| `-f`, `--force` | flag |  | overwrite an existing file |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: where to write the settings (default tune.json)
- With a base model folder one of the tool's vision families reads, the example tunes on images: train.json and val.json as LlamaFactory writes them, the image settings (images, image-transform, vision, train-projector, feature-cache) and a score of generated answers (metric cer).

**Examples**

```text
idrak tune init -b Qwen/Qwen3-0.6B --data chats.jsonl
idrak tune init -b qwen --data prefs.jsonl --loss dpo -o dpo.json && idrak tune --config dpo.json
idrak tune init -b owner/vlm -o ocr.json && idrak tune --config ocr.json
```

### idrak reinforce

**Purpose:** Reinforcement learning of a model's adapters: GRPO, PPO, on-policy distillation, DPO, ORPO, SimPO.

```text
idrak reinforce MODEL --env NAME [--data FILE | --suite DIR] -o DIR [options]
idrak reinforce --env NAME -o DIR [options]   (an environment of numbers: bandit, cartpole, pendulum, mountain-car; no MODEL)
idrak reinforce --list
```

**What it does**

The model's adapters (LoRA, as `idrak tune` trains them) learn from what the model does in an environment: each iteration plays episodes with the model's own sampled replies, scores them, estimates each one's advantage and updates the adapters with the algorithm's loss, by the library's trainer. Checkpoints go to DIR/checkpoints after every `--save-every` iterations and at the end (or on Ctrl+C, after the current iteration); `--resume` goes on from the latest. The adapter is written to DIR (`idrak tune` chat DIR, `idrak run` MODEL `--adapter` DIR use it). Every iteration is a control point: the cluster dashboard (`idrak cluster ui`, cluster sim `--dashboard`) or a launcher's control file (`IDRAK_CLUSTER_CONTROL`, in one process too) pauses the run there, resumes it as if nothing happened, or stops it there with its checkpoint; the dashboard shows the iterations, rewards and pass rate from DIR/log.jsonl.

```text
Environments (--env NAME, case ignored; the classic control kinds bandit, cartpole, pendulum and mountain-car
train a policy of numbers without a model, see below):
  prompts     chat prompts with references (--data, conversations as idrak tune reads them: the last assistant
              message is the reference), the reply scored by --reward (exact by default: a reward or metric name,
              or weighted terms such as exact:1,length:0.1; a term's options with --env-option term.key=value)
  coding      coding tasks (--suite DIR: folders with task.json, workspace/, hidden verify/ tests); the model works
              with the coding tools (read, edit, run commands in --sandbox), rewarded by the hidden tests
              (tests-passed by default; verify-fraction, rounds, tool-errors)
```

Options of an environment of numbers (`--env` bandit, cartpole, pendulum, mountain-car: no MODEL): Each reads its `IDRAK_RL_`\* variable (dqn's: `IDRAK_RL_DQN_`\*); the command line wins. DIR receives the policy (or the Q-network, network.ikw) and idrak-reinforce.json (its settings); checkpoints go to DIR/checkpoints, the log to DIR/log.jsonl. A control file (`IDRAK_CLUSTER_CONTROL`: run, pause or stop) pauses, resumes or stops the run at an iteration (dqn: a round), read at most every `IDRAK_CLUSTER_CONTROL_POLL` seconds.

On a cluster (`idrak cluster sim` `--topology` FILE -- reinforce ..., or `--cluster` FILE) every rank runs the command on its device: each rollout's episodes are spread over the ranks by shards and gathered, every rank makes the same updates (the gradients summed across the ranks), and rank 0 alone writes the adapter, its manifest, the checkpoints and the log and shows the progress; `--resume` goes on from the checkpoint on every rank. `--algorithm` distill cuts each step's prompts into the same shards (each rank samples its shards', the samples are exchanged), as `idrak distill` `--on-policy` does on a cluster.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | optional | the language model whose LoRA adapters learn (a Hugging Face id, a folder, a .gguf file or an alias); left out for the environments of numbers (bandit, cartpole, pendulum, mountain-car), which train a small policy network instead |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-b`, `--base` | `MODEL` |  | the model as an option (a Hugging Face id, a folder, a .gguf file or an alias) |
| `--env` | `NAME` | prompts | the environment kind (default prompts; `IDRAK_RL_ENV`) |
| `--data` | `FILE` |  | the prompts (repeatable): files, folders, hf: specs, as `idrak tune` reads them |
| `--suite` | `DIR` |  | the coding environment's task suite |
| `--reward` | `EXPR` | the environment's | the reward expression (`IDRAK_RL_REWARD`; default: the environment's) |
| `--rounds` | `N` |  | the most replies of an episode (prompts 1, coding 40) |
| `--sandbox` | `NAME` |  | where coding commands run: process (default) or container (`IDRAK_SANDBOX`) |
| `--env-option` | `K=V` |  | any option of the environment (repeatable), e.g. filter=csharp, refuse-test-edits=true, metric.metric=exact |
| `--algorithm` | `NAME` | ppo | grpo, ppo, reinforce, or distill: on-policy distillation alone, with `--teacher`, on prompts (default ppo; `IDRAK_RL_ALGORITHM`) |
| `--estimator` | `NAME` | the algorithm's | the advantage estimator: gae, group, leave-one-out, returns (default: the algorithm's) |
| `--group` | `N` | 8, 4 or 2 | episodes of a group, each the same situation played again (default: 8, 4 or 2) |
| `--episodes` | `N` | 16 | episodes of an iteration, a multiple of the group (default 16) |
| `--kl` | `B` | 0 | the weight of the KL penalty to the base model (ppo, grpo; default 0) |
| `--clip` | `E` | 0.2 | the ratio's clip (ppo, grpo; default 0.2) |
| `--epochs` | `N` | ppo 4, else 1 | passes over each iteration's episodes (default: ppo 4, else 1) |
| `--minibatch` | `N` | all of the iteration | episodes of each update (default: all of the iteration) |
| `--iterations` | `N` | 100 | the iterations of the run (default 100) |
| `--environments` | `N` | the CPU threads | environments stepped at once (default: the CPU threads) |
| `--temperature` | `T` | 1 | the temperature replies are sampled at (default 1) |
| `--max-new` | `N` | 256 | the longest reply in tokens (default 256; `IDRAK_RL_MAX_NEW`) |
| `--kv` | `FORMAT` |  | the key/value cache replies are generated with: float32 (`IDRAK_RL_KV`) |
| `--no-think` | flag |  | replies without the template's reasoning |
| `--save-every` | `N` | at the end only | a checkpoint after every N iterations (default: at the end only) |
| `--evaluate-every` | `N` | none | greedy evaluation episodes after every N iterations (default: none) |
| `--teacher` | `MODEL` |  | a teacher model of the same vocabulary: its next-token distributions on the model's own replies, a term beside the reward (on-policy distillation; `IDRAK_RL_TEACHER`) |
| `--teacher-device` | `D` | the model's | the teacher's device (default: the model's; `IDRAK_RL_TEACHER_DEVICE`) |
| `--teacher-weight` | `W` | 1 with `--teacher` | the teacher term's weight (default 1 with `--teacher`; `IDRAK_RL_TEACHER_WEIGHT`) |
| `--divergence` | `NAME` |  | forward, reverse (default) or jsd (`IDRAK_RL_DIVERGENCE`) |
| `--beta` | `B` | 0.5 | jsd's weight, in (0, 1) (default 0.5) |
| `--mix` | `L` |  | with `--algorithm` distill: the share of a step's prompts trained on the data's answers |
| `--pairs` | `NAME` |  | preference rounds instead of a policy loss: each iteration's episodes become pairs by the source NAME (group, the best and the worst answer of each group by reward; verdict, an answer the episode records as rejected against the text kept instead) and the adapters train on them with `--loss` (`IDRAK_RL_PAIRS`) |
| `--loss` | `NAME` |  | the preference loss of `--pairs`: dpo (default), orpo or simpo (`IDRAK_RL_PREFERENCE_LOSS`) |
| `--pair-option` | `K=V` |  | an option of the pair source (repeatable), e.g. margin=0.5 (`IDRAK_RL_PAIR_OPTIONS`) |
| `--loss-option` | `K=V` |  | an option of the preference loss (repeatable), e.g. beta=0.2 (`IDRAK_RL_PREFERENCE_LOSS_OPTIONS`) |
| `--reference` | `NAME` | began | what the preference loss trains against: previous (the adapter as the iteration began, the default) or base (`IDRAK_RL_PREFERENCE_REFERENCE`) |
| `--resume` | flag |  | go on from the latest checkpoint in DIR/checkpoints (`IDRAK_RL_RESUME`: another one) |
| `-o`, `--out` | `DIR` |  | where the adapter and the checkpoints go |
| `--list` | flag |  | the names each choice takes: environments, rewards, algorithms, estimators, sandboxes, divergences, pair sources and preference losses |
| `--shards` | `N` | 0: one per rank, so one in one process | the shards a rollout is cut into: a shard's episodes act together, and on a cluster each rank plays its shards' episodes; the same count gives the same episodes on any number of ranks (default 0: one per rank, so one in one process; `IDRAK_RL_SHARDS`) |
| `--spread` | `NAME` |  | how the episodes are cut into shards: blocks (runs in number order, a group's together; the default) or interleaved (`IDRAK_RL_SPREAD`) |
| `--cluster` | `FILE` | `IDRAK_RL_SCHEDULE`'s, constant | train as one rank of a real cluster of the topology file (`idrak cluster init` writes one); on a node of several workers `IDRAK_RANK` names this process's (`--rank` stays the adapter's rank); `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule` (default: `IDRAK_RL_SCHEDULE`'s, constant), |
| `--warmup` | value | `IDRAK_RL_WARMUP`'s, 0 | default: `IDRAK_RL_WARMUP`'s, 0 |
| `--min-lr` | value |  |  |
| `--adapter-type` | value |  |  |
| `--adapter` | value |  |  |
| `--context` | value |  |  `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--offload.` Every run setting also reads its `IDRAK_RL_`\* variable (`idrak help` env); the command line wins. A JSON line per iteration goes to DIR/log.jsonl (`IDRAK_RL_LOG`: another file; the pass rate counts the episodes whose return reaches `IDRAK_RL_PASS_RETURN`, 1). `--json` prints one JSON document at the end. |
| `--hidden` | `W,W` | 64,64 | the hidden widths of the networks (default 64,64; none: one linear layer; `IDRAK_RL_HIDDEN`) |
| `--activation` | `NAME` |  | tanh (default), relu, gelu or sigmoid (`IDRAK_RL_ACTIVATION`) |
| `--value-head` | flag | ppo, gae or a value baseline have one | a critic beside the actor; `--no-value-head`: none (default: ppo, gae or a value baseline have one; `IDRAK_RL_VALUE_HEAD`) `--lr`, `--optimizer`, `--weight-decay`, `--schedule`, `--warmup`, `--min-lr`, `--decay` the optimizer and its schedule (`IDRAK_RL_LEARNING_RATE`, or `IDRAK_RL_DQN_LEARNING_RATE` for dqn; `IDRAK_RL_OPTIMIZER`, `IDRAK_RL_SCHEDULE`, `IDRAK_RL_WARMUP`) |
| `--gamma` | `G` | 0.99 | the discount (default 0.99; `IDRAK_RL_GAMMA`); `--lambda` L: GAE's λ (`IDRAK_RL_LAMBDA`) |
| `--entropy` | `W` |  | the entropy bonus's weight (`IDRAK_RL_ENTROPY`) |
| `--max-grad-norm` | `N` | 1, dqn 10 | the gradient-norm clip (default 1, dqn 10; `IDRAK_RL_MAX_GRAD_NORM`, `IDRAK_RL_DQN_`\*) |
| `--max-steps` | `N` | the environment's | the most steps of an episode (default: the environment's; `IDRAK_RL_MAX_STEPS`) |
| `--evaluation-episodes` | `N` | 8 | greedy episodes of an evaluation (default 8; `IDRAK_RL_EVALUATION_EPISODES`) |
| `--steps` | `N` | 100000 | dqn: the environment steps of the run (default 100000; `IDRAK_RL_DQN_STEPS`) |
| `--replay` | `N` | 100000 | dqn: the transitions the replay buffer keeps (default 100000) |
| `--batch` | `N` | 32 | dqn: the transitions of an update (default 32) |
| `--learning-starts` | `N dqn:` | 100 | random steps before the first update (default 100) |
| `--train-every` | `N` | 4 | dqn: rounds between two trainings (default 4); `--gradient-steps` N: updates each (1) |
| `--target-every` | `N` | 10000 | dqn: steps between two target-network updates (default 10000); `--tau` T: their reach (1) |
| `--epsilon-start` | `E` | 1 | dqn: ε-greedy's ε at the start (default 1); `--epsilon-end` E: at the end (0.05); `--epsilon-fraction` F: the share of the run over which it falls (0.1) |
| `--double` | flag | 1, 0: squared error | dqn: double Q-learning; `--huber` D: the Huber loss's δ (default 1, 0: squared error) |
| `--report-every` | `N` | 1000 | dqn: steps between two report lines (default 1000); `--save-every` and `--evaluate-every` count steps too |
| `--coordinator` | `H` | `IDRAK_RL_SCHEDULE`'s, constant | P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule` (default: `IDRAK_RL_SCHEDULE`'s, constant), |
| `--no-value-head` | flag | ppo, gae or a value baseline have one | none (default: ppo, gae or a value baseline have one |
| `--lambda` | `L` |  | GAE's λ (`IDRAK_RL_LAMBDA` |
| `--gradient-steps` | `N` |  | updates each (1 |
| `--tau` | `T` |  | their reach (1 |
| `--epsilon-end` | `E` |  | at the end (0.05 |
| `--epsilon-fraction` | `F` |  | the share of the run over which it falls (0.1 |
| `--huber` | `D` | 1, 0: squared error | the Huber loss's δ (default 1, 0: squared error |
| `--rank` | value |  | as the help puts it: on a node of several workers `IDRAK_RANK` names this process's (`--rank` stays the adapter's rank); |
| `--alpha` | value |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--lr` | value |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--max-length` | value |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--batch-tokens` | value |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--accumulate` | value |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--targets` | value |  | as the help puts it: `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule` (default: `IDRAK_RL_SCHEDULE`'s, constant), |
| `--optimizer` | value |  | as the help puts it: `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule` (default: `IDRAK_RL_SCHEDULE`'s, constant), |
| `--weight-decay` | value |  | as the help puts it: `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule` (default: `IDRAK_RL_SCHEDULE`'s, constant), |
| `--momentum` | value |  | as the help puts it: `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule` (default: `IDRAK_RL_SCHEDULE`'s, constant), |
| `--schedule` | value | `IDRAK_RL_SCHEDULE`'s, constant | default: `IDRAK_RL_SCHEDULE`'s, constant |
| `--gpu-memory` | value |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--world-size` | `N` |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--node` | `NAME` |  | as the help puts it: `--node` NAME, `--coordinator` H:P and `--world-size` N as `idrak tune` has them and these options of `idrak tune` train: `--rank`, `--alpha`, `--lr`, `--max-length`, `--batch-tokens`, `--accumulate`, |
| `--no-packing` | flag |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--checkpointing` | flag |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--no-checkpointing` | flag |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--recompute` | flag |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--no-activation-estimate` | flag |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--no-graphs` | flag |  | as the help puts it: `--gpu-memory`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, |
| `--cpu-optimizer` | flag |  | as the help puts it: `--cpu-optimizer`, `--offload.` |
| `--offload` | flag |  | as the help puts it: `--cpu-optimizer`, `--offload.` |

The [common options](#common-options) apply as well.

**Environment variables**

175 variables from the [environment table](#environment-variables) affect this command, by group:

- Memory: `IDRAK_ACTIVATION_ESTIMATE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`
- Reinforcement learning: `IDRAK_RL_ALGORITHM`, `IDRAK_RL_ESTIMATOR`, `IDRAK_RL_GROUP`, `IDRAK_RL_EPISODES`, `IDRAK_RL_ENVIRONMENTS`, `IDRAK_RL_PARALLEL_STEPS`, `IDRAK_RL_ITERATIONS`, `IDRAK_RL_EPOCHS`, `IDRAK_RL_MINIBATCH`, `IDRAK_RL_GAMMA`, `IDRAK_RL_LAMBDA`, `IDRAK_RL_GROUP_SCALE`, `IDRAK_RL_NORMALIZE_ADVANTAGES`, `IDRAK_RL_CLIP`, `IDRAK_RL_KL`, `IDRAK_RL_KL_ESTIMATOR`, `IDRAK_RL_ENTROPY`, `IDRAK_RL_VALUE`, `IDRAK_RL_NORMALIZE`, `IDRAK_RL_MAX_GRAD_NORM`, `IDRAK_RL_SCHEDULE`, `IDRAK_RL_WARMUP`, `IDRAK_RL_TEMPERATURE`, `IDRAK_RL_MAX_STEPS`, `IDRAK_RL_SEED`, `IDRAK_RL_EVALUATE_EVERY`, `IDRAK_RL_EVALUATION_EPISODES`, `IDRAK_RL_SAVE_EVERY`, `IDRAK_RL_CHECKPOINTS`, `IDRAK_RL_RESUME`, `IDRAK_RL_LOG`, `IDRAK_RL_PASS_RETURN`, `IDRAK_RL_PAIRS`, `IDRAK_RL_PREFERENCE_LOSS`, `IDRAK_RL_PREFERENCE_REFERENCE`, `IDRAK_RL_PAIR_OPTIONS`, `IDRAK_RL_PREFERENCE_LOSS_OPTIONS`, `IDRAK_RL_OPTIMIZER`, `IDRAK_RL_LEARNING_RATE`, `IDRAK_RL_HIDDEN`, `IDRAK_RL_ACTIVATION`, `IDRAK_RL_VALUE_HEAD`, `IDRAK_RL_SHARDS`, `IDRAK_RL_SPREAD`, `IDRAK_RL_SPREAD_PASSES`, `IDRAK_RL_DQN_LOSS`, `IDRAK_RL_DQN_DOUBLE`, `IDRAK_RL_DQN_HUBER`, `IDRAK_RL_DQN_STEPS`, `IDRAK_RL_DQN_ENVIRONMENTS`, `IDRAK_RL_DQN_REPLAY`, `IDRAK_RL_DQN_BATCH`, `IDRAK_RL_DQN_LEARNING_STARTS`, `IDRAK_RL_DQN_TRAIN_EVERY`, `IDRAK_RL_DQN_GRADIENT_STEPS`, `IDRAK_RL_DQN_TARGET_EVERY`, `IDRAK_RL_DQN_TAU`, `IDRAK_RL_DQN_EPSILON_START`, `IDRAK_RL_DQN_EPSILON_END`, `IDRAK_RL_DQN_EPSILON_FRACTION`, `IDRAK_RL_DQN_LEARNING_RATE`, `IDRAK_RL_DQN_MAX_GRAD_NORM`, `IDRAK_RL_DQN_REPORT_EVERY`, `IDRAK_RL_DQN_EVALUATE_EVERY`, `IDRAK_RL_DQN_SAVE_EVERY`, `IDRAK_RL_TURNS`, `IDRAK_RL_BEHAVIOR`, `IDRAK_RL_TEACHER_WEIGHT`, `IDRAK_RL_DIVERGENCE`, `IDRAK_RL_WORKSPACES`, `IDRAK_RL_KEEP_WORKSPACES`, `IDRAK_RL_DISTILL_MIX`, `IDRAK_RL_ENV`, `IDRAK_RL_REWARD`, `IDRAK_RL_KV`, `IDRAK_RL_MAX_NEW`, `IDRAK_RL_TEACHER`, `IDRAK_RL_TEACHER_DEVICE`, `IDRAK_CSHARP_PACKAGES`, `IDRAK_CSHARP_PROTECT`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Command sandbox: `IDRAK_SANDBOX`, `IDRAK_SANDBOX_PROGRAM`, `IDRAK_SANDBOX_IMAGE`, `IDRAK_SANDBOX_NETWORK`, `IDRAK_CODING_LANGUAGES`, `IDRAK_AGENT_COMMANDS`, `IDRAK_WRITE_POLICY`
- Set for the coding tools' commands: `NUGET_PACKAGES`, `MSBUILDDISABLENODEREUSE`, `UseSharedCompilation`

Also named in its help: `IDRAK_RL_`, `IDRAK_RL_DQN_`.

**Outputs and files**

- `--out`: where the adapter and the checkpoints go
- Checkpoints go to DIR/checkpoints after every `--save-every` iterations and at the end (or on Ctrl+C, after the current iteration);
- The adapter is written to DIR (`idrak tune` chat DIR, `idrak run` MODEL `--adapter` DIR use it).
- `IDRAK_RL_SHARDS`) `--spread` NAME how the episodes are cut into shards: blocks (runs in number order, a group's together; the default) or interleaved (`IDRAK_RL_SPREAD`) `--cluster` FILE train as one rank of a real cluster of the topology file (`idrak cluster init` writes one); on a node of several workers `IDRAK_RANK` names this process's (`--rank` stays the adapter's rank);
- `--json` prints one JSON document at the end.
- `--save-every` and `--evaluate-every` count steps too Each reads its `IDRAK_RL_`\* variable (dqn's: `IDRAK_RL_DQN_`\*); the command line wins.

**Examples**

```text
idrak reinforce Qwen/Qwen3-0.6B --env prompts --data math.jsonl --reward exact --algorithm grpo --group 8 -o runs/math
idrak reinforce Qwen/Qwen3-0.6B --env coding --suite tasks --algorithm grpo --group 8 --iterations 20 -o runs/rl-demo
idrak reinforce Qwen/Qwen3-0.6B --env coding --suite tasks --sandbox container -o runs/rl --resume
idrak reinforce Qwen/Qwen3-0.6B --env coding --suite tasks --algorithm grpo --teacher Qwen/Qwen3-8B -o runs/t
idrak reinforce Qwen/Qwen3-0.6B --env prompts --data chats.jsonl --algorithm distill --teacher Qwen/Qwen3-8B -o runs/d
idrak cluster sim --topology two.json -- reinforce Qwen/Qwen3-0.6B --data m.jsonl --algorithm grpo --shards 4 -o rl
idrak reinforce Qwen/Qwen3-0.6B --env prompts --data math.jsonl --reward exact --pairs group --loss dpo --group 4 -o runs/dpo
idrak reinforce --list
idrak reinforce --env cartpole --algorithm ppo --iterations 50 -o runs/cartpole
idrak reinforce --env cartpole --algorithm dqn --steps 50000 -o runs/cartpole-dqn
idrak reinforce --env pendulum --algorithm ppo --hidden 64,64 --iterations 200 -o runs/pendulum --resume
```

### idrak train

**Purpose:** Train a builder JSON network, or fine-tune an image model, on a CSV, image folders or annotated images.

```text
idrak train SPEC.json|MODEL --data FILE|FOLDER [-t COL]... [-o OUT] [options]
```

**What it does**

Image runs (an image model, `--augment`, `--loss`, `--metric`, `--eval`, `--decoder`, annotations or a \[classes, h, w\] output) read and augment samples on worker threads, stretched to the network's input; a fine-tuned family's normalization is applied as its preprocessing gives it. Losses, matchers, metrics, augmentations, decoders and reading orders are the library's or a plug-in's (`-P`), asked first; another name is refused naming both.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `SPEC.json` | required | the network as the builder writes it (NetworkBuilder.ToJson, `idrak suggest`'s network.json): `{"format": "idrak-network/1", "input": "Features", "shape": [9], "steps": [...]}` |
| `MODEL` | required | an image model to fine-tune, read through its family (a folder with config.json and safetensors or an .onnx file; the family from a plug-in, `-P` PLUGIN.dll); its weights are written as .ikw |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--data` | `FILE` |  | a CSV with a header (numbers; a class column may hold names), a folder with a folder of images per class (PNG, BMP, PGM, PPM, JPEG; fitted to the image input), a folder of images/ and masks/ (segmentation; a mask's grey level is the class, names in classes.txt), or an annotated dataset (COCO, YOLO, Pascal VOC, ...) |
| `--data-format` | `F` |  | auto (default), folder, masks, or an annotation format's name (coco, yolo, voc, ...) |
| `--eval` | `PATH` |  | image models: evaluation data, read as `--data` (instead of holding out `--validation`) |
| `-t`, `--target` | `COL` | the last column | the target column (repeatable; default: the last column) |
| `--ignore` | `A,B` |  | columns that are not features (an id, ...) |
| `--task` | `T` | from the network's output: \[classes\] classifies, \[classes, h, w\] segments, `--decoder` detec... | regression or classify; for images classify, segment, detect or line-recognition (default: from the network's output: \[classes\] classifies, \[classes, h, w\] segments, `--decoder` detects; a line recognizer's model says so, a builder network ending in \[steps, classes\] needs `--task` line-recognition) |
| `--augment` | `P` |  | image models: an augmentation pipeline, as text, run off the training thread: "flip, rotation(degrees=10), resized-crop(width=64, height=64, scale=0.5:1)" |
| `--loss` | `NAME` | cross-entropy for classes and pixels, giou for a detector's boxes | image models: a vision loss (focal, dice, giou, ...); default cross-entropy for classes and pixels, giou for a detector's boxes |
| `--matcher` | `NAME` | iou-threshold | detection: a box matcher (iou-threshold, the default, or hungarian) |
| `--metric` | `NAME` |  | image models: scored on the evaluation data at the end: accuracy (classification), or a vision metric (miou for segmentation, coco, voc or voc07 for detection; the defaults) |
| `--decoder` | `NAME` | the model's | detection: the decoder whose head trains the network (boxes-scores has none: a plug-in's, `-P`); default the model's |
| `--direction` | `D` |  | line recognition, a builder network: ltr (default) or rtl (lines flipped first) |
| `--reading-order` | `R` | for rtl, or bidi | line recognition, a builder network: the reading order that turns a transcription to its column order (runs, the default for rtl, or bidi); line images train with their NAME.txt transcriptions beside them, by the CTC loss, scored by cer and wer |
| `--epochs` | `N` | 100 | at most N epochs (default 100); `--patience` N: stop after N epochs without a better validation loss (default 20, 0: never) |
| `--lr`, `--batch` | `F,` | 0.001 | N learning rate (default 0.001) and batch size (default 32); a batch the device has no room for is split into micro-batches whose gradients add up |
| `--optimizer` | `NAME` |  | adamw (default), adam or sgd; `--weight-decay` F |
| `--validation` | `F` | 0.2, 0: none | the fraction held out for validation (default 0.2, 0: none); `--seed` N (default 1) |
| `--no-scale` | flag |  | keep the features (and a regression target) unscaled |
| `-o`, `--out` | `FILE` | the network's name, or SPEC's, .ikm | the model package (default: the network's name, or SPEC's, .ikm); a fine-tuned image model's weights (.ikw, read with `idrak predict` MODEL `--weights` FILE) |
| `--run` | `DIR` | CACHE/runs/TIME-NAME | the run folder (default CACHE/runs/TIME-NAME): run.json, network.json, scalers, the checkpoints last.ikw and best.ikw, and log.jsonl (`idrak runs`, `idrak resume` read them) |
| `-C`, `--config` | `FILE` |  | a train.json (from `idrak suggest`): the options above without the dashes ("target", "epochs", "lr", "batch", ...); options on the command line win (a common option) |
| `--cluster` | `FILE` |  | join a real cluster as one rank of the topology file (`idrak cluster init` writes one): its device count is the world size, and this host's node (`--node`) gives the rank |
| `--rank` | `N` |  | this process's rank, on a node of several workers (`IDRAK_RANK`) |
| `--node` | `NAME` |  | this machine's node of the file (the node named after this host; `IDRAK_CLUSTER_NODE`) |
| `--coordinator` | `H:P` |  | where rank 0 listens (the file's first node's address; `IDRAK_COORDINATOR`) |
| `--world-size` | `N` |  | the ranks of a cluster without a file, with `--coordinator` and `--rank` (`IDRAK_WORLD_SIZE`) |
| `--patience` | `N` | 20, 0: never | stop after N epochs without a better validation loss (default 20, 0: never |
| `--weight-decay` | `F` |  | as the help puts it: `--weight-decay` F |

The [common options](#common-options) apply as well.

**Environment variables**

181 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_ACTIVATION_ESTIMATE`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--run`: the run folder (default CACHE/runs/TIME-NAME): run.json, network.json, scalers, the checkpoints last.ikw and best.ikw, and log.jsonl (`idrak runs`, `idrak resume` read them)
- `--out`: the model package (default: the network's name, or SPEC's, .ikm); a fine-tuned image model's weights (.ikw, read with `idrak predict` MODEL `--weights` FILE)

**Examples**

```text
idrak train network.json --data houses.csv -t price -o houses.ikm
idrak train cnn.json --data ./shapes --epochs 40 -d vulkan:0
idrak train network.json --data houses.csv --config train.json
idrak train cnn.json --data ./shapes --augment "flip, rotation(degrees=10)" --eval ./shapes-test
idrak train unet.json --data ./scans --data-format masks --loss dice -o scans.ikm
idrak train ./detector --data ./coco/train.json --eval ./coco/val.json --metric coco -o tuned.ikw
idrak train crnn.json --task line-recognition --data ./lines --eval ./lines-test --direction rtl -o lines.ikm
idrak train network.json --data houses.csv --run run --cluster lan.json
```

### idrak resume

**Purpose:** Continue a training run from its last checkpoint (the remaining epochs, or `--epochs` N more).

```text
idrak resume RUN [--epochs N] [--steps N] [-o MODEL.ikm]
```

**What it does**

The run's data, split, scalers and settings are reused and its log continues. The checkpoint holds the weights only: the optimizer's moments and the learning-rate schedule start again. A pretraining run (`idrak pretrain`) goes on from its latest checkpoint with its optimizer's state, data order and rate, as if it had not stopped.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `RUN` | required | a run folder, its log.jsonl, or a name from `idrak runs list` |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--epochs` | `N` | what is left of the run's epochs | train N more epochs (default: what is left of the run's epochs) |
| `--steps` | `N` | what is left of its stages | a pretraining run: N more steps in its last stage (default: what is left of its stages) |
| `-o`, `--out` | `FILE` | the run's | the model package (default: the run's) |
| `--teacher` | `MODEL` |  |  |
| `--temperature` | `T` |  |  |
| `--alpha` | `A` |  |  |
| `--top-k` | `K` |  |  |
| `--teacher-device` | `D` |  |  a pretraining run's teacher, given again (a checkpoint does not keep it) |
| `--voices` | `DIR` |  | a voice run (`idrak voice train`): the store its voice is installed in again |
| `--cluster` | `FILE` |  |  |
| `--rank` | `N` |  |  |
| `--node` | `NAME` |  |  |
| `--coordinator` | `H` |  |  |
| `--world-size` | `N` |  |  continue the run as one rank of a real cluster (as `idrak train` and pretrain take them) |

The [common options](#common-options) apply as well.

**Environment variables**

172 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--out`: the model package (default: the run's)

**Examples**

```text
idrak resume 20261003-101500-houses
idrak resume ./runs/houses --epochs 50 -d cuda:0
idrak resume run --steps 1000
idrak resume runs/sara --steps 500   (a voice run: trains on and installs the voice again)
idrak resume run --cluster lan.json
```

### idrak runs list

**Purpose:** Training runs (from their JSON Lines logs): epochs, best epoch and loss, time, status.

```text
idrak runs list [FOLDER]
```

**Aliases:** `idrak runs`

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FOLDER` | optional | where the runs are (default CACHE/runs, where `idrak train` writes them); any folder of run folders or of JSON Lines telemetry logs |

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Arguments: FOLDER where the runs are (default CACHE/runs, where `idrak train` writes them); any folder of run folders or of JSON Lines telemetry logs Examples:

**Examples**

```text
idrak runs list
idrak runs list ./experiments --json
```

### idrak runs show

**Purpose:** One training run: settings, loss curves, epochs, best epoch, time, a cluster run's network share.

```text
idrak runs show RUN
```

**What it does**

A run trained on a cluster (`idrak cluster sim`, `--cluster`) also charts the share of each step spent waiting on the network: rank 0's gradient synchronisation time after its backward pass over the step's time (a pipeline's first stage: its time blocked on the others).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `RUN` | required | a run folder, a JSON Lines telemetry log, or a name from `idrak runs list`; `-v` lists every epoch |

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak runs show 20261003-101500-houses
idrak runs show training.jsonl --json
```

### idrak runs compare

**Purpose:** Training runs side by side: settings, best epoch and loss, time, and their validation curves.

```text
idrak runs compare RUN RUN [RUN...]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `RUN` | optional | run folders, JSON Lines telemetry logs, or names from `idrak runs list` |

**Options**

Only the [common options](#common-options).

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak runs compare 20261003-101500-houses 20261003-103000-houses
idrak runs compare a.jsonl b.jsonl --json
```

### idrak predict

**Purpose:** Run a model package (.ikm) or an image model on new rows or images: classes, boxes, masks or features.

```text
idrak predict MODEL [IMAGE|FOLDER|GLOB...] [-i FILE|FOLDER] [-o OUT] [options]
```

**What it does**

Image models run their family's preprocessing (resize, crop, normalization) on each image. A family or a decoder no plug-in hands over is refused naming the remedy (`-P`). Tables follow `--format` (csv, md); `-j` gives JSON.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a model package (.ikm) written by `idrak train` or Predictor.Save; or an image model read through its family: a folder (config.json with safetensors, or one .onnx file), a .safetensors or an .onnx file. The family and its decoder come from a plug-in: `-P` PLUGIN.dll (the library's decoder: boxes-scores). |
| `IMAGE` | optional | images, folders of images (searched with their subfolders) or patterns such as photos/\*.png |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-i`, `--input` | `FILE` |  | rows with the training's feature columns (by name; a target column is ignored), or an image or a folder of images (repeatable for image models) |
| `-o`, `--out` | `PATH` |  | rows with the predictions added (.csv, .jsonl, .json; one row per box for a detector); for a segmenter a folder of mask PNGs (one per image, its grey level the class), for a backbone a folder of .npy feature files |
| `--top` | `N` | 1 for a package, 5 for an image model | classification: the N most likely classes (default 1 for a package, 5 for an image model) |
| `--decoder` | `NAME detection:` | greedy | the decoder (a plug-in's or boxes-scores) instead of the one the model names; a line recognizer: the CTC decoder (greedy, the default, or beam) |
| `--threshold` | `F` | 0.25 | detection: the lowest score kept (default 0.25) |
| `--iou` | `F` | 0.5 | detection: a box overlapping a better one of its class by more is dropped (default 0.5) |
| `--max` | `N` | 100 | detection: the most boxes per image (default 100) |
| `--weights` | `FILE` |  | an image model: weights `idrak train` wrote (.ikw), read over the checkpoint's |
| `--batch` | `N` | measured on the device | an image model: at most N images at once (default: measured on the device; images whose preprocessing gives the same size run together, as many as fit in half its free memory) |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--out`: rows with the predictions added (.csv, .jsonl, .json; one row per box for a detector); for a segmenter a folder of mask PNGs (one per image, its grey level the class), for a backbone a folder of .npy feature files
- Arguments: MODEL a model package (.ikm) written by `idrak train` or Predictor.Save; or an image model read through its family: a folder (config.json with safetensors, or one .onnx file), a .safetensors or an .onnx file.

**Examples**

```text
idrak predict houses.ikm -i new-houses.csv
idrak predict shapes.ikm -i ./unlabelled -o predictions.csv --top 3
idrak predict ./resnet-tiny photo.png ./more --top 3
idrak predict ./detector street/*.jpg --threshold 0.4 -o boxes.csv
idrak predict ./detector street.jpg --decoder boxes-scores -j
idrak predict ./segmenter ./scans -o ./masks --format md
```

### idrak package

**Purpose:** Bundle a network, its weights, scalers and tokenizer from a folder into one model package (.ikm).

```text
idrak package --model DIR -o MODEL.ikm [--checkpoint best|last|FILE]
```

**What it does**

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-m`, `--model` | `DIR` |  | a folder with network.json and weights (.ikw): a run folder of `idrak train`, or your own; also taken when present: features.txt and targets.txt (scalers), tokenizer.json (a character or word tokenizer), training.json (what `idrak predict` reads) |
| `--checkpoint` | `W` | when present | which weights: best (default when present), last, or a .ikw file |
| `-o`, `--out` | `FILE` |  | the package to write |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: the package to write
- Options: `-m`, `--model` DIR a folder with network.json and weights (.ikw): a run folder of `idrak train`, or your own; also taken when present: features.txt and targets.txt (scalers), tokenizer.json (a character or word tokenizer), training.json (what `idrak predict` reads) `--checkpoint` W which weights: best (default when present), last, or a .ikw file `-o`, `--out` FILE the package to write Examples:

**Examples**

```text
idrak package --model ~/.cache/idrak/runs/20261003-101500-houses -o houses-last.ikm --checkpoint last
idrak package --model ./my-model -o my-model.ikm
```

### idrak distill

**Purpose:** Distil a teacher model into a student: its token probabilities (on the fly or precomputed) or its answers.

```text
idrak distill --teacher MODEL|FILE --student MODEL --data FILE... -o DIR [options]
```

**What it does**

```text
The student's adapter (LoRA, as idrak tune trains it) learns from the teacher. Four ways:
  logits      (default) the teacher's next-token distributions at every trained token, computed as the student
              trains (both models loaded; the teacher in inference mode, on any device). The loss is
              alpha · T² · KL(teacher ‖ student) at temperature T plus (1 − alpha) · the cross-entropy on the data.
              Teacher and student must share a vocabulary (the same tokenizer); a mismatch is refused.
  precompute  --precompute FILE writes the teacher's top-k logits for the data (k = --top-k, default 16) and
              stops; train later with --teacher FILE (the teacher is not loaded then). The loss uses the stored
              top k, renormalized: an approximation that drops the tail of each distribution.
  generate    --generate: the teacher answers the data's prompts (greedy; --reasoning keeps its reasoning) and the
              student fine-tunes on its answers, written to DIR/teacher-data.jsonl. Works across vocabularies.
  on-policy   --on-policy: the student answers the data's prompts itself (its live adapters, sampled), and learns
              the teacher's next-token distributions on exactly the tokens it sampled, so it learns where its own
              answers go wrong (Agarwal et al. 2024, the library's OnPolicyDistiller). A share --mix of each step's
              prompts trains on the data's own answers instead. Only the assistant's tokens train. A live teacher
              model of the same vocabulary (stored logits cannot cover new samples). On a cluster (idrak cluster
              sim -- distill --on-policy ..., or --cluster FILE) each step's prompts are cut into shards (--shards,
              --spread), each rank samples its shards' prompts, the samples are exchanged and every rank takes the
              same data-parallel step; rank 0 writes the adapter. The same shard count gives the same samples on any
              number of ranks.
```

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--teacher` | `MODEL\|FILE` |  | the model that teaches (a Hugging Face id, a folder, a .gguf file or an alias), or a teacher logits file written by `--precompute` |
| `--student` | `MODEL` |  | the model that learns (`-b`, `--base` MODEL is the same) |
| `--data` | `FILE` |  | the conversations, texts or prompts (repeatable): files, folders, hf: specs, as `idrak tune` reads them |
| `-o`, `--out` | `DIR` |  | where the student's adapter goes |
| `--temperature` | `T` | 1 | softens both distributions (default 1) |
| `--alpha` | `A` | 0.5 | weight of the distillation term, 0 to 1 (default 0.5; 1: the teacher alone) |
| `--top-k` | `K` | all on the fly, 16 with `--precompute` | tokens kept per position (default: all on the fly, 16 with `--precompute`) |
| `--precompute` | `FILE` |  | write the teacher's top-k logits for the data to FILE and stop |
| `--generate` | flag |  | train on answers the teacher writes instead of its probabilities |
| `--reasoning` | flag |  | with `--generate`: the teacher reasons and its reasoning is kept in the answers |
| `--keep-cut-off` | flag | left out | with `--generate`: keep answers cut off at `--max-new` (default: left out) |
| `--max-new` | `N` | 512 | with `--generate`: the longest answer in tokens (default 512); with `--on-policy`: the longest sampled answer (default 256) |
| `--batch-size` | `N` | 8 | with `--generate`: prompts answered together (default 8); with `--on-policy`: the prompts of each step (default 8) |
| `--on-policy` | flag |  | the student samples its own answers and learns the teacher's distributions on them |
| `--divergence` | `NAME` |  | with `--on-policy`: forward, reverse (default) or jsd (TeacherDivergences; `IDRAK_RL_DIVERGENCE`) |
| `--beta` | `B` | 0.5 | with `--on-policy` and jsd: the Jensen-Shannon weight, in (0, 1) (default 0.5) |
| `--mix` | `L` | 0 | with `--on-policy`: λ, the share of a step's prompts trained on the data's answers, 0 to 1 (default 0; `IDRAK_RL_DISTILL_MIX`) |
| `--steps` | `N` | `--epochs` passes over the prompts | with `--on-policy`: optimizer steps (default: `--epochs` passes over the prompts) |
| `--shards` | `N` | 0: one per rank, so one in one process | with `--on-policy`: the shards a step's prompts are cut into; a shard's prompts are answered together from a seed of its own, and on a cluster each rank answers its shards' (default 0: one per rank, so one in one process; `IDRAK_RL_SHARDS`) |
| `--spread` | `NAME` | runs of prompts | with `--on-policy`: blocks (runs of prompts, the default) or interleaved (`IDRAK_RL_SPREAD`) |
| `--teacher-device` | `D` | the student's | the teacher's device (default: the student's), e.g. cpu, cuda:1 and these options of `idrak tune` train: `--rank`, `--lora-alpha` (tune's `--alpha`), `--lr`, `--epochs`, `--max-length`, `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). `--json` prints one JSON document at the end with the output lines. |
| `--cluster` | `FILE` |  | train as one rank of a real cluster of the topology file (`idrak cluster init` writes one); on a node of several workers `IDRAK_RANK` names this process's (`--rank` stays the adapter's rank) |
| `--node` | `NAME` |  | this machine's node of the file (the node named after this host) |
| `--coordinator` | `H:P` |  | where rank 0 listens (the file's first node's address) |
| `--world-size` | `N` |  | the ranks of a cluster without a file, with `--coordinator` and `IDRAK_RANK` |
| `-b`, `--base` | `MODEL` |  | as the help puts it: `--student` MODEL the model that learns (`-b`, `--base` MODEL is the same) |
| `--rank` | value |  | as the help puts it: cpu, cuda:1 and these options of `idrak tune` train: `--rank`, `--lora-alpha` (tune's `--alpha`), `--lr`, `--epochs`, `--max-length`, |
| `--lora-alpha` | value |  | tune's `--alpha` |
| `--lr` | value |  | as the help puts it: cpu, cuda:1 and these options of `idrak tune` train: `--rank`, `--lora-alpha` (tune's `--alpha`), `--lr`, `--epochs`, `--max-length`, |
| `--max-length` | value |  | as the help puts it: cpu, cuda:1 and these options of `idrak tune` train: `--rank`, `--lora-alpha` (tune's `--alpha`), `--lr`, `--epochs`, `--max-length`, |
| `--batch-tokens` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--accumulate` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--targets` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--optimizer` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--weight-decay` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--momentum` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--schedule` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--warmup` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--min-lr` | value |  | as the help puts it: `--batch-tokens`, `--accumulate`, `--targets`, `--optimizer`, `--weight-decay`, `--momentum`, `--schedule`, `--warmup`, `--min-lr`, |
| `--adapter-type` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--adapter` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--context` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--gpu-memory` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--epochs` | value |  | as the help puts it: `--steps` N with `--on-policy`: optimizer steps (default: `--epochs` passes over the prompts) |
| `--eval` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--eval-fraction` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--eval-every` | value |  | as the help puts it: `--adapter-type`, `--adapter`, `--context`, `--gpu-memory`, `--eval`, `--eval-fraction`, `--eval-every`, |
| `--save-every` | value |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--system` | value |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--max-rows` | value |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--data-format` | value |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--images` | value |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--image-transform` | value |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--vision` | value |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--parts` | value |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--feature-cache` | value |  | a vision-language teacher reads the student's images as they are prepared |
| `--no-packing` | flag |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--checkpointing` | flag |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--no-checkpointing` | flag |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--recompute` | flag |  | as the help puts it: `--save-every`, `--system`, `--max-rows`, `--no-packing`, `--checkpointing`, `--no-checkpointing`, `--recompute`, |
| `--no-activation-estimate` | flag |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--no-graphs` | flag |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--cpu-optimizer` | flag |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--offload` | flag |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |
| `--no-dedup` | flag |  | as the help puts it: `--no-activation-estimate`, `--no-graphs`, `--cpu-optimizer`, `--no-dedup`, `--offload`, and for image records `--data-format`, `--images`, `--image-transform`, `--vision`, `--parts` and `--feature-cache` (a vision-language teacher reads the student's images as they are prepared). |

The [common options](#common-options) apply as well.

**Environment variables**

195 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_ACTIVATION_ESTIMATE`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Reinforcement learning: `IDRAK_RL_TEMPERATURE`, `IDRAK_RL_SHARDS`, `IDRAK_RL_SPREAD`, `IDRAK_RL_TURNS`, `IDRAK_RL_BEHAVIOR`, `IDRAK_RL_TEACHER_WEIGHT`, `IDRAK_RL_DIVERGENCE`, `IDRAK_RL_DISTILL_MIX`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: where the student's adapter goes
- Teacher and student must share a vocabulary (the same tokenizer); a mismatch is refused. precompute `--precompute` FILE writes the teacher's top-k logits for the data (k = `--top-k`, default 16) and stops; train later with `--teacher` FILE (the teacher is not loaded then).
- `--reasoning` keeps its reasoning) and the student fine-tunes on its answers, written to DIR/teacher-data.jsonl.
- On a cluster (`idrak cluster sim` -- distill `--on-policy` ..., or `--cluster` FILE) each step's prompts are cut into shards (`--shards`, `--spread`), each rank samples its shards' prompts, the samples are exchanged and every rank takes the same data-parallel step; rank 0 writes the adapter.
- `--json` prints one JSON document at the end with the output lines.

**Examples**

```text
idrak distill --teacher Qwen/Qwen3-8B --student Qwen/Qwen3-0.6B --data chats.jsonl -o adapters/d
idrak distill --teacher Qwen/Qwen3-8B --student Qwen/Qwen3-0.6B --data c.jsonl -o d
idrak distill --teacher Qwen/Qwen3-8B --student Qwen/Qwen3-0.6B --data c.jsonl --temperature 2 --alpha 0.8 -o d
idrak distill --teacher Qwen/Qwen3-8B --student Qwen/Qwen3-0.6B --data chats.jsonl --precompute t.topk
idrak distill --teacher t.topk --student Qwen/Qwen3-0.6B --data chats.jsonl -o adapters/d
idrak distill --teacher big-model --student small-model --data prompts.jsonl --generate -o adapters/s
idrak distill --teacher Qwen/Qwen3-8B --student Qwen/Qwen3-0.6B --data chats.jsonl --on-policy --mix 0.25 -o adapters/op
idrak distill --teacher t.topk --student Qwen/Qwen3-0.6B --data chats.jsonl -o adapters/d --cluster lan.json
idrak cluster sim --topology two.json -- distill --teacher big --student small --data c.jsonl --on-policy -o op
```

### idrak create

**Purpose:** Make a new model from a spec, its weights drawn from a seed, as a checkpoint to pretrain.

```text
idrak create SPEC.json -o FOLDER [options]
```

**What it does**

Makes a model that did not exist: the network SPEC describes, every weight drawn from `--seed`, written to FOLDER as a checkpoint of its family (config.json, model.safetensors, the tokenizer and a chat template that takes images), so run, chat, serve, tune and pretrain read it like any model. The family must be one that writes a spec as config.json (LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM, GemmaForCausalLM). `idrak create init` writes a SPEC to start from.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `SPEC.json` | required | {"format": "idrak-create/1", "architecture": ..., "spec": `{...}`, "tokenizer": ..., ...}, or the decoder spec alone (then `--architecture` and `--tokenizer`). The spec's keys are dim, layers, heads, ffDim and maxPositions; kvHeads (heads), headDim (dim / heads), vocabulary (the tokenizer's, rounded up to `--vocab-multiple`), rope (`{"theta": 10000}`), normEpsilon, activation (Silu, Gelu, Relu), tieEmbeddings (true) and the rest of DecoderSpec's are optional. Paths are read from SPEC's folder. |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--architecture` | `NAME` |  | the family (LlamaForCausalLM) |
| `--tokenizer` | `FILE` |  | the tokenizer.json (`idrak data tokenizer` learns one), or a model folder holding one |
| `--chat-template` | `FILE` | ChatML that takes image parts | a Jinja chat template (default: ChatML that takes image parts) |
| `--bos` | `TOKEN` |  | the token that begins a text (`<s>` when the tokenizer has it) |
| `--eos` | `TOKEN` |  | the token that ends a turn: generation stops at it (`<\|im_end\|>`) |
| `--pad` | `TOKEN` |  | the padding token (`<pad>` when the tokenizer has it) |
| `--stop` | `TOKEN` |  | another token generation stops at (repeat; `</s>` when the tokenizer has it) |
| `--init-std` | `X` |  | the normal draw's deviation of every weight matrix and embedding (0.02); 0 for Xavier-uniform matrices |
| `--vocab-multiple` | `N` |  | a spec without a vocabulary takes the tokenizer's, rounded up to a multiple of N (64) |
| `--decoder` | `MODEL` |  | start the decoder from this model's weights (a text model pretrained first; its spec must be SPEC's), the rest drawn |
| `--overwrite` | flag |  | write into a folder that already holds files |
| `--seed` | `N` |  | the seed the weights are drawn from (0) (a common option) |
| `-o`, `--out` | `FOLDER` |  | the model folder to write |

The [common options](#common-options) apply as well.

**Environment variables**

110 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the model folder to write
- Makes a model that did not exist: the network SPEC describes, every weight drawn from `--seed`, written to FOLDER as a checkpoint of its family (config.json, model.safetensors, the tokenizer and a chat template that takes images), so run, chat, serve, tune and pretrain read it like any model.
- The family must be one that writes a spec as config.json (LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM, GemmaForCausalLM). `idrak create init` writes a SPEC to start from.
- Arguments: SPEC.json {"format": "idrak-create/1", "architecture": ..., "spec": `{...}`, "tokenizer": ..., ...}, or the decoder spec alone (then `--architecture` and `--tokenizer`).

**Examples**

```text
idrak create init -o spec.json
idrak create spec.json -o my-model --seed 1
idrak create spec.json -o my-model --tokenizer tokenizer.json --architecture Qwen3ForCausalLM
idrak create init --vision -o vision-spec.json
idrak create vision-spec.json -o my-vlm --decoder my-model
idrak create vision-spec.json -o my-vlm
idrak pretrain my-model -o run --tokens tokens.bin --steps 2000
```

### idrak create init

**Purpose:** Write a spec file to make a new model from (`idrak create`), every setting explained.

```text
idrak create init [-o SPEC.json] [--vision | --audio TASK]
```

**What it does**

Writes a spec file for `idrak create`: the family, the network's sizes (small ones to change: nothing in Idrak prefers a size), the tokenizer and the special tokens, every key with a comment. With `--vision`, a vision-language model of the IdrakVision family (Idrak.Vision.Plugins). With `--audio`, an IdrakAudio model (Idrak.Audio.Plugins): audio-language (a chat model that hears), ctc or seq2seq (a speech recognizer) or tts (a synthesizer). Comments and trailing commas are allowed in the file.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the file to write (spec.json) |
| `--vision` | flag |  | a vision-language model (IdrakVision): the tower, projector and image settings too |
| `--audio` | `T` |  | an IdrakAudio model: audio-language, ctc, seq2seq or tts |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: the file to write (spec.json)
- Writes a spec file for `idrak create`: the family, the network's sizes (small ones to change: nothing in Idrak prefers a size), the tokenizer and the special tokens, every key with a comment.
- Options: `-o`, `--out` FILE the file to write (spec.json) `--vision` a vision-language model (IdrakVision): the tower, projector and image settings too `--audio` T an IdrakAudio model: audio-language, ctc, seq2seq or tts Examples:

**Examples**

```text
idrak create init -o spec.json
idrak create spec.json -o my-model
idrak create init --vision -o vision-spec.json
idrak create vision-spec.json -o my-vlm --decoder my-model
idrak create init --audio ctc -o asr-spec.json
idrak create init --audio audio-language -o audio-spec.json
```

### idrak pretrain

**Purpose:** Train every weight of a model (one made with `idrak create`) on token files and records, in stages.

```text
idrak pretrain MODEL [--config pretrain.json] [-o RUN] [options]
```

**What it does**

Trains every parameter of MODEL (a folder `idrak create` wrote, or any float32 model) on token files (`idrak data tokens` writes them) and conversation records, in the stages of `--config`, or one stage from the options below. Each step draws sequences from the stage's sources by their weights, packs them into rows of `--max-length` and trains on them; the device's memory decides batches, recomputation and checkpointing as it does for `idrak tune`. Checkpoints (RUN/checkpoint-STEP) are model folders with the optimizer's state; Ctrl+C writes one, and `idrak resume` RUN continues where the run stopped. `idrak pretrain init` writes a pretrain.json to start from.

A speech model (a recognizer whose objective is ctc or seq2seq, or a synthesizer, of one of the tool's audio families: `idrak help` audio) trains on transcribed speech instead: `--data` transcripts.jsonl (`{"audio", "text"}` rows; a folder or zip of name.wav beside name.txt) with `--audio` DIR\|ZIP, the step, rate and checkpoint options below, and these: `--batch-seconds` S (audio seconds a step; auto, the default, as many as the device holds), `--metric` cer\|wer (the held-out score), `--decoder` greedy\|beam and `--beam` N (how a CTC model reads the held-out sounds), `--augment` speed,noise,spec-mask, `--clean` highpass,denoise,trim,normalize (every recording cleaned before its features; `--clean-settings` F its JSON) or an audio pipeline, `--clean` "highpass=80, dehum=50, denoise=1.5, normalize=`-20`" (`idrak audio processors` lists them), `--min-seconds` and `--max-seconds` S (utterances left out), `--skip-missing` (rows whose sound is missing), `--source` KIND (the speech source kind; told from the paths), `--feature-cache` memory\|disk\|none (disk); a synthesizer reads `--durations` alignments.jsonl (`idrak data audio` `--align` MODEL writes it) and `--duration-weight` W (1); a CTC recognizer learns from a CTC `--teacher`'s frame posteriors with `--alpha` and `--temperature` (0.5, 2). A recognizer whose prompt names a language and task (Whisper) is fine-tuned in `--language` CODE and `--task` transcribe\|translate (default: its generation\_config.json's; a multilingual one needs a language); its checkpoints are folders transformers reads. `-C` takes the trainer's options as JSON (batch\_seconds, learning\_rate, …, with "train" and "evaluation" sources).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | a model folder (`idrak create` writes one) or a Hugging Face id (from the cache, else downloaded) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-C`, `--config` | `FILE` |  | the run's stages and settings (pretrain.json); the options below then change it (a common option) |
| `--tokens` | `FILE` |  | a token file to train on (repeat for several; one stage) |
| `--token-type` | `T` |  | the integer type token files store ids in, for files without the record `idrak data tokens` writes beside them: uint16, int32, ... (u16 for short; auto: the record's) |
| `--data` | `FILE` |  | conversation records to train on (messages or sharegpt JSON Lines; repeat) |
| `--images` | `DIR\|ZIP` |  | where the records' images are |
| `--audio` | `DIR\|ZIP` |  | where the records' sounds are (an audio-language model's records) |
| `--image-transform` | `T` |  | how record images are prepared (grayscale, max\_width=1024, …; the vision families') |
| `--vision` | `K=V` |  | a vision option of the model's family (repeat) |
| `--feature-cache` | `NAME` |  | where image features of frozen stages are kept: memory or disk (memory) |
| `--sequences` | `N` | a step's rows are filled | exactly N sequences a step (by default a step's rows are filled) |
| `--teacher` | `MODEL` |  | learn a teacher's token distributions too (a model of the same vocabulary; one that reads images for image records) |
| `--temperature` | `T` |  | the distillation temperature (1) |
| `--alpha` | `A` |  | the teacher's share of the loss, 0 to 1 (0.5) |
| `--top-k` | `K` |  | keep the teacher's K most likely tokens per position (all) |
| `--teacher-device` | `D` |  | the teacher's device (the model's) |
| `--weight` | `NAME=W` |  | a source's share of each step: tokens=3 (`--tokens`), data=1 (`--data`); 1 each; a name the run has no source for fails |
| `--steps` | `N` |  | the stage's optimizer steps (1000) |
| `--trained` | `PARTS` |  | what trains: decoder, embeddings, head, tower, projector, the model's parts' (audio-encoder, audio-projector), all (decoder,embeddings,head) |
| `--language` | `CODE` |  | a speech recognizer's language, where its prompt names one (Whisper) |
| `--task` | `T` |  | a speech recognizer's task, where its prompt names one: transcribe or translate |
| `--lr` | `X` |  | the peak learning rate (3e-4) |
| `--min-lr` | `X` |  | the rate at the end (0) |
| `--warmup` | `F` |  | the share of steps warming up (0.03) |
| `--schedule` | `NAME` |  | cosine, linear, constant or wsd (cosine) |
| `--max-length` | `N` |  | the window and row length in tokens (2048, at most the model's) |
| `--batch-tokens` | `N` |  | positions per micro-batch (4096) |
| `--accumulate` | `N` |  | micro-batches per step (1) |
| `--optimizer` | `NAME` |  | adamw, adam or sgd (adamw) |
| `--weight-decay` | `X` |  | (0.1) |
| `--clip` | `X` |  | the gradient norm clipped to, 0 for none (1) |
| `--save-every` | `N` |  | steps between checkpoints (each stage's end only) |
| `--keep` | `N` |  | checkpoints kept, 0 for all (3) |
| `--eval` | `FILE` |  | held-out token files or records (repeat), scored at each stage's end or `--eval-every` |
| `--eval-every` | `N` |  | steps between evaluations |
| `--checkpointing` | flag |  | recompute each block's activations from the start (else measured) |
| `--no-checkpointing` | flag |  | never |
| `--recompute` | flag |  | recompute the feed-forward activations from the start |
| `--host-optimizer` | flag |  | the optimizer's update on the CPU, its state in system memory |
| `--no-packing` | flag |  | one sequence a row |
| `--no-graphs` | flag |  | no recorded step graphs |
| `--log-every` | `N` |  | a line every N steps (10) |
| `--seed` | `N` |  | the data order's seed (0) (a common option) |
| `-o`, `--out` | `RUN` |  | the run folder (a new one under the runs folder) |
| `--cluster` | `FILE` |  | train as one rank of a real cluster of the topology file (`idrak cluster init` writes one): its device count is the world size, and this host's node (`--node`) gives the rank |
| `--rank` | `N` |  | this process's rank, on a node of several workers (`IDRAK_RANK`) |
| `--node` | `NAME` |  | this machine's node of the file (the node named after this host; `IDRAK_CLUSTER_NODE`) |
| `--coordinator` | `H:P` |  | where rank 0 listens (the file's first node's address; `IDRAK_COORDINATOR`) |
| `--world-size` | `N` |  | the ranks of a cluster without a file, with `--coordinator` and `--rank` (`IDRAK_WORLD_SIZE`) |
| `--placement` | `P` |  | single or pipeline: the whole model on every rank, or a stage each (`IDRAK_CLUSTER_PLACEMENT`) |
| `--stages` | `N` |  | a pipeline's stages, dividing the ranks (`IDRAK_CLUSTER_STAGES`) |
| `--stage-layers` | `L` |  | the layers each stage holds, such as 3,5,2 (sized by each rank's measured memory; `IDRAK_CLUSTER_STAGE_LAYERS`) |
| `--batch-seconds` | `S` | auto | audio seconds a step; auto, the default, as many as the device holds |
| `--metric` | `cer\|wer` |  | the held-out score |
| `--augment` | `speed,noise,spec-mask` | speed,noise,spec-mask | as the help puts it: `--beam` N (how a CTC model reads the held-out sounds), `--augment` speed,noise,spec-mask, `--clean` highpass,denoise,trim,normalize (every recording cleaned before its features; |
| `--clean` | `highpass,denoise,trim,normalize` | highpass,denoise,trim,normalize | every recording cleaned before its features; `--clean-settings` F its JSON |
| `--clean-settings` | `F` |  | as the help puts it: `--clean-settings` F its JSON) or an audio pipeline, `--clean` "highpass=80, dehum=50, denoise=1.5, normalize=`-20`" (`idrak audio processors` lists them), |
| `--durations` | value |  | `idrak data audio` `--align` MODEL writes it |
| `--duration-weight` | `W` |  | 1 |
| `--min-seconds` | value |  | as the help puts it: `--min-seconds` and `--max-seconds` S (utterances left out), `--skip-missing` (rows whose sound is missing), `--source` KIND (the speech source kind; |
| `--max-seconds` | `S` |  | utterances left out |
| `--decoder` | `greedy\|beam` |  | as the help puts it: auto, the default, as many as the device holds), `--metric` cer\|wer (the held-out score), `--decoder` greedy\|beam and |
| `--beam` | `N` |  | how a CTC model reads the held-out sounds |
| `--source` | `KIND` |  | the speech source kind; told from the paths |
| `--skip-missing` | flag |  | rows whose sound is missing |

The [common options](#common-options) apply as well.

**Environment variables**

195 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `IDRAK_ESPEAK`, `IDRAK_ESPEAK_VOICE`, `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_RNNOISE_MODEL`, `IDRAK_FLAC_VERIFY_MD5`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the run folder (a new one under the runs folder)
- Trains every parameter of MODEL (a folder `idrak create` wrote, or any float32 model) on token files (`idrak data tokens` writes them) and conversation records, in the stages of `--config`, or one stage from the options below.
- Ctrl+C writes one, and `idrak resume` RUN continues where the run stopped. `idrak pretrain init` writes a pretrain.json to start from.

**Examples**

```text
idrak data tokens corpus.txt --tokenizer tokenizer.json -o tokens.bin
idrak create spec.json -o my-model
idrak pretrain my-model --tokens tokens.bin --steps 2000 --lr 6e-4 -o run -d cuda:0
idrak pretrain my-vlm --data pages.jsonl --images pages.zip --trained tower,projector
idrak pretrain my-audio-lm --data talks.jsonl --audio clips.zip --trained audio-encoder,audio-projector
idrak pretrain my-ctc --data train.jsonl --audio clips --eval dev.jsonl --batch-seconds 120
idrak pretrain my-tts --data train.jsonl --audio clips --durations alignments.jsonl
idrak pretrain ./whisper-small --data train.jsonl --audio clips --eval dev.jsonl --language ar --steps 500 --lr 1e-5
idrak pretrain init -o pretrain.json
idrak pretrain my-model -C pretrain.json -o run
idrak pretrain my-model --tokens tokens.bin -o run --cluster lan.json --placement pipeline
idrak resume run
idrak runs show run
```

### idrak pretrain init

**Purpose:** Write a pretrain.json (stages, sources and settings) to start a pretraining run from.

```text
idrak pretrain init [-o pretrain.json]
```

**What it does**

Writes the stages and settings of a pretraining run for `idrak pretrain` `--config`: a text stage on token files, then a stage on records, every key with a comment. Comments and trailing commas are allowed; paths are read from the file's folder.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the file to write (pretrain.json) |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: the file to write (pretrain.json)
- Options: `-o`, `--out` FILE the file to write (pretrain.json) Examples:

**Examples**

```text
idrak pretrain init -o pretrain.json
idrak pretrain my-model -C pretrain.json -o run
idrak pretrain my-model --tokens tokens.bin -o run --cluster lan.json --placement pipeline
```

## Cluster commands

### idrak cluster init

**Purpose:** Builds a cluster topology file, asking for each input with a suggestion from this machine.

```text
idrak cluster init [-o topology.json] [--yes] [--dry-run] [--nodes N] [--names A,B] [--address HOST:PORT]
idrak cluster init [--devices LIST;LIST] [--memory SIZES;SIZES] [--intra LINK] [--inter LINK]
idrak cluster init [--override A,B=LINK;...] [--override-address HOST,HOST;...] [--seed N] [--failures MODEL]
```

**What it does**

Asks how many machines (nodes) the cluster has, their names (host names: a process finds its node by its host's name), the first one's address (where rank 0 listens), each machine's devices (one rank each; a device named twice is two ranks on one card) and each device's memory cap, the links inside and between machines, and the seed and failure model of simulated runs; a pair with a link of its own (a cable) is asked each end's address on it when the cable has a subnet of its own. Each question says what the input means, with a suggestion from this machine: its devices and their memory, its host name, its address, the speed its network adapter reports and its adapters off the LAN. An option answers its question in advance.

Sizes take B, KB, MB, GB, TB, all powers of 1,024 (GiB the same). A link name may end in its rate in bits a second (ethernet-2.5g, wifi-300m).

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the file to write (topology.json) |
| `-y`, `--yes` | flag |  | no questions: the options, then the suggestions |
| `--dry-run` | flag |  | print the file instead of writing it |
| `--nodes` | `N` |  | how many machines |
| `--names` | `A,B` |  | their names, in order |
| `--address` | `H:P` |  | the first machine's address |
| `--devices` | `L;L` |  | each machine's devices, machines separated by ';' (cuda:0,cuda:0;cuda:0) |
| `--memory` | `S;S` |  | each device's cap, as `--devices` (8GB,8GB;6GB; empty for the device's own) |
| `--intra` | `LINK` |  | the link between different devices of one machine (pcie, nvlink-900g) |
| `--inter` | `LINK` |  | the link between machines (ethernet-1g, direct-link-10g) |
| `--override` | `O` |  | pairs with a link of their own (desk,mini=direct-link-10g;...) |
| `--override-address` | `A` |  | each override's two ends' addresses on its own link, overrides separated by ';' (10.0.0.1,10.0.0.2; a side left empty takes its node's address) |
| `--seed` | `N` |  | the seed of simulated runs (a common option) |
| `--failures` | `M` |  | the failure model of simulated runs |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_CLUSTER_PROBE_BYTES` | 32 MiB (at most an eighth of the free memory) | The bytes a link measurement copies (same-device, shared-memory, pcie) |

**Outputs and files**

- `--out`: the file to write (topology.json)

**Examples**

```text
idrak cluster init
idrak cluster init -y --nodes 3 --names desk,mini,old --devices "cuda:0,cuda:0;cuda:0;cuda:0" --memory "8GB,8GB;8GB;6GB"
idrak cluster init -y --nodes 2 --names desk,mini --override desk,mini=direct-link-10g --override-address 10.0.0.1,10.0.0.2
idrak cluster inspect topology.json
```

### idrak cluster inspect

**Purpose:** Shows a topology file: its ranks, its links and the time an all-reduce would take on it.

```text
idrak cluster inspect FILE [--bytes SIZE] [--unit UNIT]
```

**What it does**

Reads the topology file (`idrak cluster init` writes one) and checks it: the node this machine is (by its host name), every rank with its node, device and memory cap, each kind of link the ranks use with its bandwidth and latency (links measured on this machine are measured now), the network time an all-reduce of SIZE would take on the topology with each algorithm (ring, naive, hierarchical; the default marked), played on the simulator's virtual clock, and the transport the selector picks for each pair of ranks in a simulation here.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | the topology file |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--bytes` | `SIZE` |  | the all-reduce whose time is predicted (100MB; B, KB, MB, GB, TB, powers of 1,024) |
| `--unit` | `UNIT` | per value, the largest unit it fills | the unit sizes and bandwidths are shown in: B, KB, MB, GB or TB (powers of 1,024; KiB and the rest the same); default: per value, the largest unit it fills |

The [common options](#common-options) apply as well.

**Environment variables**

83 variables from the [environment table](#environment-variables) affect this command, by group:

- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`, `IDRAK_CLUSTER_PROBE_BYTES`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak cluster inspect topology.json
idrak cluster inspect topology.json --bytes 1GB --unit GB
idrak cluster inspect topology.json --bytes 1GB -j
```

### idrak cluster sim

**Purpose:** Runs training on a simulated cluster: every rank of a topology file in this process.

```text
idrak cluster sim --topology FILE [options] -- pretrain|tune|train|resume|reinforce|distill ARGS
```

**What it does**

Runs the training command after -- once per rank of the topology file: every rank a thread of this process on a device carved from the physical device its entry names (the entry's memory as a hard cap), the ranks joined by the simulated transport. Each step's rows are shared across the ranks and the gradients summed after the backward pass, so the run trains as one process would; rank 0 writes the run (pretrain `-o` RUN, tune `-o` DIR, train `--run` DIR, resume RUN, reinforce `-o` DIR) and its output is shown. reinforce spreads each rollout's episodes over the ranks by shards (`--shards`, `--spread`; `IDRAK_RL_SHARDS`, `IDRAK_RL_SPREAD`) and gathers them, so with the same shard count a seeded run plays the episodes one process plays; rank 0 writes the adapter, its manifest, the checkpoints and the log, and `--resume` goes on from the checkpoint. distill runs with `--on-policy` (distill `-o` DIR): each step's prompts are cut into the same shards, each rank samples its shards' and the samples are exchanged; rank 0 writes the adapter (distill's other ways, which write teacher files or pass over fixed data, do not run here). Each training step draws the failure model's faults from the seed (a slow worker, a lossy link, a late joiner that sits out its first steps while the others train them, a dropped worker that ends the run naming it); the faults injected are listed with their replay key, and the event log (faults, each rank's clock per step) is written to the run folder as it goes (`idrak cluster replay` reads it; tune and reinforce write none into their adapter folder). At the end each rank's network time on the virtual clock (what the cluster the file describes would spend on its links) is printed beside the wall time. With `--mode` localhost every rank is a process of its own, joined by the real transports (shared memory inside a node, TCP between nodes) paced to the links' profiles (`IDRAK_CLUSTER_THROTTLE`=0 lets them run free); one line per rank shows its progress; faults are the simulated transport's, so a localhost run has none. With `--check-prediction` the run is profiled (in-process): cold and warm apart (`IDRAK_PROFILE_WARM` warm runs, 1 here; the later runs train into folders of their own, removed after), the probes' rows (cpu, memory, the device's kernels where it times them, the network's collectives, transfers and gradient buckets, the cluster's simulated links) and the step measured here beside the step predicted for the topology's links. The other cluster settings come from the `IDRAK_CLUSTER_` variables (`idrak env` lists them). The settings the library suggests from the first warm steps (local SGD, gradient accumulation, the bucket size, top-k, the hierarchical collective; never applied) are shown once each above the progress line and kept in the run's log (`idrak suggest` RUN lists them). With `--dashboard` the run is shown in a browser while it goes (`idrak cluster ui`'s page): its ranks, links, losses and faults; pause, resume, stop with a checkpoint, and faults injected at the next step (in-process; a localhost run takes no faults). Every command it runs is steered: pretrain, tune, train and resume pause and stop at a step, writing that step's checkpoint; reinforce at an iteration (the ranks agree on it), writing its checkpoint and the adapter so far, with its iterations, rewards and pass rate shown from DIR/log.jsonl.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `COMMAND ARGS` | required | after --: the training command to run on every rank (pretrain, tune, train, resume, reinforce or distill) with its own arguments |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--topology` | `FILE` |  | the topology file (`idrak cluster init` writes one) |
| `--mode` | `M` |  | in-process (threads, the virtual clock) or localhost (processes) (`IDRAK_CLUSTER_MODE`) |
| `--collective` | `NAME` |  | the collective algorithm: ring, naive or hierarchical (hierarchical with several nodes) |
| `--local-sgd` | `K` |  | average the weights every K steps instead of the gradients every step |
| `--bucket-bytes` | `N` |  | a gradient bucket's size, such as 64KiB (measured on the first step) |
| `--topk` | `F` |  | send each rank's largest share F of the gradient values (0 to 1) |
| `--failures` | `MODEL` |  | the failure model: none, slow-worker, dropped-worker, link-loss, partition, late-join or mixed (the file's) |
| `--seed` | `N` |  | the seed of the simulation's jitter and faults (the file's) (a common option) |
| `--placement` | `P` |  | single or pipeline: the whole model on every rank, or a stage each (pretrain) |
| `--stages` | `N` |  | a pipeline's stages, dividing the ranks (one per rank) |
| `--stage-layers` | `L` |  | the layers each stage holds, such as 3,5,2 (sized by each rank's measured memory) |
| `--event-log` | `FILE` |  | where the event log goes (the run folder's cluster-events.idrklog) |
| `--check-prediction` | flag |  | profile the run: the probes' rows and the predicted step beside the measured |
| `--dashboard` | flag |  | show and steer the run in a browser (127.0.0.1, `IDRAK_CLUSTER_UI_HOST`) |
| `--port` | `N` |  | the dashboard's port (`IDRAK_CLUSTER_UI_PORT`; 0: one the system picks) |
| `--no-browser` | flag |  | print the dashboard's address instead of opening it |

The [common options](#common-options) apply as well.

**Environment variables**

87 variables from the [environment table](#environment-variables) affect this command, by group:

- The tool: `IDRAK_API_KEY`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`, `IDRAK_CLUSTER_UI_PORT`, `IDRAK_CLUSTER_UI_HOST`, `IDRAK_CLUSTER_UI_HISTORY`, `IDRAK_CLUSTER_UI_POLL`

Also named in its help: `IDRAK_CLUSTER_`, `IDRAK_PROFILE_WARM`, `IDRAK_RL_SHARDS`, `IDRAK_RL_SPREAD`.

**Outputs and files**

- `--event-log`: where the event log goes (the run folder's cluster-events.idrklog)
- Each step's rows are shared across the ranks and the gradients summed after the backward pass, so the run trains as one process would; rank 0 writes the run (pretrain `-o` RUN, tune `-o` DIR, train `--run` DIR, resume RUN, reinforce `-o` DIR) and its output is shown. reinforce spreads each rollout's episodes over the ranks by shards (`--shards`, `--spread`;
- At the end each rank's network time on the virtual clock (what the cluster the file describes would spend on its links) is printed beside the wall time.

**Examples**

```text
idrak cluster init -y --nodes 1 --devices cpu,cpu -o two.json
idrak cluster sim --topology two.json -- pretrain my-model --tokens tokens.bin --steps 100 -o run
idrak cluster sim --topology two.json --mode localhost -- pretrain my-model --tokens tokens.bin -o run
idrak cluster sim --topology two.json --failures slow-worker --seed 7 -- pretrain my-model --tokens t.bin -o run
idrak cluster sim --topology two.json --placement pipeline -- pretrain my-model --tokens t.bin -o run
idrak cluster sim --topology two.json --check-prediction -- train network.json --data houses.csv --run run
idrak cluster sim --topology two.json -- tune train my-model chats.jsonl -o adapters/chat
idrak cluster sim --topology two.json -- reinforce my-model --data prompts.jsonl --algorithm grpo --shards 4 -o rl
idrak cluster sim --topology two.json -- distill --teacher big --student small --data c.jsonl --on-policy -o op
idrak cluster sim --topology two.json --dashboard -- pretrain my-model --tokens tokens.bin --steps 500 -o run
```

### idrak cluster start

**Purpose:** Starts this machine's ranks of a cluster: the command once per rank of its node.

```text
idrak cluster start --topology FILE [--node NAME] -- COMMAND [ARGS]
```

**Needs from its host:** CommandNeeds . ChildProcesses, CommandNeeds . NetworkListener

**What it does**

Starts COMMAND once per rank of this machine's node in the topology file (the node named after this host, or `--node`), each process given its rank, the world size, its node, its device, the coordinator and the run's name in its environment (`IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_CLUSTER_NODE`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_RUN`); the cluster key travels in `IDRAK_CLUSTER_KEY` from this environment, never on a command line. In a terminal one line per rank shows its state, its pace and its last line (an idrak command's own progress and time left); otherwise every line prints as "rank N: ...". When one rank fails the others are ended, and none outlives this command. Run the same line on every machine of the cluster; an idrak command (pretrain) joins the cluster by itself.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `COMMAND ARGS` | required | after --: the command to start once per rank of this machine's node, with its arguments |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--topology` | `FILE` |  | the topology file (`idrak cluster init` writes one; its first node's address is the coordinator) |
| `--node` | `NAME` |  | this machine's node (the node named after this host) |

The [common options](#common-options) apply as well.

**Environment variables**

82 variables from the [environment table](#environment-variables) affect this command, by group:

- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`

**Outputs and files**

- In a terminal one line per rank shows its state, its pace and its last line (an idrak command's own progress and time left); otherwise every line prints as "rank N: ...".
- Options: `--topology` FILE the topology file (`idrak cluster init` writes one; its first node's address is the coordinator) `--node` NAME this machine's node (the node named after this host) Examples:

**Examples**

```text
idrak cluster start --topology lan.json -- idrak pretrain my-model --tokens tokens.bin --steps 1000 -o run
idrak cluster start --topology lan.json --node mini -- idrak cluster bench --topology lan.json
```

### idrak cluster bench

**Purpose:** Measures the bandwidth and latency of every pair of ranks of a cluster, cold and warm apart.

```text
idrak cluster bench --topology FILE [--bytes N] [--rounds N] [--concurrent] [--node NAME | --localhost]
```

**Needs from its host:** CommandNeeds . ChildProcesses, CommandNeeds . NetworkListener

**What it does**

Measures every pair of ranks of the topology file over the transport the cluster would use for it, one pair at a time: half the round trip of an empty message (latency) and a message of `--bytes` with its answer (bandwidth). The first round (cold: connections, compiling) is shown apart from the median of the warm ones. Run it on every machine of the cluster, as `idrak cluster start` runs a command: each starts its node's ranks, and the machine of rank 0 prints the table. With `--localhost` every rank of the file runs on this machine, the links paced to their profiles (`IDRAK_CLUSTER_THROTTLE`=0 measures this machine's own pipes). `--concurrent` also measures, between every two machines of two or more ranks, as many pairs at once as the smaller holds: what they move together against one pair alone shows a network adapter the machine's ranks share. `-j` prints the rows as JSON, the input of `idrak cluster calibrate`.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--topology` | `FILE` |  | the topology file (`idrak cluster init` writes one) |
| `--bytes` | `N` |  | the message the bandwidth is measured with: B, KB, MB, GB (16MB) |
| `--rounds` | `N` |  | the warm rounds after the cold one (5) |
| `--concurrent` | flag |  | also measure the pairs between two machines at once (a shared network adapter) |
| `--node` | `NAME` |  | this machine's node (the node named after this host) |
| `--localhost` | flag |  | every rank of the file on this machine, paced to the links |

The [common options](#common-options) apply as well.

**Environment variables**

82 variables from the [environment table](#environment-variables) affect this command, by group:

- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`

**Outputs and files**

- Run it on every machine of the cluster, as `idrak cluster start` runs a command: each starts its node's ranks, and the machine of rank 0 prints the table.

**Examples**

```text
idrak cluster bench --topology lan.json
idrak cluster bench --topology two.json --localhost --bytes 4MB --rounds 3 -j
idrak cluster bench --topology lan.json --concurrent -j > bench.json
```

### idrak cluster replay

**Purpose:** Replays a simulated run's fault schedule and clock through a step, and reruns the step.

```text
idrak cluster replay --topology FILE --step N [--seed S] [--failures M] [--from LOG] [-- COMMAND ARGS]
```

**What it does**

A simulated run draws its faults from (seed, step) alone and charges its virtual clock from each message's identity, so a run of the same seed through the same step is the same bit for bit. Without a command, prints the faults the failure model draws on the topology from the seed for steps 0 to N, with the replay key a fault's message names; a run steered from the dashboard also has its live faults, which `--from` takes from its event log and a rerun injects again at their steps. With a training command after -- (as `idrak cluster sim` takes it, into a run folder of its own), runs it again through step N: every rank sits out the steps after it, and each rank's clock as it began step N is printed, read from the run's event log. `--from` LOG (a run's cluster-events.idrklog, which `idrak cluster sim` writes in its run folder) compares the faults and, after a rerun, every rank's clock through step N with that run's, bit for bit, and names the first that differs; the rerun takes the cluster advisor's setting and decisions from it (a log joined from the journal of a run that never ended does not know the decisions: the rerun's advisor decides as it measures).

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--topology` | `FILE` |  | the topology file the run used |
| `--step` | `N` |  | the step to replay through (`IDRAK_CLUSTER_REPLAY_STEP`) |
| `--failures` | `MODEL` |  | the failure model (the file's; `IDRAK_CLUSTER_FAILURES`) |
| `--from` | `LOG` |  | a run's event log to compare with (its seed, failure model and clocks) |
| `--event-log` | `FILE` |  | where the rerun's event log goes (its run folder's cluster-events.idrklog) |
| `--seed` | `S` |  | the run's seed (the file's; the log's with `--from`) (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

82 variables from the [environment table](#environment-variables) affect this command, by group:

- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`

**Outputs and files**

- `--event-log`: where the rerun's event log goes (its run folder's cluster-events.idrklog)
- Without a command, prints the faults the failure model draws on the topology from the seed for steps 0 to N, with the replay key a fault's message names; a run steered from the dashboard also has its live faults, which `--from` takes from its event log and a rerun injects again at their steps.
- With a training command after -- (as `idrak cluster sim` takes it, into a run folder of its own), runs it again through step N: every rank sits out the steps after it, and each rank's clock as it began step N is printed, read from the run's event log.

**Examples**

```text
idrak cluster replay --topology two.json --seed 7 --step 12
idrak cluster replay --topology two.json --step 12 --from run/cluster-events.idrklog
idrak cluster replay --topology two.json --seed 7 --step 3 --from run/cluster-events.idrklog -- pretrain my-model
--tokens tokens.bin --steps 100 -o replay
```

### idrak cluster calibrate

**Purpose:** Fits each link's bandwidth and latency to a run's or bench's transfers and keeps the profiles.

```text
idrak cluster calibrate --from RUN|BENCH.json [--topology FILE] [--dry-run] [--shared-tolerance F]
```

**What it does**

Reads measured transfers: a bench's JSON (`idrak cluster bench` `-j` writes it: per pair, half the round trip of an empty message and a message's time; its topology is the one the bench names) or a run's telemetry log (a run folder's log.jsonl, its transfers over real transports; give the run's `--topology`). Each transfer is placed on the link the topology gives its pair, and each link's bandwidth and latency are fitted by least squares over seconds = latency + bytes / bandwidth, with the residual. A bench of concurrent pairs (cluster bench `--concurrent`) also shows whether a machine's ranks share one network adapter: when the pairs between two machines together move less than their count times one pair alone, the link keeps the adapter's rate and the simulator gives each pair its share. The fitted profiles are written to the tuning cache's cluster folder, one file per link (`IDRAK_CLUSTER_PROFILES_FILE` puts them in one file), and every topology naming the link uses them from then on: `idrak cluster inspect` shows them as calibrated, `idrak tuning show` lists them. `--dry-run` prints the deltas without writing.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--from` | `PATH` |  | a bench's JSON, a run folder, or a telemetry log (.jsonl) |
| `--topology` | `FILE` |  | the topology the transfers ran on (a bench's JSON names its own) |
| `--dry-run` | flag |  | print the deltas only |
| `--shared-tolerance` | `F` |  | how far below their count times one pair alone the concurrent pairs may move and still have an adapter each (0.25) |

The [common options](#common-options) apply as well.

**Environment variables**

82 variables from the [environment table](#environment-variables) affect this command, by group:

- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`

**Outputs and files**

- Reads measured transfers: a bench's JSON (`idrak cluster bench` `-j` writes it: per pair, half the round trip of an empty message and a message's time; its topology is the one the bench names) or a run's telemetry log (a run folder's log.jsonl, its transfers over real transports; give the run's `--topology`).
- The fitted profiles are written to the tuning cache's cluster folder, one file per link (`IDRAK_CLUSTER_PROFILES_FILE` puts them in one file), and every topology naming the link uses them from then on: `idrak cluster inspect` shows them as calibrated, `idrak tuning show` lists them.
- `--dry-run` prints the deltas without writing.
- Options: `--from` PATH a bench's JSON, a run folder, or a telemetry log (.jsonl) `--topology` FILE the topology the transfers ran on (a bench's JSON names its own) `--dry-run` print the deltas only `--shared-tolerance` F how far below their count times one pair alone the concurrent pairs may move and still have an adapter each (0.25) Examples:

**Examples**

```text
idrak cluster bench --topology lan.json --concurrent -j > bench.json
idrak cluster calibrate --from bench.json
idrak cluster calibrate --from runs/lan-run --topology lan.json --dry-run
```

### idrak transports

**Purpose:** Every transport the cluster runs may use, its capabilities, and whether it is available here and why.

```text
idrak transports [NAME]
```

**What it does**

Lists the transports the cluster runs may use (Idrak.Network's and Idrak.Cluster's), each with the package it comes from, its capabilities (its own estimate of bandwidth and latency until a bench measures them, whether it copies, moves device memory directly, is reliable, crosses processes and machines) and whether it can join two ranks on this machine in each setting a cluster runs in: two ranks of one process (a simulation, or CUDA, Vulkan or HIP devices of one process), two processes here (`idrak cluster start`, cluster sim `--mode` localhost) and two machines (a LAN; a key in `IDRAK_CLUSTER_KEY` is needed off this machine), with the reason each gives. The devices of the one-process setting are the first two this machine lists (the same one twice when it lists one). Names of native libraries the library does not ship (rdma, udp) are listed as not registered. `-j` gives the reasons per setting as JSON.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NAME` | optional | only this transport |

**Options**

Only the [common options](#common-options).

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|

Also named in its help: `IDRAK_CLUSTER_KEY`.

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak transports
idrak transports tcp -j
```

### idrak cluster ui

**Purpose:** Opens the cluster dashboard: set up a topology, start and steer simulated runs, follow real ones.

```text
idrak cluster ui [--topology FILE] [--port N] [--host H] [--no-browser] [--follow RUN] [--unit UNIT]
```

**Needs from its host:** CommandNeeds . NetworkListener

**What it does**

Serves the cluster dashboard and opens it in the browser. Set up: the topology builder's questions (the ones `idrak cluster init` asks, each with what it means and this machine's suggestion) or a form of nodes, devices and caps; the topology drawn as a network, a ring, a link matrix, the all-reduce's phases and each card's memory, with the all-reduce time each algorithm would take, played on the virtual clock. Run: a training command started as a simulated cluster (in this process, or as processes of this machine), paused at a step boundary, resumed, stopped with a checkpoint, and faults injected at the next step (in-process; each written to the event log so `--seed` and `--step` replay the run as steered); its ranks, losses, links, memory and events shown as they come. A reinforce run is paused and stopped at an iteration boundary instead (every rank at the same one; the stop writes its checkpoint and the adapter so far) and shows its iterations, rewards and pass rate from its JSON log. A real cluster start run is followed from its run folder (rank 0's log.jsonl and the ranks' lines), its controls refused. It listens on 127.0.0.1; with `--host` another address, requests from other machines need an API key (`idrak server keys add`, or `IDRAK_API_KEY`; sent as Authorization: Bearer KEY or X-API-Key). The library's telemetry is taken only while a page listens. Stop with Ctrl+C.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--topology` | `FILE` |  | the topology file the page opens and saves (`idrak cluster init` writes one) |
| `--port` | `N` | one the system picks, printed | the port (`IDRAK_CLUSTER_UI_PORT`; 0, the default: one the system picks, printed) |
| `--host` | `H` |  | the address to listen on (`IDRAK_CLUSTER_UI_HOST`; 127.0.0.1) |
| `--no-browser` | flag |  | print the page's address instead of opening it |
| `--follow` | `RUN` |  | follow a run folder from the start (a cluster start run's, read-only) |
| `--unit` | `UNIT` | per value, the largest unit it fills | the unit sizes are shown in: B, KB, MB, GB or TB (powers of 1,024); default: per value, the largest unit it fills |

The [common options](#common-options) apply as well.

**Environment variables**

88 variables from the [environment table](#environment-variables) affect this command, by group:

- The tool: `IDRAK_API_KEY`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`, `IDRAK_CLUSTER_UI_PORT`, `IDRAK_CLUSTER_UI_HOST`, `IDRAK_CLUSTER_UI_HISTORY`, `IDRAK_CLUSTER_UI_POLL`, `IDRAK_CLUSTER_PROBE_BYTES`

**Outputs and files**

- Run: a training command started as a simulated cluster (in this process, or as processes of this machine), paused at a step boundary, resumed, stopped with a checkpoint, and faults injected at the next step (in-process; each written to the event log so `--seed` and `--step` replay the run as steered); its ranks, losses, links, memory and events shown as they come.
- A reinforce run is paused and stopped at an iteration boundary instead (every rank at the same one; the stop writes its checkpoint and the adapter so far) and shows its iterations, rewards and pass rate from its JSON log.

**Examples**

```text
idrak cluster ui --topology topology.json
idrak cluster ui --port 8090 --no-browser
idrak cluster ui --follow run --topology lan.json
```

## Data commands

### idrak data

**Purpose:** Datasets: show, download, build, preview, stats, convert, split, mix, text, fonts, synth, audio, mel, code.

```text
idrak data show|count|download|build|cache SPEC... [options]
```

**What it does**

Inspect, download and assemble datasets.

```text
  idrak data show <spec…>                 columns, detected layout and the first rows, as read and as conversations
  idrak data count <spec…>                rows per source
  idrak data download <spec…>             fetch every file of the sources into the cache and list them (--refresh: again)
  idrak data build <spec…|recipe.json> --out <file.jsonl>
                                          assemble a training set (conversations {"messages"} and / or texts {"text"})
  idrak data cache [--clear]              where downloads are kept (and remove them)
```

*A spec is a source with options after '?':*

```text
  hf:owner/qa-set?config=main                     Hugging Face (config, split, files, max_files, revision)
  hf:HuggingFaceH4/ultrachat_200k?split=train_sft  HF_TOKEN or huggingface-cli login for gated / private data
  github:owner/repo[@ref][?files=src/**/*.cs]      a repository's files as documents (GITHUB_TOKEN)
  github:owner/repo?files=data/*.jsonl             data files in a repository
  github:owner/repo?release=latest&asset=*.csv     release assets
  kaggle:owner/dataset, zenodo:123456              (KAGGLE_USERNAME + KAGGLE_KEY or ~/.kaggle/kaggle.json)
  https://host/file.jsonl.gz, a local file or folder
Options for any source: take, skip, weight, columns=a,b, text=lines|paragraphs|document, documents=true,
and conversations from columns: user=…&assistant=…&system=… (e.g. user={question}&assistant={answer}).
```

```text
idrak data also takes -o, --out FILE and -s, --system TEXT. Its other commands, each with its own help:
  idrak data preview FILE                       first rows, columns and their types
  idrak data validate FILE --as chat|preference|table
  idrak data stats FILE [-m MODEL]              lengths in characters, words and tokens
  idrak data convert IN OUT                     between CSV, JSON Lines and Parquet (read), chat layouts to chat rows
  idrak data dedupe FILE / data split FILE / data sample FILE -n N / data mix RECIPE.json
  idrak data text -n N --unit pages -o OUT.txt  random text in a language (-l ar, en, ...) to draw pages from
  idrak data fonts DIR [--harfbuzz REFS.json]   check fonts: characters, layout features, shaping against HarfBuzz
  idrak data redact IN.pdf --text T -o OUT.pdf  remove what lies under areas of a PDF for real (text, drawings, pixels)
  idrak data synth IN -o OUT --fonts DIR        tuning pages drawn from text, made to look scanned
  idrak data code REPO -o OUT                   a code repository as pretraining rows and proven coding tasks
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `show\|count\|download\|build\|cache` | required | what to do with the specs: show rows, count them, download the files, build a dataset (train and evaluation files), or list and clear the download cache |
| `SPEC...` | required | dataset sources: files, folders, hf:, github:, kaggle:, zenodo: or URLs, each with ?options, or a recipe .json |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--take` | `N` | 3 | show: rows to show (default 3) |
| `-o`, `--out` | `F` |  | build: the output file |
| `--eval` | `F` | `<out>`.eval.jsonl | build: evaluation output (default `<out>`.eval.jsonl) with `--eval-fraction` 0.02 |
| `--kind` | `K` | auto: conversations when a row is one, else text | auto \| chat \| text (default auto: conversations when a row is one, else text) |
| `-s`, `--system` | `S` |  | a system message for conversations without one |
| `--seed` | `N` |  |  (a common option) |
| `--max-rows` | `N` |  |  |
| `--min-chars` | `N` |  |  |
| `--max-chars` | `N` |  |  |
| `--no-shuffle` | flag |  |  |
| `--no-dedup` | flag |  |  |
| `--mix` | flag |  | mix sources by weight |
| `--cache` | `DIR` | `IDRAK_CACHE` or ~/.cache/idrak | download cache (default `IDRAK_CACHE` or ~/.cache/idrak) (a common option) |
| `--refresh` | flag |  | download again even when cached |
| `--eval-fraction` | `0.02` | 0.02 | as the help puts it: `--eval` F build: evaluation output (default `<out>`.eval.jsonl) with `--eval-fraction` 0.02 |
| `--clear` | flag |  | named in the description above |

The [common options](#common-options) apply as well.

**Environment variables**

15 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_ENDPOINT`, `GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_API_URL`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_CONFIG_DIR`, `ZENODO_TOKEN`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

Also named in its help: `IDRAK_CACHE`.

**Outputs and files**

- `--out`: build: the output file

**Examples**

```text
idrak data show "hf:owner/qa-set?config=main"
idrak data build "data.csv?user={question}&assistant={answer}" -o chats.jsonl --eval-fraction 0.02
idrak data cache --json
```

### idrak data preview

**Purpose:** First rows, columns and their types of a data file (Parquet, JSON Lines, CSV).

```text
idrak data preview FILE [-n ROWS]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | a dataset file (JSON Lines, JSON, CSV, TSV, Parquet or text) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-n`, `--count` | `N` | 5 | rows to show (default 5); the column types come from the first 1,000 rows |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak data preview houses.csv
idrak data preview train.parquet -n 10 --json
```

### idrak data validate

**Purpose:** Check rows against the shape a command expects (chat, preference or table), with the first bad rows.

```text
idrak data validate FILE --as chat|preference|table [-t COL] [--show N]
```

**What it does**

Exit code 1 when a row is bad.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | the dataset file to check against the kind given with `--as` |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--as` | `KIND` |  | chat: conversations with an assistant turn (as `idrak tune` reads them, any common layout); preference: prompt, chosen and rejected (dpo, orpo, simpo); table: the same columns in every row, scalar values, numbers where the column holds numbers (as `idrak train` reads a CSV) |
| `-t`, `--target` | `C` |  | table: this column must be present and filled |
| `--show` | `N` | 5 | bad rows to show (default 5) |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak data validate chats.jsonl --as chat
idrak data validate houses.csv --as table -t price
```

### idrak data stats

**Purpose:** Row lengths in characters, words and tokens, a length histogram, and the rows over a context length.

```text
idrak data stats FILE [-m MODEL] [--context N] [--column COL]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | the dataset file to measure |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-m`, `--model` | `MODEL` |  | count tokens with this model's tokenizer (a Hugging Face id, a folder, a .gguf file or an alias); conversations are rendered with its chat template first |
| `--context` | `N` | the model's context length when known | count the rows longer than N tokens (default: the model's context length when known) |
| `--column` | `COL` | conversations as rendered, else every text value of a row | the text column (default: conversations as rendered, else every text value of a row) |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak data stats chats.jsonl -m qwen
idrak data stats reviews.csv --column review
```

### idrak data convert

**Purpose:** Convert rows between CSV, JSON Lines and JSON (Parquet is read), and chat layouts to chat rows.

```text
idrak data convert IN OUT [--as chat|preference|text] [-s SYSTEM] [-f]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `IN` | required | a CSV, TSV, JSON Lines, JSON or Parquet file |
| `OUT` | required | the file to write; its extension picks the format: .jsonl, .json, .csv or .tsv (writing Parquet is not in the library yet) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--as` | `chat` |  | rows as conversations `{"messages": [...]}` (from messages, ShareGPT, Alpaca, question/answer, ...) |
| `-s`, `--system` | `S` |  | a system message for conversations without one |
| `-f`, `--force` | flag |  | overwrite OUT |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Arguments: IN a CSV, TSV, JSON Lines, JSON or Parquet file OUT the file to write; its extension picks the format: .jsonl, .json, .csv or .tsv (writing Parquet is not in the library yet) Options: `--as` chat rows as conversations `{"messages": [...]}` (from messages, ShareGPT, Alpaca, question/answer, ...) `--as` preference rows as `{"prompt", "chosen", "rejected"}`;

**Examples**

```text
idrak data convert train.parquet train.jsonl
idrak data convert alpaca.json chats.jsonl --as chat -s "Answer briefly."
```

### idrak data dedupe

**Purpose:** Remove duplicate rows (exact, or near: text compared without case, spacing and punctuation).

```text
idrak data dedupe FILE [-o OUT] [--columns A,B] [--near] [--dry-run] [-y]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | the dataset file; it is rewritten in place only with `-y` |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` | FILE itself, which needs `-y`, `--yes` | where to write the rows kept (default: FILE itself, which needs `-y`, `--yes`) |
| `--by` | `A,B` | every column | compare only these columns (default: every column) |
| `--near` | flag |  | text values are compared lower-cased, with letters and digits only, spaces collapsed |
| `--dry-run` | flag |  | count the duplicates without writing |
| `-y`, `--yes` | flag |  | overwrite FILE without asking |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: where to write the rows kept (default: FILE itself, which needs `-y`, `--yes`)
- Options: `-o`, `--out` FILE where to write the rows kept (default: FILE itself, which needs `-y`, `--yes`) `--by` A,B compare only these columns (default: every column) `--near` text values are compared lower-cased, with letters and digits only, spaces collapsed `--dry-run` count the duplicates without writing `-y`, `--yes` overwrite FILE without asking Examples:

**Examples**

```text
idrak data dedupe chats.jsonl -o chats.unique.jsonl --near
idrak data dedupe houses.csv --dry-run
```

### idrak data split

**Purpose:** Split rows into train, validation and test files with a seed (stratified by a column with `-t`).

```text
idrak data split FILE [--validation F] [--test F] [--seed N] [-t COL] [-o PREFIX]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | the dataset file to split into train, validation and test files |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--validation` | `F` | 0.1 | the validation fraction (default 0.1); `--test` F: the test fraction (default 0.1); 0 skips a part |
| `--seed` | `N` | 1 | the shuffle's seed (default 1) (a common option) |
| `-t`, `--target` | `C` |  | keep this column's class balance in every part |
| `-o`, `--out` | `P` | FILE without its extension | the files' prefix (default FILE without its extension): P.train.EXT, P.validation.EXT, P.test.EXT |
| `--test` | `F` | 0.1 | the test fraction (default 0.1 |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: the files' prefix (default FILE without its extension): P.train.EXT, P.validation.EXT, P.test.EXT

**Examples**

```text
idrak data split houses.csv --test 0.2 --validation 0
idrak data split reviews.jsonl -t label -o splits/reviews
```

### idrak data sample

**Purpose:** A random (or, with `-t`, stratified) sample of rows.

```text
idrak data sample FILE -n N [--seed N] [-t COL] [-o OUT]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | the dataset file to sample from |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-n`, `--count` | `N` |  | how many rows |
| `--seed` | `N` | 1 | the seed (default 1) (a common option) |
| `-t`, `--target` | `C` |  | keep this column's class proportions |
| `-o`, `--out` | `FILE` |  | write the sample (by extension); without it the rows are printed as JSON Lines |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: write the sample (by extension); without it the rows are printed as JSON Lines
- Options: `-n`, `--count` N how many rows `--seed` N the seed (default 1) `-t`, `--target` C keep this column's class proportions `-o`, `--out` FILE write the sample (by extension); without it the rows are printed as JSON Lines Examples:

**Examples**

```text
idrak data sample chats.jsonl -n 100 -o small.jsonl
idrak data sample reviews.csv -n 500 -t label -o reviews.sample.csv
```

### idrak data mix

**Purpose:** Assemble a training set from several sources with weights (a dataset recipe).

```text
idrak data mix RECIPE.json -o OUT [--eval FILE] [--eval-fraction F] [--seed N]
```

**What it does**

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `RECIPE.json` | required | {"sources": \[`{"source": "hf:...", "weight": 2, "take": 4000}`, "local.jsonl?weight=0.5"\], "system": "...", "seed": 1, "min\_chars": 20, "eval\_fraction": 0.02} (`idrak help` data has more) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the training rows (.jsonl, .json or .csv) |
| `--eval` | `FILE` | OUT.eval.jsonl | the held-out rows (default OUT.eval.jsonl) when the recipe or `--eval-fraction` holds some out |
| `--eval-fraction`, `--seed` | `F,` |  | N override the recipe's |

The [common options](#common-options) apply as well.

**Environment variables**

15 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_ENDPOINT`, `GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_API_URL`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_CONFIG_DIR`, `ZENODO_TOKEN`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the training rows (.jsonl, .json or .csv)

**Examples**

```text
idrak data mix recipe.json -o train.jsonl
idrak data mix recipe.json -o train.jsonl --eval-fraction 0.05 --seed 2
```

### idrak data text

**Purpose:** Random text in a language (pages, lines or words) to draw training pages from.

```text
idrak data text -n N [--unit pages|lines|words] [-l CODE] -o OUT.txt [options]
```

**What it does**

Writes N documents of random text, each drawn later as one page: pages of several lines, single lines, or single words. The text has the words, names, numbers, dates and punctuation of ordinary letters, reports and news, not meaningful sentences. The file is plain text with the documents between lines of ---, which `idrak data synth` reads.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-n`, `--count` | `N` |  | how many pages, lines or words (100) |
| `--unit` | `U` | pages | pages (the default), lines or words: what N counts and what one page shows |
| `-l`, `--language` | `CODE` | ar | the text's language: ar (the default) and en are built in; any other with `--pools` or `--words` (`--lang` is the language of idrak's own messages) |
| `--pools` | `FILE` |  | word pools for `--language` (JSON: "pools", "patterns", "punctuation", "end", "digits", "marks", "years") |
| `--words` | `FILE` |  | a word list or any text in `--language`: its words are drawn at random |
| `--page-lines` | `A..B` |  | the lines of a page (8..20) |
| `--line-words` | `A..B` |  | the words of a line (6..14) |
| `--native-digits` | `P` |  | the share of numbers in the language's own digits (0.3; Arabic: ٠١٢٣٤٥٦٧٨٩) |
| `--diacritics` | `P` |  | the share of words with marks (0; Arabic: harakat) |
| `--punctuation` | `P` |  | how often a phrase ends with punctuation (0.3) |
| `-o`, `--out` | `FILE` |  | the text file to write (.txt) |
| `--seed` | `N` |  | the same seed and options give the same text (0) (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: the text file to write (.txt)
- Arabic: harakat) `--punctuation` P how often a phrase ends with punctuation (0.3) `-o`, `--out` FILE the text file to write (.txt) `--seed` N the same seed and options give the same text (0) Examples:

**Examples**

```text
idrak data text -n 500 --unit pages -o pages.txt
idrak data text -n 5000 --unit lines --line-words 4..10 -o lines.txt
idrak data text -n 2000 --unit words -l en -o words.txt
idrak data text -n 300 -l fr --words french-book.txt -o fr.txt
idrak data synth pages.txt -o synthetic/pages.jsonl --fonts DIR --answer-key full_text_extract
```

### idrak data fonts

**Purpose:** Check fonts for drawing pages: characters, layout features, and shaping against HarfBuzz.

```text
idrak data fonts FONTS... [--language CODE] [--script NAME] [--lines FILE] [--write-lines OUT] [--harfbuzz JSON]
```

**What it does**

Reads every font file (.ttf, .otf, .ttc, .woff; folders searched through) and says for each: whether it reads, which characters of the sample it has no glyph for (a page with one of them is left out), its layout features for the script, and for a joining script (Arabic) whether it has the joining forms (init, medi, fina), the lam-alef ligatures (rlig) and mark positioning (mark). A legacy font a font map makes usable is checked as mapped, and the map and its file are named. With `--harfbuzz`, every line of the references is shaped here too and compared glyph for glyph (glyphs, clusters, advances, offsets).

```text
Comparing with HarfBuzz takes three steps (Python with pip install uharfbuzz for the second):
  idrak data fonts DIR --write-lines lines.txt
  python tools/fonts/harfbuzz_reference.py DIR lines.txt -o hb.json
  idrak data fonts DIR --harfbuzz hb.json
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FONTS...` | required | font files (.ttf, .otf, .ttc, .woff) or folders, searched through |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-l`, `--language` | `CODE` |  | the sample's language: random text of it unless `--lines` (ar) |
| `--script` | `SCRIPT` |  | the script to check, ISO 15924 (Arab) |
| `--lines` | `FILE` |  | the sample: a text file, a line a shaping (blank lines and --- passed over) |
| `--write-lines` | `F` |  | write the sample's lines, for tools/fonts/harfbuzz\_reference.py |
| `--harfbuzz` | `FILE` |  | HarfBuzz's shaping of the lines in the fonts (that tool's JSON) |
| `--font-map` | `FILE` |  | a font map (JSON), again for more: tried before the library's maps |
| `--font-maps` | `SET` |  | legacy font settings, KEY=VALUE,...: builtin (on: the library's maps), sidecars (on: FONT.map.json beside FONT.ttf), digits, marks (on: drawn into mapped fonts lacking them), letters (on: composed), blank-marks (on: a mark without ink is drawn), slant (0.15), wobble (0.012), seed (7), digit-pen, digit-height, digit-width, mark-size, mark-pen (font units; measured unless set), mark-share (0.3), mark-pen-share (0.6), pairs, style2, words (the chances a page joins letter pairs, writes their second style, writes whole-word ligatures; 0.5 each), alternates (the chance a page picks a hand's alternates per glyph; 1) |

The [common options](#common-options) apply as well.

**Environment variables**

11 variables from the [environment table](#environment-variables) affect this command, by group:

- Fonts: `IDRAK_FONT_MAPS`, `IDRAK_FONT_MAP_SIDECARS`, `IDRAK_FONT_MAP_DIGITS`, `IDRAK_FONT_MAP_MARKS`, `IDRAK_FONT_MAP_PAIRS`, `IDRAK_FONT_MAP_STYLE2`, `IDRAK_FONT_MAP_WORDS`, `IDRAK_FONT_MAP_ALTERNATES`, `IDRAK_FONT_MAP_SHORT_MARKS`, `IDRAK_FONT_MAP_LETTERS`, `IDRAK_WOFF_MAX_BYTES`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak data fonts fonts
idrak data fonts fonts\Amiri\Amiri-Regular.ttf --lines my-lines.txt
idrak data fonts fonts -l en --script Latn
```

### idrak data redact

**Purpose:** Remove text, drawings and image pixels under areas of a PDF for real, saved as a clean rewrite.

```text
idrak data redact IN.pdf (--boxes FILE | --text TEXT | --marked) -o OUT.pdf [options]
```

**What it does**

Reads IN.pdf, removes what lies under each area (the glyphs whose boxes overlap it leave the text, a drawing inside it is removed and one crossing it keeps only its parts outside, an image's pixels under it take the area's colour, the annotations over it are removed), fills each area, and writes OUT.pdf as one clean file (no earlier revision holds what was removed). Areas come from any of the three options, together.

Shows its progress (pages done, areas removed) and then a line per page with what was removed: glyphs and their characters, drawings removed and clipped, images and their pixels, annotations.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `IN.pdf` | required | the PDF to redact (an encrypted one with `--password`) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the redacted PDF (not the input) |
| `--boxes` | `FILE` |  | areas as JSON: \[`{"page": 1, "box": [x, y, width, height]}`, ...\] in points from the page's top-left corner as shown (a page from 1; "fill": "\#rrggbb" or "none" for one area's colour) |
| `--text` | `TEXT` |  | every place TEXT stands (again for more); matched along each line of the text the file shows, so a word split across pieces, fonts or kerning is found too |
| `--ignore-case` | flag |  | match `--text` without case |
| `--marked` | flag |  | the file's own redaction marks (each mark's quads, filled in its own colour) |
| `--fill` | `COLOUR` | black | the areas' colour: black (the default), white, none (left unfilled) or \#rrggbb |
| `--password` | `PW` |  | the password of an encrypted input (the output is written without encryption) |

The [common options](#common-options) apply as well.

**Environment variables**

27 variables from the [environment table](#environment-variables) affect this command, by group:

- Fonts: `IDRAK_WOFF_COMPRESSION`, `IDRAK_FONT_CURVE_TOLERANCE`
- Documents: `IDRAK_DOCUMENT_MAX_OBJECTS`, `IDRAK_DOCUMENT_MAX_DEPTH`, `IDRAK_DOCUMENT_LAYOUT`, `IDRAK_DOCUMENT_MAX_STREAM_BYTES`, `IDRAK_DOCUMENT_CACHE_BYTES`, `IDRAK_DOCUMENT_IMAGE_ENCODING`, `IDRAK_DOCUMENT_JPEG_QUALITY`, `IDRAK_DOCUMENT_EMBED_FONTS`, `IDRAK_DOCUMENT_SAVE_MODE`, `IDRAK_DOCUMENT_DPI`, `IDRAK_DOCUMENT_BAND_PIXELS`, `IDRAK_DOCUMENT_SHADING_STEPS`, `IDRAK_DOCUMENT_MAX_TILE_PIXELS`, `IDRAK_DOCUMENT_FILL_FLATNESS`, `IDRAK_DOCUMENT_STROKE_FLATNESS`, `IDRAK_DOCUMENT_FONTS`, `IDRAK_DOCUMENT_SIGNATURE_ONLINE`, `IDRAK_DOCUMENT_SIGNATURE_RSA_BITS`, `IDRAK_DOCUMENT_SIGNATURE_CHAIN`, `IDRAK_DOCUMENT_SIGNATURE_POLICIES`, `IDRAK_DOCUMENT_SIGNATURE_EXPLICIT_POLICY`, `IDRAK_DOCUMENT_SIGNATURE_INHIBIT_MAPPING`, `IDRAK_DOCUMENT_SIGNATURE_INHIBIT_ANY_POLICY`, `IDRAK_DOCUMENT_SIGNATURE_GRACE`, `IDRAK_DOCUMENT_SIGNATURE_NAME_CHECKS`

**Outputs and files**

- `--out`: the redacted PDF (not the input)
- Reads IN.pdf, removes what lies under each area (the glyphs whose boxes overlap it leave the text, a drawing inside it is removed and one crossing it keeps only its parts outside, an image's pixels under it take the area's colour, the annotations over it are removed), fills each area, and writes OUT.pdf as one clean file (no earlier revision holds what was removed).

**Examples**

```text
idrak data redact report.pdf --text "Project Falcon" -o report-shared.pdf
idrak data redact newsletter.pdf --boxes areas.json -o newsletter-public.pdf
idrak data redact letter.pdf --marked -o letter-sent.pdf --json
```

### idrak data synth

**Purpose:** Tuning pages drawn from text: each record's answer set as scanned-looking pages.

```text
idrak data synth INPUT -o OUT.jsonl --fonts DIR [--parts FILE] [-n VARIANTS] [options]
```

**Aliases:** `idrak synth`

**What it does**

INPUT is ShareGPT or chat messages records with JSON or text answers (.jsonl or .json), or plain text (a .txt of documents between lines of ---, or a folder of .txt files). Each record's answer text is drawn as pages; the record is written again with the page as its image and the drawn text, in reading order, as its answer's text.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `INPUT` | required | ShareGPT or chat-messages records with JSON or text answers (.jsonl or .json), or plain text (a .txt of documents separated by lines of ---, or a folder of .txt files) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | the records written (.jsonl); the images go to the folder of its name beside it (or its .zip with `--zip`), how each page was made to NAME.manifest.jsonl |
| `--fonts` | `DIR` |  | the fonts (.ttf, .otf, .ttc, .woff); each page is set in those that have its characters. A legacy font (letter forms in the Private Use Area, no shaping tables) is mapped by the library's maps and drawn joined, its missing digits and marks drawn in and missing letters composed |
| `--font-map` | `FILE` |  | a font map (JSON), again for more: tried before the library's maps |
| `--font-maps` | `SET` |  | legacy font settings, KEY=VALUE,...: builtin (on: the library's maps), sidecars (on: FONT.map.json beside FONT.ttf), digits, marks (on: drawn into mapped fonts lacking them), letters (on: composed), blank-marks (on: a mark without ink is drawn), slant (0.15), wobble (0.012), seed (7), digit-pen, digit-height, digit-width, mark-size, mark-pen (font units; measured unless set), mark-share (0.3), mark-pen-share (0.6), pairs, style2, words (the chances a page joins letter pairs, writes their second style, writes whole-word ligatures; 0.5 each), alternates (the chance a page picks a hand's alternates per glyph; 1) |
| `--parts` | `FILE` |  | header, subject, signature and footer parts, with slots such as `{digits:6}` or `{hijri}` (JSON: "headerStart", "headerCenter", "headerEnd", "titles", "subjects", "signatures", "footers", "chances", "digits", "nativeDigits", "language"); none: the text alone |
| `-n`, `--count` | `N` |  | pages per record (3) |
| `--layout` | `NAME` |  | a page layout, again for more (letter, plain, and shapes: shapes drawn by a pen, the text in the regions they make; a name twice is drawn twice as often) |
| `--scan` | `PROFILE` |  | a look, again for more, one drawn per page: a name (none: as drawn, clean, office, old, pale: faint ink, worn: broken strokes, fax, handled: wrinkles, folds, smudges, marked: pen strikes, crosses, highlighter, damaged: tears, holes, scratches, ripped and taped, scanner: shadows, streaks, curl, aged: yellowed, foxed, sun-faded, copied: photocopy, carbon, low toner, photo: a phone photo on a desk, wrecked: heavy damage, mixed: every effect at a small chance), names joined with + for several on one page ("damaged+marked"), or one written as text, "rotate=`-1.5..1.5`@0.2,fade=0.3..0.7@0.5,taped=1..2@0.5" (all of them, mixed three times; a name twice, twice as often) |
| `--shapes` | `PROFILE` |  | the shapes of the shapes layout, again for more, one drawn per page: a name (none: no shapes, grid: a grid fitted to the text, ruled: a line under each line, boxed: a box around the text) or one written as text, steps NAME\[=VALUE\]\[@CHANCE\] with their options, "grid=auto x 18,widths=1:4:1\*16,heavy-every=4,heavy-width=2..3" (shapes: line, polyline, polygon, box, grid, circle, ellipse, arc, arrow, fill, hatch, text, ring-text, lettering, star, shield, scribble; any takes flow=down to stack down the page, lines=N\|rest, holds=paragraphs, valign=center\|top\|bottom\|SHARE (where paragraphs sit); also text-grid-text, framed, circled; none) |
| `--grey` | `P` |  | the share of pages in grey (0.3) |
| `--page` | `SETTINGS` | the label says what is drawn | page settings, KEY=VALUE,...: width, height, size, spacing, margin, ink, justify, color, rule, emblem, stamp, blue-signature, header-font, crop (a chance the page is cut to its text), crop-padding (pixels; ranges as MIN..MAX); for the shapes layout: pen (ideal, ballpoint), pen-wobble, pen-jitter, pen-pressure, pen-overshoot, pen-tilt (ranges), bind (sequence), take (units per region, as 1:rest), blank (the chance a region is left empty), blank-at (which, from 1, as 3..18), blue-pen (a chance), cell-align (start, center, end, mixed), stroke (a share of the text size), least-size (the smallest a region's text is set, a share of size), sections (blank: empty lines split the text into sections, one a step); for the letter layout: emblem-shapes, stamp-shapes and signature-shapes (shape profiles between \|, one drawn per page, again for more; emblems: emblem-rings, emblem-seal, emblem-star, emblem-shield, emblem-badge, emblem-monogram, emblem-box; stamps: stamp-ring, stamp-seal, stamp-rectangle, stamp-oval, stamp-double; signature: scribble), emblem-pen and stamp-pen (ideal), signature-pen (ballpoint), stamp-turn (degrees, `-12..12`), stamp-ink (how uneven, 0.2..0.65), stamp-black (the chance a stamp is black; 0.2), signature (the chance a signature is drawn over the signature block's name; 1); for every layout: pose (none, drift: each glyph drawn a little differently), pose-slant, pose-size, pose-baseline, pose-rotate, pose-pressure (ranges); habits (none, the default; a habits name such as arabic-handwriting, or a rules file: the body written with a hand's habits), habit-chance (every habit's chance, 0 unless given), habit.NAME (one habit's), label (drawn, the default: the label says what is drawn; source: the input's spelling while the image shows the habit) |
| `--records` | `NAME` |  | the input's record format: sharegpt, messages or text (found from the input) |
| `--full-text` | `KEY` |  | the answer's key holding the page text (the first full\_text..., else the longest text) |
| `--prompt` | `TEXT` |  | the question of records made from plain text ("Extract the text.") |
| `--answer-key` | `KEY` |  | write plain text answers as JSON under KEY |
| `--image-format` | `F` | jpeg | jpeg (the default) or another registered encoder (png) |
| `--quality` | `Q` |  | the JPEG quality (90; in a PDF, `IDRAK_DOCUMENT_JPEG_QUALITY`'s or 90) |
| `--format` | `pdf` |  | documents instead of images, as a scanner makes them: each page's image, its look and all, with its text as a hidden layer on the lines as drawn (a reader finds and selects it where it shows); the page's size its pixels at `--dpi` (a common option) |
| `--writer` | `NAME` |  | the document writer (pdf, or another registered one; its extension names the files) |
| `--pdf-pages` | `N` |  | pages a document (1): a file holds N pages in order, named after its first page; each record names its document as its image and the page's index in it, from 0, in "pages" |
| `--pdf-images` | `E` |  | how a scan-like page's image is stored: auto (JPEG for scanned looks, exact for line art, measured per page), flate (exact) or jpeg (`IDRAK_DOCUMENT_IMAGE_ENCODING`; auto) |
| `--pdf-fonts` | `E` |  | how the fonts are embedded: subset (the glyphs used) or whole (`IDRAK_DOCUMENT_EMBED_FONTS`; subset) |
| `--dpi` | `N` | page, 1240 pixels wide, is A4's width | the drawn pages' pixels an inch in a document, 1 to 9600 (`IDRAK_DOCUMENT_DPI`; 150: the default page, 1240 pixels wide, is A4's width) |
| `--zip` | flag |  | the images (or documents) in a zip instead of a folder |
| `--workers` | `N` |  | pages made at once (one per processor) |
| `--limit` | `N` |  | read at most N records (a trial) |
| `--seed` | `N` |  | the data set's seed (0): the same seed and inputs give the same bytes (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

15 variables from the [environment table](#environment-variables) affect this command, by group:

- Fonts: `IDRAK_FONT_MAPS`, `IDRAK_FONT_MAP_SIDECARS`, `IDRAK_FONT_MAP_DIGITS`, `IDRAK_FONT_MAP_MARKS`, `IDRAK_FONT_MAP_PAIRS`, `IDRAK_FONT_MAP_STYLE2`, `IDRAK_FONT_MAP_WORDS`, `IDRAK_FONT_MAP_ALTERNATES`, `IDRAK_FONT_MAP_SHORT_MARKS`, `IDRAK_FONT_MAP_LETTERS`, `IDRAK_WOFF_MAX_BYTES`
- Documents: `IDRAK_DOCUMENT_IMAGE_ENCODING`, `IDRAK_DOCUMENT_JPEG_QUALITY`, `IDRAK_DOCUMENT_EMBED_FONTS`, `IDRAK_DOCUMENT_DPI`

**Outputs and files**

- `--out`: the records written (.jsonl); the images go to the folder of its name beside it (or its .zip with `--zip`), how each page was made to NAME.manifest.jsonl
- Each record's answer text is drawn as pages; the record is written again with the page as its image and the drawn text, in reading order, as its answer's text.
- Options: `-o`, `--out` FILE the records written (.jsonl); the images go to the folder of its name beside it (or its .zip with `--zip`), how each page was made to NAME.manifest.jsonl `--fonts` DIR the fonts (.ttf, .otf, .ttc, .woff); each page is set in those that have its characters.

**Examples**

```text
idrak data synth train.jsonl -o synthetic/pages.jsonl --fonts fonts --parts parts.json -n 3
idrak synth letters.txt -o pages.jsonl --fonts fonts --answer-key full_text --scan old --scan office
idrak data synth train.jsonl -o trial.jsonl --fonts fonts --limit 5 --page "size=20..28,stamp=0.5" --zip
idrak data synth rows.txt -o rows.jsonl --fonts fonts --layout shapes --shapes grid --page pen=ballpoint
idrak data synth letters.txt -o letters.jsonl --fonts fonts --parts parts.json --layout letter
--page "emblem=1,stamp=0.6,stamp-shapes=stamp-seal|stamp-oval"
idrak data synth letters.txt -o scans/pages.jsonl --fonts fonts --format pdf --scan office
idrak data synth letters.txt -o vectors/pages.jsonl --fonts fonts --format pdf-vector --pdf-pages 10
```

### idrak data tokenizer

**Purpose:** Learn a tokenizer from text files, for a model made from scratch.

```text
idrak data tokenizer FILE... --vocab N -o tokenizer.json [options]
idrak data tokenizer --from DATA... --vocab N -o tokenizer.json [options]
```

**What it does**

```text
Learns a tokenizer from UTF-8 text files, one of three kinds (--model):
  bpe        byte-pair encoding, as Hugging Face's BpeTrainer learns it: the same vocabulary and merges from the
             same files (each line, with its line end, one sequence)
  unigram    SentencePiece's unigram language model, by SentencePiece's procedure (frequent substrings found
             through a suffix array, EM steps, pruning by loss); writes tokenizer.model beside tokenizer.json
  wordpiece  BERT's WordPiece: by frequency (Hugging Face's WordPieceTrainer, its ties in a fixed order) or by
             likelihood (--scoring)
The special tokens come first. The file is a tokenizer.json that idrak create, Hugging Face and every idrak
command read. --from learns it from the texts of transcribed speech instead, read as the speech trainers read
them: transcripts files (JSON lines of {"audio", "text"}, a manifest of data audio) or folders and zips of
name.wav beside name.txt, one text a sequence.
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | text files to learn from (.txt, any UTF-8 text); none with `--from` |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--model` | `M` | bpe | bpe (the default), unigram or wordpiece |
| `--trainer` | `NAME` |  | a trainer by its name (bpe, unigram, wordpiece, or a `-P` plug-in's), instead of `--model` |
| `--vocab` | `N` |  | the vocabulary to reach: special tokens, the alphabet and the learned tokens (32000) |
| `--min-frequency` | `N` |  | bpe and wordpiece: a pair seen fewer times is never merged (2) |
| `--special` | `TOKEN` |  | a special token (repeat for several); replaces the defaults: `<pad>` `<s>` `</s>` `<\|im_start\|>` `<\|im_end\|>` `<start_of_image>` `<image>` `<end_of_image>` (bpe, unigram); \[PAD\] \[UNK\] \[CLS\] \[SEP\] \[MASK\] (wordpiece) |
| `--no-special` | flag |  | no special tokens at all |
| `--unk` | `TOKEN` |  | unigram and wordpiece: the unknown token (`<unk>`, \[UNK\]); after the special tokens when they do not hold it |
| `--workers` | `N` |  | threads reading and learning (one per processor); one and many learn the same |
| `--line-ends` | `E` |  | lf (\\r\\n read as \\n, so a file trains the same on every system; the default) or keep (the bytes as they are, as Hugging Face's train\_from\_files reads them) bpe: |
| `--pre-tokenizer` | `P` | encodes | bytelevel (bytes as characters: every text encodes, the default) or metaspace (spaces as ▁ starting a word, SentencePiece's way) |
| `--prefix-space` | flag |  | byte level: a space before each text that does not start with one |
| `--limit-alphabet` | `N` |  | keep at most N characters in the alphabet (the most frequent; wordpiece too) unigram: |
| `--character-coverage` | `S` |  | the share of the text's characters the alphabet covers (0.9995); the rest are unknown, or bytes with `--byte-fallback` |
| `--byte-fallback` | flag |  | the 256 byte pieces `<0x00>`..`<0xFF>`, so every text encodes without the unknown token |
| `--max-piece` | `N` |  | the longest piece, in characters (16) |
| `--seed-size` | `N` |  | frequent substrings that seed the vocabulary before pruning (1000000) |
| `--shrinking` | `S` |  | the share of the pieces each pruning round keeps (0.75) |
| `--em-steps` | `N` |  | EM steps before each pruning round (2) |
| `--normalization` | `R` |  | identity (the text as it is; the default), nfkc, or nmt\_nfkc (NFKC, control characters removed, other whitespace made spaces): SentencePiece's rules, built from the library's Unicode tables and written into the tokenizer |
| `--max-sentence` | `N` | 0: none | skip lines over N bytes (0: none, the default; SentencePiece skips over 4192) |
| `--no-whitespace-split` | flag |  | pieces may span words (a ▁ inside a piece) |
| `--no-script-split` | flag |  | pieces may mix scripts (letters with punctuation, one alphabet with another) |
| `--no-number-split` | flag |  | digits may join letters of any script in a piece |
| `--whitespace-suffix` | flag |  | a ▁ ends each word instead of starting it (written into the tokenizer) |
| `--whitespace-pieces` | flag |  | runs of ▁ may be pieces of their own (indentation written as ▁) |
| `--desired-size` | `F` |  | pruning stops at F times the vocabulary, then the best pieces fill it (1.1) |
| `--expected-floor` | `F` |  | each EM step drops the pieces expected fewer than F times (0.5) |
| `--unknown-penalty` | `F` |  | while learning, an uncovered character scores F below the lowest piece (10) unigram and wordpiece: |
| `--split-digits` | flag |  | every digit a token of its own |
| `--arabic` | `LIST` |  | Arabic marks removed before learning and encoding, written into the tokenizer: tatweel, diacritics, or tatweel,diacritics wordpiece: |
| `--scoring` | `S` | frequency | frequency (the default) or likelihood |
| `--lowercase` | flag |  | lowercase the text (BERT's uncased models) |
| `--strip-accents` | flag | with `--lowercase` | remove accents (the default with `--lowercase`); `--keep-accents` keeps them speech: |
| `--from` | `DATA` |  | transcribed speech whose texts it learns from (repeatable; with FILE too) |
| `--source` | `KIND` |  | the speech data's kind (transcripts or audio-folder; told from the paths) |
| `--audio` | `DIR\|ZIP` | beside it | where a transcripts file's sounds are (default: beside it; rows whose sound is missing are left out, as the trainers leave them) |
| `-o`, `--out` | `FILE` |  | the tokenizer.json to write (unigram writes tokenizer.model beside it) |
| `--keep-accents` | flag |  | as the help puts it: `--keep-accents` keeps them speech: |

The [common options](#common-options) apply as well.

**Environment variables**

12 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the tokenizer.json to write (unigram writes tokenizer.model beside it)
- The file is a tokenizer.json that `idrak create`, Hugging Face and every idrak command read.

**Examples**

```text
idrak data text -n 20000 -o corpus.txt
idrak data tokenizer corpus.txt --vocab 32000 -o tokenizer.json
idrak data tokenizer corpus.txt --model unigram --vocab 8000 --byte-fallback -o out/tokenizer.json
idrak data tokenizer corpus.txt --model unigram --vocab 8000 --normalization nmt_nfkc -o out/tokenizer.json
idrak data tokenizer arabic.txt --model wordpiece --vocab 30000 --arabic tatweel,diacritics -o tokenizer.json
idrak data tokenizer books/*.txt --vocab 64000 --special "<s>" --special "</s>" -o tokenizer.json
idrak data tokens corpus.txt --tokenizer tokenizer.json -o tokens.bin
idrak data tokenizer --from pieces/ --vocab 128 --pre-tokenizer metaspace --no-special -o speech-tokenizer.json
```

### idrak data tokens

**Purpose:** Encode text files into a token file for pretraining (each document's ids, then a separator).

```text
idrak data tokens FILE... --tokenizer FILE -o TOKENS.bin [options]
```

**What it does**

Encodes text files with a tokenizer into one token file: each document's ids, then the separator, little-endian, in the files' order, and a .json beside it with the count and the tokenizer. `idrak pretrain` reads it as a "tokens" source, cut into windows of its maximum length.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | text files (UTF-8), folders of .txt files, or patterns (corpus/\*.txt) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--tokenizer` | `FILE` |  | the tokenizer.json (or a model folder holding one) |
| `--documents` | `D` | writes | blocks (documents between lines of ---, as `idrak data text` writes, the default), lines (each line a document) or files (each file a document) |
| `--separator` | `TOKEN` |  | the token written after every document (`</s>` when the tokenizer has it; none to write none) |
| `--type` | `T` |  | the integer type ids are stored in: auto (the smallest unsigned one that holds the tokenizer's ids: uint8 up to 256, uint16 up to 65,536, ...; the default) or one of uint8, int8, uint16, int16, uint32, int32, uint64, int64 (u16 for short) |
| `--workers` | `N` |  | threads encoding documents (one per processor) |
| `-o`, `--out` | `FILE` |  | the token file to write |

The [common options](#common-options) apply as well.

**Environment variables**

20 variables from the [environment table](#environment-variables) affect this command, by group:

- Model and data sources: `IDRAK_TOKENIZER_FORMAT`, `IDRAK_TOKENIZER_CACHE`, `IDRAK_TOKENIZER_CLEANUP`, `IDRAK_TOKENIZER_MAX_WORD_CHARS`, `IDRAK_TOKENIZER_ALPHA`, `IDRAK_TOKENIZER_NBEST`, `IDRAK_TOKENIZER_SEED`, `IDRAK_TOKENIZER_WORKERS`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the token file to write

**Examples**

```text
idrak data tokens corpus.txt --tokenizer tokenizer.json -o tokens.bin
idrak data tokens books --documents files --tokenizer tokenizer.json --type u32 -o books.bin
idrak pretrain model -o run --tokens tokens.bin --steps 2000
```

### idrak data audio

**Purpose:** Convert, resample and split sound files into a folder of WAV files with a manifest.jsonl.

```text
idrak data audio FILE|DIR... -o DIR [options]
```

**What it does**

Decodes each file (WAV, FLAC, MP3), mixes its channels to one with `--mono`, resamples it with `--rate`, cuts it into pieces with `--split`, and writes every piece (NAME.wav, or NAME-0001.wav ... when split; a folder's files keep their subfolders) with a line of manifest.jsonl: name, seconds, rate, channels, source, start and end in the source, and text when `--transcripts` has the file's (a split file's pieces get none: its text is the whole file's). `--stats` prints the lengths (with a histogram), rates and channels, of the inputs alone without `-o.` `--align` MODEL then writes alignments.jsonl beside the manifest: where each label of every piece's text is spoken, from a CTC speech model's best paths (the durations a synthesizer trains on, `idrak pretrain` `--durations`); given speech data instead of sounds to convert (transcripts files, .jsonl, or folders and zips of name.wav beside name.txt, with no conversion option), it aligns those utterances as the trainers read them (`--audio` DIR\|ZIP where a transcripts file's sounds are) and converts nothing; `-o` is then the folder alignments.jsonl goes in (default: the folder given, or the transcripts file's).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE\|DIR` | required | sound files, folders (all subfolders) or globs |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` |  | the folder to write (the pieces and manifest.jsonl) |
| `--rate` | `R` | each file's own rate | resample to R Hz (default: each file's own rate) |
| `--mono` | flag |  | mix the channels to one (their mean) |
| `--bits` | `B` |  | the samples written: 16 (default), 24, 32, 8 or float |
| `--type` | `EXT` |  | the files written: wav (default) or mp3 |
| `--split` | `S` |  | none (default), silence (the pieces between pauses) or seconds (pieces of `--max-seconds`) |
| `--silence-db` | `D` | 40 | a frame more than D dB below the loudest is silence (default 40) |
| `--min-silence` | `S` | 0.3 | a pause of at least S seconds separates two pieces (default 0.3) |
| `--pad-seconds` | `S` | 0.1 | silence kept on both sides of a piece (default 0.1) |
| `--hop-seconds` | `S` | 0.01 | the frames the level is measured over (default 0.01) |
| `--min-seconds` | `S` | 0: none | leave out pieces shorter than S seconds (default 0: none) |
| `--max-seconds` | `S` | 0: no limit | the longest piece: silence cuts a longer one at its quietest frame; seconds cuts pieces of S (default 0: no limit) |
| `--resample-width` | `N` | 6 | the resampler's kernel half-width in zero crossings (default 6) |
| `--rolloff` | `F` | 0.99 | the resampler's cutoff as a share of the lower rate's Nyquist frequency (default 0.99) |
| `--clean` | `STAGES\|PIPELINE` | none |  every piece cleaned before it is written: stages, comma-separated, in order: highpass (DC and rumble out), denoise (the noise floor gated off), trim (silence at the ends cut), normalize (speech levelled); or an audio pipeline with values and options ("highpass=80, dehum=50, denoise=1.5, normalize=`-20`"; a JSON array or @FILE; `idrak audio processors` lists them; default none) |
| `--clean-settings` | `F` | the library's | the stages' settings as JSON, a file or inline (default the library's; not with a pipeline, which carries its own) |
| `--transcripts` | `FILE` |  | the texts: JSON Lines rows with "file" (or "audio", "path", "name", "id") and "text" (or "transcript", "sentence"), or lines of NAME`<tab>`TEXT or NAME\|TEXT; matched by file name, then by name without extension |
| `--stats` | flag |  | print the lengths, rates and channels (without `-o`: of the inputs, nothing is written) |
| `--align` | `MODEL` |  | write alignments.jsonl from a CTC speech model (IdrakAudio's) |
| `--align-seconds` | `S` | 60 | audio seconds in one pass of the model while aligning (default 60) |
| `--audio` | `DIR\|ZIP` | beside each file | where the sounds of transcripts files given to `--align` are (default: beside each file) |
| `--source` | `KIND` |  | the speech data's kind for `--align` (transcripts or audio-folder; told from the paths) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `IDRAK_RNNOISE_MODEL` | rnnoise/rnnoise.rnnn under `IDRAK_CACHE` or ~/.cache/idrak | The rnnoise processor's model file when a step gives no model=PATH (RNNoise's classic format) |

**Outputs and files**

- `--out`: the folder to write (the pieces and manifest.jsonl)
- `--stats` prints the lengths (with a histogram), rates and channels, of the inputs alone without `-o.`

**Examples**

```text
idrak data audio recordings/ -o clips --rate 16000 --mono
idrak data audio rec/ -o voice-clips --rate 22050 --mono --split silence --min-seconds 3
idrak data audio rec/ -o clean --clean "highpass=80, dehum=50, denoise=1.5, normalize=-20"
idrak data audio talk.flac -o pieces --split seconds --max-seconds 30 --transcripts texts.jsonl
idrak data audio podcasts/*.mp3 -o wav --rate 16000 --mono --bits 16
idrak data audio corpus/ --stats
idrak data audio rec/ -o clips --rate 16000 --mono --transcripts texts.tsv --align my-ctc
idrak data audio train.jsonl --audio clips.zip --align my-ctc -o aligned
idrak data audio pieces/ --align my-ctc
```

### idrak data mel

**Purpose:** Log-mel features of sound files as .npy (a model's input features), with the options used.

```text
idrak data mel FILE... -o DIR [--preprocessor preprocessor_config.json | feature options] [options]
```

**What it does**

Computes the features of each file (mixed to one channel and resampled to the features' rate) on the device and writes NAME.npy (float32, \[frames, mels\], frames as rows; `--transpose` writes \[mels, frames\] as transformers' input\_features) and features.json (the extractor and every option). The options are a model's preprocessor\_config.json (`--preprocessor` FILE, or the model folder holding it), then the options below over them.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE` | required | sound files (WAV, FLAC, MP3), folders or globs |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` |  | the folder to write |
| `--preprocessor` | `F` |  | a preprocessor\_config.json (sampling\_rate, n\_fft, hop\_length, feature\_size, chunk\_length), or a model folder that has one |
| `--extractor` | `NAME` | the library's: log-mel | the feature extractor by its name (the library's: log-mel, the default) |
| `--sample-rate` | `R` | 16000 | the features' rate (default 16000) |
| `--window-size` | `N` | 400 | the frame's samples, n\_fft (default 400) |
| `--hop-size` | `N` | 160 | samples between frames (default 160) |
| `--window` | `W` |  | hann (default), hamming or rectangular |
| `--no-center` | flag | centred, the sound reflect-padded | frames start at the first sample (default: centred, the sound reflect-padded) |
| `--mels` | `M` | 80 | mel bands (default 80) |
| `--fmin` | `F` | 0 | the filterbank's lowest frequency, Hz (default 0) |
| `--fmax` | `F` | half the rate | its highest, Hz (default: half the rate) |
| `--mel-scale` | `S` |  | slaney (default) or htk |
| `--mel-norm` | `N` |  | slaney (default) or none |
| `--log-floor` | `F` | 1e-10 | the least power before the log (default 1e-10) |
| `--dynamic-range` | `D` | 8 | log values more than D below the largest are raised to it (default 8; none for none) |
| `--normalize` | `O,S` | 4,0.25 | (x + O) \* S after the log (default 4,0.25; none for none) |
| `--pad-seconds` | `S` | 30 | pad or cut each file to S seconds (default 30; 0 for the sound's own length) |
| `--stft-path` | `P` |  | auto (default), host or composed (`IDRAK_STFT_PATH` overrides auto) |
| `--transpose` | flag |  | write \[mels, frames\] |

The [common options](#common-options) apply as well.

**Environment variables**

91 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_STFT_PATH`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--out`: the folder to write
- Computes the features of each file (mixed to one channel and resampled to the features' rate) on the device and writes NAME.npy (float32, \[frames, mels\], frames as rows;
- `--transpose` writes \[mels, frames\] as transformers' input\_features) and features.json (the extractor and every option).

**Examples**

```text
idrak data mel talk.wav -o mels --preprocessor ./whisper-small
idrak data mel clips/ -o mels --mels 128 --pad-seconds 0 -d cuda
idrak data mel talk.wav -o mels --preprocessor preprocessor_config.json --transpose -j
```

### idrak data code

**Purpose:** Turn a code repository into pretraining rows and proven coding tasks (task families, a manifest).

```text
idrak data code REPO -o OUT [options]
```

**What it does**

Walks REPO (a repository or a project folder) once and runs the task families on it: each writes rows (pretraining text) and drafts (coding tasks: a workspace, a check, a solution). A draft becomes a task folder only when the verifier proves it: its check fails on the workspace and passes with the solution. With no verifier (`--verifier` none) the drafts are written under drafts/, marked unproven. OUT gets rows/, tasks/, drafts/, rejected/ (each rejected draft's proof) and manifest.json (the families, the counts asked, kept and rejected with the reasons, the time). Each option is over its `IDRAK_CODE_`\* variable.

The split settings are recorded in the manifest; the group splits and the leakage check come with plan 36's G2.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `REPO` | required | a repository or project folder to walk |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` |  | the output folder (under test-output, for example) |
| `--families` | `A,B` |  | the task families to run, by name, or all (`IDRAK_CODE_FAMILIES`; all) |
| `--skip` | `A,B` |  | folders never read, by name (`IDRAK_CODE_SKIPPED_FOLDERS`; .git, .vs, .idea, the coding languages' build folders and the folders the repository's .gitignore names) |
| `--max-file-bytes` | `N` |  | the largest file read (`IDRAK_CODE_MAX_FILE_BYTES`; 1048576) |
| `--dedupe` | `X` |  | the near-duplicate similarity the row filters drop above (`IDRAK_CODE_DEDUPE`; 0.85) |
| `--seed` | `N` |  | the split's seed (`IDRAK_CODE_SEED`; 0) (a common option) |
| `--split-by` | `KIND` |  | what the split groups by (`IDRAK_CODE_SPLIT_BY`; project) |
| `--eval-fraction` | `F` |  | the share of groups held out (`IDRAK_CODE_EVAL_FRACTION`; 0.1) |
| `--eval-groups` | `A,B` |  | the groups held out, by name (`IDRAK_CODE_EVAL_GROUPS`) |
| `--max-tasks` | `N` |  | the most tasks (and unproven drafts) kept; 0 for no limit (`IDRAK_CODE_MAX_TASKS`) |
| `--max-time` | `SECONDS` |  | the longest the run takes before it writes what it has; 0 for none (`IDRAK_CODE_MAX_TIME`) |
| `--formats` | `A,B` |  | the row formats (`IDRAK_CODE_FORMATS`; JsonLines, the one Idrak.Data writes) |
| `--concurrency` | `N` |  | drafts proven at once; 0 for the CPU threads (`IDRAK_CODE_CONCURRENCY`) |
| `--verifier` | `NAME` |  | the verifier that proves drafts, or none (`IDRAK_CODE_VERIFIER`; coding) |
| `--move-wait` | `SECONDS` |  | how long a task folder's move is tried again while another process holds a file in it (a scanner); 0 for one attempt (`IDRAK_CODE_MOVE_WAIT`; 5) |
| `--list` | flag |  | the task families and verifiers (nothing is run) |

The [common options](#common-options) apply as well.

**Environment variables**

14 variables from the [environment table](#environment-variables) affect this command, by group:

- Code data: `IDRAK_CODE_FAMILIES`, `IDRAK_CODE_SKIPPED_FOLDERS`, `IDRAK_CODE_MAX_FILE_BYTES`, `IDRAK_CODE_DEDUPE`, `IDRAK_CODE_SEED`, `IDRAK_CODE_SPLIT_BY`, `IDRAK_CODE_EVAL_FRACTION`, `IDRAK_CODE_EVAL_GROUPS`, `IDRAK_CODE_MAX_TASKS`, `IDRAK_CODE_MAX_TIME`, `IDRAK_CODE_FORMATS`, `IDRAK_CODE_CONCURRENCY`, `IDRAK_CODE_VERIFIER`, `IDRAK_CODE_MOVE_WAIT`

Also named in its help: `IDRAK_CODE_`.

**Outputs and files**

- `--out`: the output folder (under test-output, for example)
- Walks REPO (a repository or a project folder) once and runs the task families on it: each writes rows (pretraining text) and drafts (coding tasks: a workspace, a check, a solution).
- With no verifier (`--verifier` none) the drafts are written under drafts/, marked unproven.

**Examples**

```text
idrak data code . -o test-output/code-data --max-tasks 50
idrak data code ../my-app -o test-output/my-app-data --families file-text,method-body
idrak data code . -o test-output/code-drafts --families test-subject --verifier none
```

## Retrieval commands

### idrak rag index

**Purpose:** Chunk a folder's text files and build a search index (BM25, and vectors with `--model`).

```text
idrak rag index DIR --out INDEX [options]
```

**What it does**

Reads the text files under DIR (or one file), splits them into overlapping chunks and builds a keyword index (BM25). With `--model`, every chunk is also embedded with that model and searches fuse both results (reciprocal rank fusion). The embeddings are the model's averaged hidden states: the library has no embedding-model loader yet, so a chat model's vectors only complement keyword search (gap noted in plans/done/idrak-cli.md).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `DIR` | required | a folder of text files (or one file) to index |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `INDEX` |  | the index file to write (required) |
| `-f`, `--force` | flag |  | replace an existing index file |
| `-m`, `--model` | `MODEL` |  | embed the chunks with MODEL for vector search (hybrid index) |
| `--chunk` | `N` | 200 words, or 5 sentences | units per chunk (default 200 words, or 5 sentences) |
| `--overlap` | `N` | 40 words, or 1 sentence | units shared by consecutive chunks (default 40 words, or 1 sentence) |
| `--sentences` | flag |  | count chunks in sentences rather than words |
| `--extensions` | `LIST` | .md,.markdown,.txt,.text,.rst | the files to read (default .md,.markdown,.txt,.text,.rst; '\*' for every file) |
| `--max-tokens` | `N` | 512 | tokens of a chunk the model embeds (default 512) |
| `--keywords` | `NAME` | bm25 | the keyword index (default bm25) |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: the index file to write (required)

**Examples**

```text
idrak rag index ./docs -o docs.idx
idrak rag index ./docs -o docs.idx -m org/model --chunk 120 --overlap 20
```

### idrak rag search

**Purpose:** The best passages of an index for a query, with scores (no generation).

```text
idrak rag search "query" --index INDEX [options]
```

**What it does**

Searches an index built by '`idrak rag index`': keywords (BM25), and with a hybrid index also vectors from the model it was built with, fused by rank. Scores are BM25, or fused scores for a hybrid index.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `"query"` | required | the search text |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--index` | `INDEX` |  | the index file (required) |
| `--top` | `N` | 5 | passages to show (default 5) |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak rag search "reset the device" --index docs.idx
idrak rag search "install on Android" --index docs.idx --top 10 -j
```

### idrak rag ask

**Purpose:** Answer a question from an index's passages with a chat model, citing them.

```text
idrak rag ask "question" --index INDEX --model MODEL [options]
```

**What it does**

Finds the best passages, shows them numbered to the chat model and streams its answer; the passages it cites as \[n\] are listed after it.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `"question"` | required | the question to answer from the index |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--index` | `INDEX` |  | the index file (required) |
| `-m`, `--model` | `MODEL` |  | the chat model (required) |
| `-k`, `--kv` | `FORMAT` |  | its key/value cache format |
| `--context` | `N` |  | its context length; `--adapter` DIR: merge an adapter first |
| `--top` | `N` | 4 | passages shown to the model (default 4) |
| `-s`, `--system` | `TEXT` |  | a system message |
| `--max-tokens` | `N` | 512 | longest answer (default 512) |
| `--temperature` | `T` | 0: greedy | sampling temperature (default 0: greedy) |
| `--think`, `--no-think` | flag |  | the reasoning mode passed to the chat template |
| `--adapter` | `DIR` |  | merge an adapter first |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

Also named in its help: `IDRAK_CACHE`.

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak rag ask "How do I reset?" --index docs.idx -m org/model --no-think
idrak rag ask "What does IDRAK_CACHE change?" --index docs.idx -m mymodel --top 6 -j
```

### idrak rag eval

**Purpose:** Retrieval quality of an index (hit rate, MRR) on question/passage pairs.

```text
idrak rag eval --index INDEX --questions FILE [options]
```

**What it does**

FILE is JSON Lines, one question per line: `{"question": "...", "document": "guide.md"}` and/or `{"passage": "text the answer contains"}`. A retrieved chunk answers when it comes from that document (its path, or a path ending with it) or contains the passage (ignoring case and spacing); with both, it must do both. Reported: hit rate at 1 and at `--top`, and the mean reciprocal rank (MRR) of the first chunk that answers.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--index` | `INDEX` |  | the index file (required) |
| `--questions` | `FILE` |  | the questions (required) |
| `--top` | `N` | 5 | chunks retrieved per question (default 5) |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak rag eval --index docs.idx --questions questions.jsonl
idrak rag eval --index docs.idx --questions questions.jsonl --top 10 -j
```

## Measure commands

### idrak bench

**Purpose:** Speed of a model (tokens per second, GFLOP/s, memory) or of the kernels on a device.

```text
idrak bench [MODEL] [options]
```

**Aliases:** `idrak b`

**What it does**

With MODEL (a Hugging Face id, a folder, a GGUF file or an alias): prompt and generation tokens per second, GFLOP/s (2 x parameters per token) and the memory used on the device. Without one: the kernel benchmarks, each with its first call (Cold: what a first token pays) apart from its warm value: the median of the timed calls after a warm-up that runs rounds until the last few agree and the JIT has nothing left to compile. Documents (reading, drawing, writing, editing, signing) have their own: `idrak bench documents`.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | optional | a Hugging Face id, a folder, a GGUF file or an alias; without it the kernel benchmarks run |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `FORMAT` |  | the key/value cache format (`IDRAK_KV_CACHE_TYPE`) |
| `--context` | `N` |  | the model's context length |
| `--adapter` | `DIR` |  | merge a LoRA or DoRA adapter first |
| `--prompt-tokens` | `N` | 512, at most the context | prompt length (default 512, at most the context) |
| `--tokens` | `N` | 128 | tokens to generate (default 128) |
| `--num-ctx` | `N` | the prompt and the tokens | with a model: the context window a generation may use (default the prompt and the tokens); a long one (32768) shows what its key/value caches hold: they grow on demand (`IDRAK_KV_GROW`=0 reserves the whole window, as before), see the memory peak |
| `-w`, `--weights` | `TYPE` |  | every projection's weight and the token table written as TYPE by its type's encoder (a built-in type's name: q4\_k, q8\_0, int8, bfloat16, float8\_e4m3, ...; int8 and int16 rows carry a float32 scale a row; the alias's "weights"); kept as its checkpoint stores it when not given |
| `--kernels` | `LIST` | all | without a model: matmul,attention (default all) |
| `--small` | flag |  | without a model: small shapes (slow devices, quick checks) |
| `-n`, `--repeat` | `N` | 3 with a model, 10 for kernels | runs per measurement (default 3 with a model, 10 for kernels); the median is kept |
| `--warmup` | `TIME` | 2s | without a model: the longest warm-up of one measurement (default 2s; 0: none beyond the cold call; `IDRAK_BENCH_WARMUP`) |
| `--warmup-calls` | `N` | 100000 | without a model: the most warm-up calls of one measurement (default 100000; `IDRAK_BENCH_WARMUP_CALLS`) |
| `--settle` | `PCT` | 5 | without a model: the warm-up stops once its last rounds' medians agree within PCT percent and the last round compiled no method (default 5; `IDRAK_BENCH_SETTLE`) |
| `--settle-rounds` | `N` | 3 | without a model: how many rounds in a row must agree (default 3; `IDRAK_BENCH_SETTLE_ROUNDS`) |
| `--warmup-round` | `T` | 100ms | without a model: the shortest warm-up round, at least one call (default 100ms; `IDRAK_BENCH_WARMUP_ROUND`) |
| `--fill-rounds` | `N` | 1000 | with a model: the most warm-up runs added while the device re-times its measured choices' ties in the real step or pass (default 1000; 0: none; `IDRAK_BENCH_FILL_ROUNDS`) |
| `--fill-full-every` | `N` | 32 | with a model: while only a prompt's ties are open, a fill run is the prompt alone no decoding after it, and every Nth in a row a whole generation (default 32; 1: every run whole; `IDRAK_BENCH_FILL_FULL_EVERY`) |
| `--devices` | `LIST` |  | the same benchmark on several devices in one table: 'all' (every listed device) or names, e.g. cpu,vulkan:0 (instead of `--device`) |
| `--draft` | `MODEL` |  | with a model: also time speculative decoding with MODEL drafting (a smaller model of the same vocabulary, loaded on the same device with the same `-k`): tokens per second with it (its first run apart, Cold), the share of its tokens kept, and whether the greedy tokens are the same as without it |
| `--draft-tokens` | `N` | 0: adapted to the acceptance | with `--draft`: tokens a round proposes (default 0: adapted to the acceptance) |
| `--save` | `NAME` |  | keep the results as NAME under the cache folder (bench/NAME.json) |
| `--compare` | `NAME` |  | show the change against the results saved as NAME |

The [common options](#common-options) apply as well.

**Environment variables**

111 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Tests and diagnostics: `IDRAK_BENCH_WARMUP`, `IDRAK_BENCH_WARMUP_CALLS`, `IDRAK_BENCH_SETTLE`, `IDRAK_BENCH_SETTLE_ROUNDS`, `IDRAK_BENCH_WARMUP_ROUND`, `IDRAK_BENCH_FILL_ROUNDS`, `IDRAK_BENCH_FILL_FULL_EVERY`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--save`: keep the results as NAME under the cache folder (bench/NAME.json)

**Examples**

```text
idrak bench org/model -d vulkan:0
idrak b mymodel --save laptop && idrak b mymodel --compare laptop
idrak bench --kernels matmul -d cuda:0 -j
idrak bench --devices cpu --warmup 5s --settle 2 -n 30
idrak b mymodel --devices all
idrak b big-model --draft small-model -d cuda:0
```

### idrak bench documents

**Purpose:** Speed and memory of reading, drawing, writing, editing and signing documents, cold and warm.

```text
idrak bench documents [options]
```

**Aliases:** `idrak b documents`

**What it does**

Runs the library's document work on sets of PDF files, each case once cold (its first run on a set; on the first set it also compiles the case's code) and then `--repeat` times warm, a full collection before each run: the time (the median of the warm runs), the managed bytes allocated on every thread and the process's working set at its highest (sampled through the run). Writing cases write to a stream that counts, so the writer is measured, not a disk. The library's settings come from their variables (`IDRAK_DOCUMENT_`\*, `IDRAK_CPU_THREADS`, ...); the limits they leave unset are measured from the machine's memory once, when the bench starts, and every run of every case reads under those same limits (the saved results record them).

Cases (in order): open (files opened, their pages counted); text-lines, text-content (every page's text through the lines layout, and with none); text-parallel (text-lines over the CPU threads: the files at once, or a file's pages); images (every image decoded); draw (pages drawn at each `--dpi`); write-image (each file's images written as an image PDF); write-vector (each file's paths and text written back as a vector PDF); edit-incremental, edit-rewrite (the information changed and saved); fill (every text field filled, saved); sign (signed with the sample generator's test certificate, saved incrementally); check (every signature sign made, checked).

Sets: samples (test-output/documents/samples, the hostile samples its manifest names left out), large (test-output/documents/large: each of its files and folders a set of its own), or any folder or PDF file. A file no format opens (a password, damage) is listed as refused and left out of every run. A cap on the files (`--draw-files`, `--short`) spreads over every file of the set, refused or not, so every run takes the same files.

Shows its progress: the case and set, the run, how far it is, how fast and the time left.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--cases` | `LIST` | all | the cases, comma-separated, or all (default all; `IDRAK_BENCH_DOCUMENTS_CASES`) |
| `--sets` | `LIST` | samples,large | samples, large, or folders and files, comma-separated (default samples,large; `IDRAK_BENCH_DOCUMENTS_SETS`) |
| `--dpi` | `LIST` | 150,300 | the resolutions pages are drawn at (default 150,300; `IDRAK_BENCH_DOCUMENTS_DPI`) |
| `-n`, `--repeat` | `N` | 3 | warm runs of each case after its cold one; the median is kept (default 3; `IDRAK_BENCH_DOCUMENTS_REPEAT`) |
| `--draw-files` | `N` | 50, 0: all | the most files a drawing case takes from a set, spread evenly (default 50, 0: all; `IDRAK_BENCH_DOCUMENTS_DRAW_FILES`) |
| `--draw-pages` | `N` | 10, 0: all | the most pages drawn of a file (default 10, 0: all; `IDRAK_BENCH_DOCUMENTS_DRAW_PAGES`) |
| `--font` | `FILE` | none: such text is left out and counted | a font for text whose font a file does not embed, in write-vector (default none: such text is left out and counted; `IDRAK_BENCH_DOCUMENTS_FONT`) |
| `--certificate` | `F` | the sample generator's test certificate under the samples, never a real one | sign's certificate (PEM; default the sample generator's test certificate under the samples, never a real one) |
| `--key` | `FILE` | the file beside it, or the certificate's own file | its private key (PEM; default the file beside it, or the certificate's own file) |
| `--chain` | `FILE` |  | a certificate between it and the root, embedded in the signature |
| `--trust` | `FILE` |  | the root check trusts |
| `--short` | flag |  | a quick check: at most 6 files of each set, 2 pages of each, one warm run, one resolution |
| `--hash` | flag |  | hash every run's output (text, pixels, written bytes; SHA-256), file by file, into the results, so two runs or two saved results show the same output; a case whose runs differ names each file that differs and its hash in each run (the hashing is inside the runs' time). An encrypted output (a fresh random IV every save) is hashed by what it reads back to (its information and encryption, pages, fields, outline, attachments, signatures' checks), read after the run is measured: "read back: N encrypted" |
| `--save` | `NAME` |  | keep the results as NAME under the cache folder (bench/NAME.json) |
| `--compare` | `NAME` |  | show the change against the results saved as NAME: whether it read under other limits, and, hashed, which outputs changed, their files, and whether the other limits explain it (a file read back in one and hashed by its bytes in the other is named, not compared) |

The [common options](#common-options) apply as well.

**Environment variables**

34 variables from the [environment table](#environment-variables) affect this command, by group:

- Tests and diagnostics: `IDRAK_BENCH_DOCUMENTS_CASES`, `IDRAK_BENCH_DOCUMENTS_SETS`, `IDRAK_BENCH_DOCUMENTS_DPI`, `IDRAK_BENCH_DOCUMENTS_REPEAT`, `IDRAK_BENCH_DOCUMENTS_DRAW_FILES`, `IDRAK_BENCH_DOCUMENTS_DRAW_PAGES`, `IDRAK_BENCH_DOCUMENTS_FONT`
- Fonts: `IDRAK_WOFF_COMPRESSION`, `IDRAK_FONT_CURVE_TOLERANCE`
- Documents: `IDRAK_DOCUMENT_MAX_OBJECTS`, `IDRAK_DOCUMENT_MAX_DEPTH`, `IDRAK_DOCUMENT_LAYOUT`, `IDRAK_DOCUMENT_MAX_STREAM_BYTES`, `IDRAK_DOCUMENT_CACHE_BYTES`, `IDRAK_DOCUMENT_IMAGE_ENCODING`, `IDRAK_DOCUMENT_JPEG_QUALITY`, `IDRAK_DOCUMENT_EMBED_FONTS`, `IDRAK_DOCUMENT_SAVE_MODE`, `IDRAK_DOCUMENT_DPI`, `IDRAK_DOCUMENT_BAND_PIXELS`, `IDRAK_DOCUMENT_SHADING_STEPS`, `IDRAK_DOCUMENT_MAX_TILE_PIXELS`, `IDRAK_DOCUMENT_FILL_FLATNESS`, `IDRAK_DOCUMENT_STROKE_FLATNESS`, `IDRAK_DOCUMENT_FONTS`, `IDRAK_DOCUMENT_SIGNATURE_ONLINE`, `IDRAK_DOCUMENT_SIGNATURE_RSA_BITS`, `IDRAK_DOCUMENT_SIGNATURE_CHAIN`, `IDRAK_DOCUMENT_SIGNATURE_POLICIES`, `IDRAK_DOCUMENT_SIGNATURE_EXPLICIT_POLICY`, `IDRAK_DOCUMENT_SIGNATURE_INHIBIT_MAPPING`, `IDRAK_DOCUMENT_SIGNATURE_INHIBIT_ANY_POLICY`, `IDRAK_DOCUMENT_SIGNATURE_GRACE`, `IDRAK_DOCUMENT_SIGNATURE_NAME_CHECKS`

Also named in its help: `IDRAK_CPU_THREADS`, `IDRAK_DOCUMENT_`.

**Outputs and files**

- `--save`: keep the results as NAME under the cache folder (bench/NAME.json)
- Writing cases write to a stream that counts, so the writer is measured, not a disk.
- The library's settings come from their variables (`IDRAK_DOCUMENT_`\*, `IDRAK_CPU_THREADS`, ...); the limits they leave unset are measured from the machine's memory once, when the bench starts, and every run of every case reads under those same limits (the saved results record them).
- `IDRAK_BENCH_DOCUMENTS_DRAW_PAGES`) `--font` FILE a font for text whose font a file does not embed, in write-vector (default none: such text is left out and counted;
- SHA-256), file by file, into the results, so two runs or two saved results show the same output; a case whose runs differ names each file that differs and its hash in each run (the hashing is inside the runs' time).

**Examples**

```text
idrak bench documents --save laptop
idrak bench documents --compare laptop --cases text-lines,draw --dpi 150
idrak b documents --sets ./reports,./newsletters --cases open,text-lines,text-parallel -n 5
idrak bench documents --sets large --cases write-image,write-vector --font fonts/sans.ttf --hash
```

### idrak eval

**Purpose:** Answer metrics of a chat model on held-out conversations (accuracy, exact match, F1, error rates).

```text
idrak eval MODEL SET.jsonl [options]
```

**What it does**

SET.jsonl holds one conversation per line, `{"messages": [...]}`, ending with the reference assistant answer; the model answers the turns before it (greedy decoding, so results repeat) and the answer is scored.

The error rates (cer, wer) are lower for better answers.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |
| `SET.jsonl` | required | one conversation per line (`{"messages": [...]}`) ending with the reference assistant answer |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `FORMAT` |  | the key/value cache format |
| `--context` | `N` |  | the context length; `--adapter` DIR: merge an adapter first |
| `--metric` | `NAME` | number for '\#\#\#\# n' references, else f1 | auto (default: number for '\#\#\#\# n' references, else f1) or a metric's name: cer, wer, number, exact, contains, f1 |
| `--max-tokens` | `N` | 512 | longest answer (default 512) |
| `--batch` | `N` | 1 | conversations answered together (default 1) |
| `--limit` | `N` |  | only the first N conversations |
| `--think`, `--no-think` | flag | the template's | the reasoning mode passed to the chat template (default: the template's) |
| `-o`, `--out` | `FILE` |  | write every answer with its score as JSON Lines |
| `--adapter` | `DIR` |  | merge an adapter first |

The [common options](#common-options) apply as well.

**Environment variables**

104 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_PREFILL_CHUNK`, `IDRAK_PREFILL_MIN_CHUNK`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: write every answer with its score as JSON Lines

**Examples**

```text
idrak eval org/model test-set.jsonl --limit 100 --no-think
idrak eval ./tuned held-out.jsonl --metric exact -o answers.jsonl -j
```

### idrak score

**Purpose:** Score a text under a model: its perplexity (compare fine-tunes).

```text
idrak score MODEL FILE [options]
```

**Aliases:** `idrak perplexity`

**What it does**

The text is tokenized and read in windows of `--window` tokens (each window starts afresh, a prompt pass through the key/value cache generation takes); every token after the first of a window is scored (from the `--score-from`'th). Lower is better; compare runs on the same text, window, scored tokens and cache.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |
| `FILE` | required | the text file whose perplexity is measured |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `FORMAT` | `IDRAK_KV_CACHE_TYPE`, else auto: the precision gate's choice, as generation's | the key/value cache the windows are read through: float32, float16, int8, bfloat16 or auto (default `IDRAK_KV_CACHE_TYPE`, else auto: the precision gate's choice, as generation's) |
| `--context` | `N` |  | the model's context length; `--adapter` DIR: merge an adapter first |
| `-w`, `--weights` | `TYPE` |  | every projection's weight and the token table written as TYPE by its type's encoder (a built-in type's name: q4\_k, q8\_0, int8, bfloat16, float8\_e4m3, ...; int8 and int16 rows carry a float32 scale a row; the alias's "weights"); kept as its checkpoint stores it when not given |
| `--window` | `N` | the context, at most 1024 | tokens per window (default the context, at most 1024) |
| `--max-tokens` | `N` |  | score only the first N tokens of the text |
| `--score-from` | `N` | 1: every token after the first | score each window's tokens from its Nth on, the first N predicted from those before (default 1: every token after the first; 257 with `--window` 512: the tokens llama.cpp's perplexity tool scores, its windows' second halves) |
| `--adapter` | `DIR` |  | merge an adapter first |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak score org/model wiki.txt
idrak score org/model wiki.txt -j
```

### idrak profile

**Purpose:** Time per layer, operation and kernel of one decoding step or one prompt pass.

```text
idrak profile MODEL [options]
```

**What it does**

Reads a prompt into the key/value cache, then times a decoding step (each layer's median over `--steps` steps), or, with `--pass` prompt, one whole prompt pass of `--prompt-tokens` into a fresh cache, each after a garbage collection: each layer of the network (the device drained before and after it; with the memory it allocated and the garbage collections it caused; over the whole pass, how many cores were busy: the process's CPU time over the wall time), the operations and inner layers it ran (telemetry, timed with the device drained around each), and the kernels on devices that time them. Every pass runs as generation runs the network: in its precision, and a prompt's layers past the last cached one over the last position only. Timings with draining are slower than normal decoding; compare their shares, and use '`idrak bench`' for speed.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-k`, `--kv` | `FORMAT` |  | the key/value cache format |
| `--context` | `N` |  | the context length; `--adapter` DIR: merge an adapter first |
| `--prompt-tokens` | `N` | 128 | tokens in the cache before the step, or the prompt pass's length (default 128) |
| `--pass` | `KIND` | one decoding step | step (one decoding step, the default) or prompt (one prompt pass) |
| `--top` | `N` | 15 | rows per table (default 15) |
| `--cluster` | `FILE` |  | run the model as a pipeline over a simulated cluster of the topology (a stage a rank, or `--stages` N): a token's hops between the stages as rows, their bytes, wall and simulated time |
| `--stages` | `N` |  | with `--cluster`: the pipeline's stages (one per rank) |
| `--steps` | `N` | 5 | the decoding steps timed: a step profile's median (default 5), or with `--cluster` (default 4) |
| `--adapter` | `DIR` |  | merge an adapter first |

The [common options](#common-options) apply as well.

**Environment variables**

184 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak profile org/model -d vulkan:0
idrak profile mymodel --prompt-tokens 1000 -j
idrak profile org/model -d cpu --pass prompt --prompt-tokens 512
idrak profile my-model --cluster two.json --steps 8
```

### idrak check

**Purpose:** Compare token ids, chat templates, logits and greedy output with a transformers reference.

```text
idrak check MODEL --reference FILE [options]
```

**What it does**

FILE is the JSON that tools/pytorch/pretrained\_reference.py writes: "texts" (text and ids), "chats" (messages, tools and the rendered template), "tools", and "runs" (prompt ids, last-position logits, greedy ids and text). Logits must agree within 2e-3 of the largest and greedy text exactly; with a key/value cache in a format of one's own only the top token is required. Exit code 1 when anything differs.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the model: a Hugging Face id, a model folder, a .gguf file or an alias; `--reference` names the reference file to compare with |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--reference` | `FILE` |  | the reference JSON (required) |
| `-k`, `--kv` | `FORMAT` |  | the key/value cache format |
| `--context` | `N` | the reference's | the context length; `--adapter` DIR: merge an adapter (default: the reference's) |
| `--adapter` | `DIR` | the reference's | merge an adapter (default: the reference's |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- FILE is the JSON that tools/pytorch/pretrained\_reference.py writes: "texts" (text and ids), "chats" (messages, tools and the rendered template), "tools", and "runs" (prompt ids, last-position logits, greedy ids and text).

**Examples**

```text
idrak check org/model --reference reference.json
idrak check ./tuned --reference ref.json -d vulkan:0 -j
```

### idrak tuning show

**Purpose:** The kernel choices measured on this machine (the tuning caches); `--reset` clears them.

```text
idrak tuning show [options]
```

**What it does**

Reads the tuning caches the backends write as they measure their choices: the CPU's measured choices (tuning/cpu/choices-\*.txt, one file per processor, threads and instruction sets: each operation's width and the described lane's variant per shape), the CUDA kernel choices (tuning/cuda/\*.txt, one file per CUDA, Vulkan or HIP device and driver) and the Vulkan runtime and kernel choices (vulkan/tuning.tsv), and a cluster's: the link profiles `idrak cluster calibrate` fitted (cluster/link-\*.txt) and the chunk and bucket sizes the collectives measured (cluster/tuning.txt), all under the cache folder unless the variables below move them. Each choice is shown with what it was measured on.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--backend` | `NAME` |  | only cpu, cuda, vulkan or cluster |
| `--reset` | flag |  | delete the caches (or the `--backend` one): choices are measured again on next use |

The [common options](#common-options) apply as well.

**Environment variables**

172 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak tuning show
idrak tuning show --backend vulkan -j
idrak tuning show --reset --backend cuda
idrak tuning show --backend cluster
```

## Design commands

### idrak suggest

**Purpose:** Design a network and its training setup for a data set.

```text
idrak suggest DATA|RUN [options]
```

**Aliases:** `idrak sg`

**What it does**

DATA is a CSV, TSV, JSON Lines, JSON or Parquet file (or a folder of them), a folder of class folders of images, chat rows (conversations or text) or preference rows (chosen and rejected answers). Writes network.json (the network builder's JSON: Network.FromJson and `idrak train` read it), train.json and prep.json; with `--base`, tune.json. RUN (a run folder, its log.jsonl, or a name from `idrak runs list`) lists the settings the library suggested while the run trained (a cluster run's: local SGD, accumulation, buckets, top-k, the collective).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `DATA\|RUN` | required | a dataset (CSV, TSV, JSON Lines, JSON, Parquet, a folder of class folders of images, chat or preference rows) or a run folder whose logged suggestions are listed |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-t`, `--target` | `COL` | a column named like a target, else the last one | the column to predict (default: a column named like a target, else the last one) |
| `--text` | `COL` |  | a text column: designs a text model (words as tokens) |
| `--task` | `NAME` | from the data | regression, classify, image, sequence, chat or preference (default: from the data) |
| `--budget` | `SIZE` |  | small, medium (default) or large: the parameter cap ÷4, ×1 or ×4 |
| `--max-params` | `N` |  | the parameter cap itself (e.g. 50000, 50k, 2M) |
| `-n`, `--search` | `N` |  | train N candidates briefly on the device and keep the best on held-out data |
| `-e`, `--explain` | flag |  | print the rule behind each choice |
| `-b`, `--base` | `MODEL` |  | a base language model: a LoRA setup (tune.json) sized to the device for chat, preference and text data; looked up in the local caches only (`idrak pull` fetches it) |
| `-o`, `--out` | `DIR` | the current folder | where the files go (default: the current folder) |
| `--assist` | `MODEL` |  | a local chat model explains the choices in plain words (it never changes them) |
| `-k`, `--kv` | `FORMAT` |  |  |
| `--context` | `N` |  |  |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- `--out`: where the files go (default: the current folder)

**Examples**

```text
idrak sg houses.csv -t SalePrice -e            design a network for a CSV, with the reasons
idrak sg ./shapes -n 6 -d vulkan:0             try 6 CNN variants on the CUDA, Vulkan or HIP device, keep the best
idrak sg reviews.jsonl -t label --text review  a text classifier
idrak sg chats.jsonl -b owner/model -o ./run    LoRA setup sized to the device
idrak sg ./run                                 the settings suggested while a run trained
Limits: 12-bit and arithmetic-coded JPEG files are not decoded;
a CUDA, Vulkan or HIP device's memory is known only through a configured limit (the library does not report it).
```

### idrak explain

**Purpose:** Layers, shapes, parameters, FLOPs and memory of a network.json.

```text
idrak explain NETWORK.json [--batch N] [options]
```

**Aliases:** `idrak x`

**What it does**

NETWORK.json is the network builder's JSON (written by `idrak suggest`, NetworkBuilder.ToJson or a model package's architecture), or a folder holding network.json. The batch size for memory is `--batch`, else a train.json next to it, else 32. FLOPs count a multiply-add as two, forward only; a training step costs about three times as much. Memory: float32 weights; inference keeps a layer's input and output; training with AdamW keeps weights, gradients and two moments (16 bytes per parameter) and every activation twice (for the backward pass).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NETWORK.json` | required | the network builder's JSON (or a folder holding network.json) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--batch` | `N` |  | the batch size the memory is computed for |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- NETWORK.json is the network builder's JSON (written by `idrak suggest`, NetworkBuilder.ToJson or a model package's architecture), or a folder holding network.json.

**Examples**

```text
idrak x ./run/network.json                 parameters, FLOPs, memory
idrak explain network.json -d vulkan:0 -j  against the CUDA, Vulkan or HIP device, as JSON
idrak x network.json --batch 256           memory at a larger batch
Limits: a CUDA, Vulkan or HIP device's memory is known only through a configured limit (the library does not report it).
```

### idrak viz

**Purpose:** Draw a network.json as text, Mermaid or SVG.

```text
idrak viz NETWORK.json [--as text|mermaid|svg]
```

**What it does**

Prints the layers top to bottom with their output shapes and parameters: as a text diagram (default), a Mermaid flowchart (paste into Markdown) or an SVG picture (redirect to a file).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `NETWORK.json` | required | the network builder's JSON to draw |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--as` | `NAME` |  | text (default), mermaid or svg |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak viz ./run/network.json
idrak viz network.json --as svg > network.svg
```

## Developers commands

### idrak new

**Purpose:** Writes a new project: console, webapi, rag or plugin.

```text
idrak new console|webapi|rag|plugin NAME [options]
```

**What it does**

```text
  console  a console app that trains a small network, saves a model package and predicts from it
  webapi   a Web API serving a model package through the inference engine (Idrak.AspNetCore)
  rag      retrieval over a folder of text files, answered with citations by a chat model (Idrak.Text)
  plugin   a plug-in bringing a differentiable function, with tests on the public API only
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `console\|webapi\|rag\|plugin` | required | the project template |
| `NAME` | required | the project's name: a letter, then letters, digits, '.', '\_' or '-' |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` | ./NAME | where to write it (default ./NAME) |
| `-f`, `--force` | flag |  | write into a folder that is not empty |
| `--source` | `DIR` |  | reference the projects of an Idrak source checkout instead of the packages |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: where to write it (default ./NAME)

**Examples**

```text
idrak new plugin MyFormat
idrak new webapi PriceApi -o ./services/price
idrak new console Demo --source ~/src/Idrak
```

### idrak test

**Purpose:** Runs the library's tests from a source checkout.

```text
idrak test [--filter TEXT] [--device NAME] [-- RUNNER ARGUMENTS]
```

**Needs from its host:** CommandNeeds . ChildProcesses

**What it does**

Runs tests/Idrak.Tests of the Idrak source checkout that holds the current folder (dotnet run `-c` Release). Arguments after -- go to the test runner (e.g. -- `--bench-window`, -- `--progress` `--failures-only`). Variables saved by `idrak env set` reach it too.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--filter` | `TEXT` |  | only tests whose name contains TEXT (`IDRAK_FILTER`) |
| `-d`, `--device` | `NAME` | every device found | only this device, or several separated by commas (`IDRAK_DEVICES`); default every device found (a common option) |

The [common options](#common-options) apply as well.

**Environment variables**

189 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_ACTIVATION_ESTIMATE`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Tests and diagnostics: `IDRAK_DEVICES`, `IDRAK_FILTER`, `IDRAK_TIMEOUT`, `IDRAK_SPIRV_VAL`, `IDRAK_PROFILE_COLD`, `IDRAK_PROFILE_WARM`, `IDRAK_PROFILE_STATISTIC`, `PATH`
- Cluster: `IDRAK_CLUSTER_TOPOLOGY`, `IDRAK_CLUSTER_NODE`, `IDRAK_RANK`, `IDRAK_WORLD_SIZE`, `IDRAK_COORDINATOR`, `IDRAK_CLUSTER_TRANSPORT`, `IDRAK_CLUSTER_SELECTOR`, `IDRAK_CLUSTER_COLLECTIVE`, `IDRAK_CLUSTER_KEY`, `IDRAK_CLUSTER_PORT`, `IDRAK_CLUSTER_TIMEOUT`, `IDRAK_CLUSTER_RETRIES`, `IDRAK_CLUSTER_STOP`, `IDRAK_CLUSTER_STOP_EVERY`, `IDRAK_CLUSTER_STOP_WAIT`, `IDRAK_CLUSTER_CHUNK_BYTES`, `IDRAK_CLUSTER_CHUNK_PROBE`, `IDRAK_CLUSTER_TUNING_FILE`, `IDRAK_CLUSTER_IN_FLIGHT`, `IDRAK_CLUSTER_RECEIVE_BYTES`, `IDRAK_CLUSTER_ASYNC_STAGING`, `IDRAK_CLUSTER_DEVICE_COLLECTIVES`, `IDRAK_CLUSTER_DEVICE_ACTIVATIONS`, `IDRAK_CLUSTER_DIRECT_WAKE`, `IDRAK_CLUSTER_OWN_TENSORS`, `IDRAK_CLUSTER_STREAMED_SAVE`, `IDRAK_CLUSTER_SHARE_TUNING`, `IDRAK_CLUSTER_SOCKET_BUFFER`, `IDRAK_CLUSTER_BUCKET_BYTES`, `IDRAK_CLUSTER_MESSAGE_COST`, `IDRAK_CLUSTER_OVERLAP`, `IDRAK_CLUSTER_COMPRESSION`, `IDRAK_CLUSTER_TOPK`, `IDRAK_CLUSTER_ERROR_FEEDBACK`, `IDRAK_CLUSTER_LOCAL_SGD`, `IDRAK_CLUSTER_SYNC_WEIGHTS`, `IDRAK_CLUSTER_REBALANCE_EVERY`, `IDRAK_CLUSTER_REBALANCE_STEPS`, `IDRAK_CLUSTER_REBALANCE_TOLERANCE`, `IDRAK_CLUSTER_GRADIENT_SYNC`, `IDRAK_CLUSTER_START`, `IDRAK_CLUSTER_SHARD`, `IDRAK_CLUSTER_GATHER_BYTES`, `IDRAK_CLUSTER_PLACEMENT`, `IDRAK_CLUSTER_MICROBATCHES`, `IDRAK_CLUSTER_SCHEDULE`, `IDRAK_CLUSTER_STAGES`, `IDRAK_CLUSTER_PIPELINE_BALANCE`, `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE`, `IDRAK_CLUSTER_STAGE_LAYERS`, `IDRAK_CLUSTER_PIPELINE_CUTS`, `IDRAK_CLUSTER_SUGGEST_SHARE`, `IDRAK_CLUSTER_SUGGEST`, `IDRAK_CLUSTER_SUGGEST_STEPS`, `IDRAK_CLUSTER_SUGGEST_MAX_STEPS`, `IDRAK_CLUSTER_PROFILES_FILE`, `IDRAK_CLUSTER_SEED`, `IDRAK_CLUSTER_MODE`, `IDRAK_CLUSTER_THROTTLE`, `IDRAK_CLUSTER_FAILURES`, `IDRAK_CLUSTER_REPLAY_STEP`, `IDRAK_CLUSTER_CLOCK`, `IDRAK_CLUSTER_CARVE_FROM`, `IDRAK_CLUSTER_EVENT_LOG`, `IDRAK_CLUSTER_EVENT_LOG_FLUSH`, `IDRAK_CLUSTER_RELEASE_DEVICES`, `IDRAK_CLUSTER_LOG_TRANSFERS`, `IDRAK_CLUSTER_FAULT_RATE`, `IDRAK_CLUSTER_SLOW_FACTOR`, `IDRAK_CLUSTER_FAULT_DURATION`, `IDRAK_CLUSTER_LOSS_SHARE`, `IDRAK_CLUSTER_LATE_STEPS`, `IDRAK_CLUSTER_DEVICE`, `IDRAK_CLUSTER_RUN`, `IDRAK_CLUSTER_PARENT`, `IDRAK_CLUSTER_RETRY_DELAY`, `IDRAK_CLUSTER_SHM_BYTES`, `IDRAK_CLUSTER_SHM_FOLDER`, `IDRAK_CLUSTER_SHM_SPIN`, `IDRAK_CLUSTER_SHM_CHECK`, `IDRAK_CLUSTER_CONTROL`, `IDRAK_CLUSTER_CONTROL_POLL`, `IDRAK_CLUSTER_PROBE_BYTES`
- Command sandbox: `IDRAK_SANDBOX`, `IDRAK_SANDBOX_PROGRAM`, `IDRAK_SANDBOX_IMAGE`, `IDRAK_SANDBOX_NETWORK`, `IDRAK_CODING_LANGUAGES`, `IDRAK_AGENT_COMMANDS`, `IDRAK_WRITE_POLICY`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- Variables saved by `idrak env set` reach it too.

**Examples**

```text
idrak test
idrak test --filter "cli dev" -d cpu
idrak test -d vulkan:0 -j
idrak test -d cuda:0 -- --bench-window
```

### idrak onnx import

**Purpose:** Imports an ONNX model into Idrak layers and saves a model package (.ikm).

```text
idrak onnx import FILE.onnx [-o OUT.ikm] [--shape D,D,...] [--force]
```

**What it does**

Prints the layers (or the graph's nodes), the approximations made and the file's metadata, and saves the model with its weights as a package that Predictor.Load, `idrak predict` and the inference engine read.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE.onnx` | required | the ONNX model to import |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` | FILE.ikm next to the model | the package to write (default FILE.ikm next to the model) |
| `--shape` | `D,...` |  | one input sample's shape without the batch, when the file leaves it dynamic (e.g. 3,32,32) |
| `-f`, `--force` | flag |  | overwrite the package |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--out`: the package to write (default FILE.ikm next to the model)
- Prints the layers (or the graph's nodes), the approximations made and the file's metadata, and saves the model with its weights as a package that Predictor.Load, `idrak predict` and the inference engine read.
- Options: `-o`, `--out` FILE the package to write (default FILE.ikm next to the model) `--shape` D,... one input sample's shape without the batch, when the file leaves it dynamic (e.g. 3,32,32) `-f`, `--force` overwrite the package Examples:

**Examples**

```text
idrak onnx import model.onnx
idrak onnx import resnet.onnx --shape 3,224,224 -o resnet.ikm -d vulkan:0
```

### idrak onnx export

**Purpose:** Exports a model package (.ikm) or a network JSON to ONNX.

```text
idrak onnx export MODEL.ikm|network.json [-o OUT.onnx] [--shape D,D,...] [--force]
```

**What it does**

MODEL is a model package (its architecture and weights), or the network builder's JSON (as `idrak suggest` writes it), which is exported with freshly initialized weights.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL.ikm\|network.json` | required | a model package (architecture and weights) or the network builder's JSON (exported with freshly initialized weights) |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` | MODEL.onnx next to the model | the .onnx file to write (default MODEL.onnx next to the model) |
| `--shape` | `D,...` | from the package or the network | one input sample's shape without the batch (default: from the package or the network) |
| `-f`, `--force` | flag |  | overwrite the file |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- `--out`: the .onnx file to write (default MODEL.onnx next to the model)
- MODEL is a model package (its architecture and weights), or the network builder's JSON (as `idrak suggest` writes it), which is exported with freshly initialized weights.
- Options: `-o`, `--out` FILE the .onnx file to write (default MODEL.onnx next to the model) `--shape` D,... one input sample's shape without the batch (default: from the package or the network) `-f`, `--force` overwrite the file Examples:

**Examples**

```text
idrak onnx export houses.ikm
idrak onnx export ./run/network.json -o network.onnx
```

### idrak onnx check

**Purpose:** Checks an ONNX model: Idrak's import against a round trip and against ONNX Runtime.

```text
idrak onnx check FILE.onnx [--shape D,D,...] [--batch N] [--tolerance X] [--expected FILE]
```

**What it does**

Imports the model on the chosen device, runs N random samples (token ids for a model that starts with an embedding) and compares Idrak's outputs with: Exits with 1 when a difference is larger than the tolerance.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `FILE.onnx` | required | the ONNX model to import and compare |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--expected` | `-` |  | the outputs another framework computed, from FILE.onnx.expected.json next to the model or  FILE (`{"inputs": [[...], ...], "outputs": [[...], ...], "inputShape": [...]}`, as tools/pytorch writes it). |
| `--shape` | `D,...` |  | one input sample's shape without the batch, when the file leaves it dynamic |
| `--batch` | `N` | 4 | samples to run (default 4) |
| `--tolerance` | `X` | 1e-4 | largest allowed difference (default 1e-4) |

The [common options](#common-options) apply as well.

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- - the outputs another framework computed, from FILE.onnx.expected.json next to the model or `--expected` FILE (`{"inputs": [[...], ...], "outputs": [[...], ...], "inputShape": [...]}`, as tools/pytorch writes it).

**Examples**

```text
idrak onnx check model.onnx
idrak onnx check model.onnx -d vulkan:0 --tolerance 1e-3
idrak onnx check model.onnx -P ./Idrak.Onnx.Runtime.dll
```

### idrak vlm check

**Purpose:** Compares a vision-language model with a transformers reference: pixels, features, logits, tokens.

```text
idrak vlm check MODEL --reference DIR [options]
```

**What it does**

DIR is the folder tools/vlm/compare\_real.py writes (manifest.json and .npy arrays: the prompt's ids, the pixels, the vision output, the projected features, transformers' greedy tokens with the top 5 logits of every step, and the top 5 of one teacher-forced pass). The model loads on the device with the chosen weights; the image named in the manifest (or `--image`) is read as `idrak run` reads it, grey when the reference was, through the image transforms the reference was made with (compare\_real.py `--image-transform`, kept as "image\_transforms"). Reported:

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `MODEL` | required | the vision-language model; `--reference` names the folder of reference arrays |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--reference` | `DIR` |  | the folder compare\_real.py wrote (required) |
| `--image` | `FILE` | the manifest's "image", relative to DIR when not absolute | the image (default: the manifest's "image", relative to DIR when not absolute) |
| `--steps` | `N` | all the reference has | compare the first N answer tokens (default: all the reference has) |
| `--tie` | `X` | 0.5 | a margin below X is a near-tie (default 0.5) |
| `--show` | `N` | 10 | disagreements printed in full (default 10) |
| `--vision-option` | `K=V` |  | a vision family option over the reference's (compare\_real.py records the processor options it used, such as `--pan-and-scan`, as "vision\_options"; repeatable) |
| `--image-transform` | `P` |  | the image transforms instead of the reference's (the same syntax as run's) |
| `-k`, `--kv` | `FORMAT` | `IDRAK_KV_CACHE_TYPE`, else auto: the run's element type | the KV cache format (default: `IDRAK_KV_CACHE_TYPE`, else auto: the run's element type) |
| `--context` | `N` | 4096, at most the model's | the context window in tokens (default 4096, at most the model's) |
| `--adapter` | `DIR` |  | merge a LoRA adapter into the weights as they are read |

The [common options](#common-options) apply as well.

**Environment variables**

102 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Model and data sources: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `OLLAMA_MODELS`, `IDRAK_TEMPLATE_MAX_STEPS`, `IDRAK_TEMPLATE_MAX_OUTPUT`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- .NET: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

**Outputs and files**

- DIR is the folder tools/vlm/compare\_real.py writes (manifest.json and .npy arrays: the prompt's ids, the pixels, the vision output, the projected features, transformers' greedy tokens with the top 5 logits of every step, and the top 5 of one teacher-forced pass).

**Examples**

```text
python tools/vlm/compare_real.py ./gemma-ocr scan.jpg --grayscale --prompt-file prompt.txt --out ref
python tools/vlm/compare_real.py ./gemma-ocr scan.jpg --image-transform grayscale,max_width=1024,contrast=1.5 --out rc
idrak vlm check ./gemma-ocr --reference ref -d cuda:0
idrak vlm check ./gemma-ocr --reference ref -d cpu -j -O report.json
```

### idrak kernels

**Purpose:** Which kernel each operation runs on a device: its own, composed, host fallback or none.

```text
idrak kernels [-d DEVICE] [--source KIND]
```

**What it does**

```text
Lists every operation of the device contract with the kernel it runs on the device (the default device without -d):
  device      the device's own kernel
  composed    other operations on the same device
  host        the host fallback: the operands are copied to system memory and the CPU runs it
  none        no kernel: the caller takes another path (unfused products, say)
The third column says what runs where a device has no kernel of its own.
A device whose kernels load on first need (HIP's GCN kernels, Vulkan's) says whether they loaded, or why not:
then its device rows take the host fallback (IDRAK_HIP_KERNELS=0, IDRAK_VULKAN_KERNELS=0 turn them off).
```

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--source` | `KIND` |  | only the operations whose kernel is KIND (device, composed, host or none) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|

Also named in its help: `IDRAK_HIP_KERNELS`, `IDRAK_VULKAN_KERNELS`.

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak kernels
idrak kernels -d vulkan:0 --source host
idrak kernels -d cuda:0 -j
idrak kernels -d hip:0 --source device
```

### idrak kernels dump

**Purpose:** Writes the generated CUDA, Vulkan or HIP device kernels (PTX, SPIR-V, GCN) for debugging.

```text
idrak kernels dump [ptx|spirv|gcn] [-o DIR] [--target TARGET]
```

**What it does**

```text
Writes the generated kernels to DIR (default ./kernels); without a kind, all three:
  ptx     the CUDA kernels: idrak.ptx (the default kernel shapes)
  spirv   the Vulkan kernels: spirv/NAME.spv and spirv/kernels.txt (bindings, push constants); the
          cooperative-matrix lanes in a common shape (a device builds them in the shape it reports)
  gcn     HIP's kernels: gcn/virtual/NAME.s as written (virtual registers) and gcn/TARGET/NAME.s as Idrak's
          assembler prints them for TARGET (physical registers, waits and wait states; llvm-mc reads it)
```

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `ptx\|spirv\|gcn` | optional | which kernels to write: CUDA's PTX, Vulkan's SPIR-V or HIP's GCN; without it all three |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `DIR` | ./kernels | the folder to write to (default ./kernels) |
| `--target` | `TARGET` | hip:0's, else the first processor a family handles | gcn: the GCN target to print for, as a device reports it (default: hip:0's, else the first processor a family handles) |

The [common options](#common-options) apply as well.

**Environment variables**

Only those every command reads (see [Environment variables](#environment-variables)).

**Outputs and files**

- `--out`: the folder to write to (default ./kernels)

**Examples**

```text
idrak kernels dump
idrak kernels dump spirv -o /tmp/spv && spirv-val /tmp/spv/spirv/add.spv
idrak kernels dump gcn -o test-output/kernels
```

### idrak trace

**Purpose:** Runs an idrak command with telemetry shown live or written to JSON Lines, or samples its stacks (`--stacks`).

```text
idrak trace [-o FILE.jsonl] [--levels LIST] [--sync] [--] COMMAND [arguments] [options]
idrak trace --stacks [-o FILE.nettrace] [report options] [--] COMMAND [arguments] [options]
idrak trace --read FILE.nettrace [report options]
```

**What it does**

Runs COMMAND (any idrak command) with Idrak's telemetry subscribed: training epochs and batches, every layer's forward pass, inference calls, tool calls and engine events, printed as they happen (to the error output with `--json`), or written to FILE.jsonl with `--out.` Put '--' before COMMAND when it has options of its own; the common options given before it (`--device`, `--json`, `--quiet`, `--verbose`, `--config`, `--cache`) are passed on to it.

Stacks (`--stacks`): where every thread's time went, from the .NET runtime's own sampling of COMMAND (run as a child process): the time running .NET code, outside it (native calls such as a CUDA, Vulkan or HIP device driver's, and the runtime itself), spinning, stopped by the runtime (garbage collections) and waiting (locks, events, idle thread pools); the methods by their own time and by their total time (with what they call); the allocations by type and the code that made them. The trace (.nettrace) and its stacks for a viewer (.speedscope.json, https://www.speedscope.app) are written under test-output/trace (or `-o` FILE.nettrace); `--read` reports it again with other options, without running again.

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `COMMAND [arguments]` | required | the idrak command to run with the telemetry subscribed (put -- before it when it has options of its own); not used with `--read` |

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `-o`, `--out` | `FILE` |  | write the events as JSON Lines to FILE instead of printing them |
| `--levels` | `LIST` | all but operations and gradients | what to trace, separated by commas: training, batches, gradients, layers, operations (every tensor operation and kernel, very verbose), inference, tools, engine, devices (CUDA, Vulkan or HIP device failures and operations retried on the CPU), network (a cluster's transfers, collectives, ranks and faults), mcp (MCP sessions, requests, tool calls, refusals, cancellations sent), all (default: all but operations and gradients) |
| `--sync` | flag |  | synchronize the device before each timing (true CUDA, Vulkan or HIP device times, slower) |
| `--stacks` | flag |  | sample the stacks of COMMAND (instead of the telemetry) |
| `--read` | `FILE` |  | report a trace made before (no COMMAND) |
| `--focus` | `TEXT` |  | a method (any part of its name, any case): its callers, its callees and the time inside it |
| `--from`, `--to` | `S,` |  | S only the moments between S and S seconds after the run's start (the timeline shows the phases) |
| `--timeline` | flag | 20 | the run in slices: threads busy and stopped, the method running most  (`--slices` N, default 20) |
| `--by-thread` | flag |  | each thread: busy time, its kinds of time, the method it ran most |
| `--compare` | `FILE` |  | against an earlier trace: each kind of time and the methods whose own time changed most |
| `--waits` | flag | busy time only | count waiting and stopped time in the method tables too (by default busy time only) |
| `--all-frames` | flag |  | list the .NET libraries' methods in the total-time table too |
| `--top` | `N` | 15 | rows a table shows (default 15) |
| `--slices` | `N` |  | as the help puts it: `--timeline` the run in slices: threads busy and stopped, the method running most (`--slices` N, default 20) |

The [common options](#common-options) apply as well.

**Environment variables**

94 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`
- Set for the coding tools' commands: `DOTNET_EnableEventPipe`, `DOTNET_EventPipeOutputPath`, `DOTNET_EventPipeConfig`, `DOTNET_EventPipeOutputStreaming`

**Outputs and files**

- `--out`: write the events as JSON Lines to FILE instead of printing them
- Runs COMMAND (any idrak command) with Idrak's telemetry subscribed: training epochs and batches, every layer's forward pass, inference calls, tool calls and engine events, printed as they happen (to the error output with `--json`), or written to FILE.jsonl with `--out.`
- The trace (.nettrace) and its stacks for a viewer (.speedscope.json, https://www.speedscope.app) are written under test-output/trace (or `-o` FILE.nettrace);

**Examples**

```text
idrak trace -- onnx check model.onnx -d vulkan:0
idrak trace -o train.jsonl --levels training,batches -- train network.json --data houses.csv
idrak trace --levels operations --sync -- bench --kernels matmul
idrak trace --stacks -- bench Qwen/Qwen3-0.6B -w q4_0 -d cpu --prompt-tokens 128 --tokens 32
idrak trace --read test-output/trace/bench-20261115-120000.nettrace --timeline --focus Linear --from 4
idrak trace --stacks -o test-output/trace/after.nettrace --compare test-output/trace/before.nettrace -- bench Qwen/Qwen3-0.6B -d cpu
```

### idrak demo

**Purpose:** Trains a small built-in sample in seconds on the device, with the speed.

```text
idrak demo xor|spirals|shapes|gpt [options]
```

**What it does**

```text
  xor      a 2-8-1 network learns XOR (full batch, 600 steps)
  spirals  an MLP separates three interleaved spirals (600 points, 40 epochs)
  shapes   a small CNN tells circles, squares, triangles and crosses apart (16 x 16 images, 4 epochs)
  gpt      a one-layer character GPT learns a sentence and writes it back (200 steps)
```

Exits with 1 when the demo does not reach its usual result (a sign something is wrong on this device).

**Arguments**

| Argument | Required | Meaning |
|---|---|---|
| `xor\|spirals\|shapes\|gpt` | required | the built-in network to train |

**Options**

Only the [common options](#common-options).

**Environment variables**

90 variables from the [environment table](#environment-variables) affect this command, by group:

- Devices and backends: `IDRAK_DISABLE_CUDA`, `IDRAK_DISABLE_VULKAN`, `IDRAK_DISABLE_HIP`, `IDRAK_HIP_WAIT`, `IDRAK_CUDA_DEBUG`, `IDRAK_CUDA_HIDE`, `IDRAK_ATTENTION_PATH`, `IDRAK_WINDOW_KERNELS`, `IDRAK_WEIGHT_PLACEMENT`, `IDRAK_WEIGHT_STAGING`, `IDRAK_WEIGHT_PROMPT_ROWS`, `IDRAK_DEVICE_LAYERS`, `IDRAK_VIEWS`, `IDRAK_WEIGHT_GROW`, `IDRAK_LAZY_LOAD`, `IDRAK_MOE_EXPERTS`, `IDRAK_MOE_DEVICE_EXPERTS_MB`, `IDRAK_MOE_COLD`, `IDRAK_MOE_ROUTING`, `IDRAK_POWER_SOURCE`, `IDRAK_DEVICE_PROOF`, `IDRAK_REFUSED_KERNELS`, `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE`, `PROCESSOR_IDENTIFIER`
- Vulkan: `IDRAK_VULKAN_REFUSE_KERNELS`, `IDRAK_VULKAN_KERNELS`, `IDRAK_VULKAN_HIDE`, `IDRAK_VULKAN_WIDTH`, `IDRAK_VULKAN_WIDTH_PROBE`, `IDRAK_VULKAN_HANDOFF_CHECK`, `IDRAK_VULKAN_STORAGE`, `IDRAK_VULKAN_MEMORY_BUDGET`, `IDRAK_VULKAN_STAGING`, `IDRAK_VULKAN_STAGING_BYTES`, `IDRAK_VULKAN_PAGE_BYTES`, `IDRAK_VULKAN_MAX_STORAGE_BYTES`, `IDRAK_VULKAN_MAX_ALLOCATIONS`, `IDRAK_VULKAN_PIPELINE_CACHE`, `IDRAK_VULKAN_PIPELINE_CACHE_MB`, `IDRAK_VULKAN_BATCH_COMMANDS`, `IDRAK_VULKAN_IN_FLIGHT`, `IDRAK_VULKAN_BARRIERS`, `IDRAK_VULKAN_BARRIER_KERNELS`, `IDRAK_VULKAN_KERNEL_LOG`, `IDRAK_VULKAN_CHECK_NAN`, `IDRAK_VULKAN_PROFILE`, `IDRAK_VULKAN_PROFILE_COMMANDS`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_INSTANCE_LAYERS`
- Tuning and caches: `IDRAK_AUTOTUNE`, `IDRAK_TUNING_CACHE`, `IDRAK_TUNE_NEIGHBOUR_OCTAVES`, `IDRAK_TUNE_BUDGET_MS`, `IDRAK_CPU_HIDE`, `IDRAK_TUNE_LOG`, `IDRAK_TUNE_BUSY`, `IDRAK_VULKAN_TUNE_OPS`, `IDRAK_VULKAN_TUNING_CACHE`, `IDRAK_HIP_KERNEL_CACHE`
- Memory: `IDRAK_OFFLOAD`, `IDRAK_KV_CACHE_TYPE`, `IDRAK_KV_GROW`, `IDRAK_GPU_MEMORY_LIMIT_MB`, `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB`, `IDRAK_GPU_MEMORY_RESERVE_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB`, `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`, `IDRAK_WORKSPACE_SHARE`, `IDRAK_TRACK_STORAGES`, `IDRAK_GPU_CHUNK_MB`, `IDRAK_GPU_STACK_BYTES`, `IDRAK_LOOKUP_TABLES`, `IDRAK_OOM_POLICY`
- CPU: `IDRAK_CPU_PARALLEL_ELEMENTS`, `IDRAK_CPU_VECTORS`, `IDRAK_MEMORY_REFRESH_MS`
- HIP: `IDRAK_HIP_RUNTIME`, `IDRAK_HIP_CODE_OBJECT`, `IDRAK_HIP_ARGUMENT_BYTES`, `IDRAK_HIP_HIDE`, `IDRAK_HIP_HOST_MEMORY`, `IDRAK_HIP_KERNELS`, `IDRAK_HIP_POINTWISE_BLOCKS`, `IDRAK_HIP_ATTENTION_SPLIT`, `IDRAK_HIP_ATTENTION_ROWS`, `IDRAK_HIP_GRAPHS`, `IDRAK_HIP_FINISH`, `ROCM_PATH`
- Audio: `IDRAK_FLAC_VERIFY_MD5`

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak demo xor
idrak demo shapes -d vulkan:0
idrak demo gpt -d cuda:0 -j
```

### idrak shell

**Purpose:** An interactive prompt for idrak commands, with history and completion.

```text
idrak shell [--history FILE]
```

**Needs from its host:** CommandNeeds . ConsoleInput

**What it does**

Type commands without 'idrak' (e.g. 'devices', 'demo xor `-d` vulkan:0'). Tab completes command names and options; the arrows recall earlier lines. Inside the shell: 'history' lists the lines, '!N' runs line N again, 'exit' or 'quit' (or end of input) leaves. The common options given to shell (`--device`, `--config`, `--cache`, `--verbose`, `--quiet`) apply to every command typed.

**Arguments**

None.

**Options**

| Option | Value | Default | What it does |
|---|---|---|---|
| `--history` | `FILE` | ~/.idrak/history | where the history is kept (default ~/.idrak/history; 'none' keeps none) |

The [common options](#common-options) apply as well.

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `HOME` | the user's home folder | The folder ~ stands for (the config file, the shell's history); an app with none sets its own |

**Outputs and files**

- Prints its result on the standard output (`-j`/`--json` for JSON, `--format` for csv or md tables, `-O` to write it to a file).

**Examples**

```text
idrak shell
idrak shell -d vulkan:0
```

## Environment variables

The tool's table of every environment variable the libraries and the tool read (`EnvironmentVariables.All`, 438 variables), the one `idrak env` and `idrak help env` print. A command's option wins over its variable where both exist. Tokens and keys are listed by name only; the tool shows them as set or not set, never their values.

Command sets used in the table below:

| Set | Commands |
|---|---|
| OnDevice | `doctor`, `devices`, `version`, `report`, `init`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `agent`, `serve`, `ui`, `memory`, `merge`, `convert`, `bench`, `eval`, `score`, `profile`, `check`, `tuning show`, `tune`, `train`, `resume`, `predict`, `distill`, `create`, `pretrain`, `suggest`, `explain`, `rag index`, `rag ask`, `rag search`, `rag eval`, `test`, `trace`, `demo`, `onnx import`, `onnx export`, `onnx check`, `vlm check`, `transcribe`, `speak`, `voice add`, `data mel` |
| Models | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add` |
| VoiceStore | `speak`, `voice add`, `voice list`, `voice show`, `voice remove`, `voice export`, `voice import` |
| Caches | `doctor`, `devices`, `version`, `report`, `init`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `agent`, `serve`, `ui`, `memory`, `merge`, `convert`, `bench`, `eval`, `score`, `profile`, `check`, `tuning show`, `tune`, `train`, `resume`, `predict`, `distill`, `create`, `pretrain`, `suggest`, `explain`, `rag index`, `rag ask`, `rag search`, `rag eval`, `test`, `trace`, `demo`, `onnx import`, `onnx export`, `onnx check`, `vlm check`, `transcribe`, `speak`, `voice add`, `data mel`, `cache info`, `cache clear` |
| Clients | `ping`, `api`, `server ps`, `server stop`, `server load`, `server unload` |
| Network | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add`, `data`, `data mix`, `tune`, `ping`, `api`, `server ps`, `server stop`, `server load`, `server unload`, `update`, `doctor` |
| Tokenizing | `tokenize`, `data tokens`, `chat`, `run`, `serve`, `create`, `pretrain`, `train` |
| ClusterRun | `cluster sim`, `cluster start`, `cluster bench`, `cluster ui`, `cluster replay`, `cluster calibrate`, `cluster inspect`, `pretrain`, `train`, `tune`, `resume`, `distill`, `reinforce`, `profile`, `tuning show`, `test` |

### Devices and backends

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_DISABLE_CUDA` | not set | 1 or true: CUDA devices are not looked for (the backend reports itself disabled) | OnDevice |
| `IDRAK_DISABLE_VULKAN` | not set | 1 or true: Vulkan devices are not looked for | OnDevice |
| `IDRAK_DISABLE_HIP` | not set | 1 or true: HIP devices are not looked for | OnDevice |
| `IDRAK_HIP_WAIT` | poll | block: waits for a HIP CUDA, Vulkan or HIP device use the runtime's blocking synchronize (which may sleep in timer steps) instead of polling | OnDevice |
| `IDRAK_CUDA_DEBUG` | not set | 1: synchronize after every CUDA kernel and name the one that failed (slow) | OnDevice |
| `IDRAK_CUDA_HIDE` | none | Runs a CUDA device as a lower card or an older driver would (comma-separated; to prove those paths on a newer one): compute=7.5 (a lower compute capability), ptx=7.8 (a lower PTX ISA than the driver takes), plain (only the plain texts, as written: every module's fallback runs), and features the kernels do not use: pdl, cp.async, ldmatrix, mma.int8, mma.bf16, mma.f16, mma.fp8, mma.fp4, mma (every kind), optin (shared memory past a block's static limit), graphs, target.a and target.f (the architecture-specific targets sm\_NNa and sm\_NNf: the instructions only they have), pragma (PTX 9.3's mma\_throughput pragma in the tensor-core kernels), writers (the norm and the gated activation writing x's digits for the products after it: each product, or a group of products of one x once, rounds x itself); and the tuner's ways with a fallback: loop.first (the token loop's lane runs the loop from a recording's first chunk, made before it, not after that chunk run a launch a step), retime.alone (every tie set used at a point of the pass takes its sample there, not only the first, each sample one use rather than the set's every place in the pass), retime.replay (a decoding step's tie keeps its replay's winner, not re-timed in the real decoding step's chunks), retime.passes (a prompt's tie re-timed by its uses' segments in the pass, not over whole prompt passes), group.each (a prompt's group whose lanes share no rounding of x is refused and each product's lane asked again), sizes.whole (a rows product's size place whose measurement tied keeps its own head to head's winner, not re-timed with the sizes after it), sizes.each (every few row count measures a rows product's first two size places for itself, not shared by the counts that run one kernel: 3 rows with 4, 5 to 7 with 8), sizes.joint (a rows product's lanes a row and warps a block measured together, every pair, not the lanes at the middle of the warps offered and then the warps at those lanes) | OnDevice |
| `IDRAK_STFT_PATH` | auto (the host on the CPU, composed device operations elsewhere) | host or composed: how the short-time Fourier transform of audio features is computed, over the options' auto | `transcribe`, `data mel` |
| `IDRAK_ATTENTION_PATH` | measured | spans or composed: attention that can run either way (a bidirectional pass, ranges with a dense mask) through the key-range kernel or through the full scores, instead of the faster as measured on the device (composed only where the device's free memory holds the scores) | OnDevice |
| `IDRAK_WINDOW_KERNELS` | on | 0 or false: sliding-window and soft-capped attention through basic operations over the whole cache instead of the attention kernels (to compare or isolate them) | OnDevice |
| `IDRAK_WEIGHT_PLACEMENT` | auto (stream while `IDRAK_OFFLOAD`=1) | Where a decoder's layers go on a CUDA, Vulkan or HIP device (WeightPlacements): device (all there; a model that does not fit fails), split (the first layers there as its free memory allows, the rest computed by the CPU from system memory), stream (all there, what does not fit kept in system memory, staged each pass or read in place: `IDRAK_WEIGHT_STAGING`) or auto (the device when it fits, else split or stream by the bus, the device's readings and the CPU's measured at load) | OnDevice |
| `IDRAK_WEIGHT_STAGING` | measured | How a streaming placement reads the layers it keeps in system memory: on (staged on the device before each layer computes), off (read in place where they live by every pass) or auto (whichever the device's readings measure faster at load, for a decoding step and for a prompt's pass of `IDRAK_WEIGHT_PROMPT_ROWS` rows apart: a layer's bytes over the bus and the device's reading against the device's reading in place) | OnDevice |
| `IDRAK_WEIGHT_PROMPT_ROWS` | 256 | The rows of a prompt's pass a streaming placement measures its readings at (in device memory and in place), deciding whether a pass longer than a decoding step's reads the layers kept in system memory in place; 0: none measured, such a pass staged | OnDevice |
| `IDRAK_DEVICE_LAYERS` | auto | The decoder layers a split keeps on the CUDA, Vulkan or HIP device: a count, or auto (as its measured free memory allows); `--device-layers` on run, serve, ui and tune wins | OnDevice |
| `IDRAK_VIEWS` | on | 0, false, off or no: permutes, transposes, narrows, selects and expands copy their input instead of returning views that share its storage (TensorViews.Enabled; the same results, to check against) | OnDevice |
| `IDRAK_WEIGHT_GROW` | on | 0, false, off or no: a split or auto placement keeps its layers where the load put them instead of moving them between the CUDA, Vulkan or HIP device and the CPU at step boundaries as the CUDA, Vulkan or HIP device's free memory changes | OnDevice |
| `IDRAK_LAZY_LOAD` | off | 1, true, on or yes: each decoder layer is read and built on its first use, so a model of any size starts at once (the checkpoint stays open while the model is loaded) | OnDevice |
| `IDRAK_MOE_EXPERTS` | auto | Where a mixture-of-experts model's experts live (ExpertPlacements): resident (every expert on the CUDA, Vulkan or HIP device), offload (the most used of each layer in a CUDA, Vulkan or HIP device cache, learned from the routing's counts, the rest in system memory, copied in when the router picks them) or auto (resident when the model fits the CUDA, Vulkan or HIP device's measured free memory, else offload); `--moe-experts` on run, serve and tune wins; with `IDRAK_LAZY_LOAD`=1 each expert is read the first time it is picked | OnDevice |
| `IDRAK_MOE_DEVICE_EXPERTS_MB` | as the free memory allows | The megabytes of experts an offloading expert placement keeps on the CUDA, Vulkan or HIP device (at least one expert a layer), instead of sizing the cache from the CUDA, Vulkan or HIP device's measured free memory | OnDevice |
| `IDRAK_MOE_COLD` | copy | What an offloaded expert the router picks does when it is not on the CUDA, Vulkan or HIP device: copy (copied in, the least used resident one going back first) or cpu (its rows computed by the CPU from system memory, as llama.cpp's `--cpu-moe`; copied in once it is picked more often than a resident one) | OnDevice |
| `IDRAK_MOE_ROUTING` | device where it can | host: mixture-of-experts blocks read their routing back to the host and compute it there, then run the experts through the device's expert operations where it has them (else each expert's own layers), instead of routing where the tensors are (MixtureOfExperts.RoutesOnDevice; the same results bit for bit, to compare or isolate them; a step routed on the host is not recorded) | OnDevice |
| `IDRAK_POWER_SOURCE` | as the system reports | ac or battery: the power source tuning choices are measured and kept under | OnDevice |
| `IDRAK_DEVICE_PROOF` | open | How a device proves itself when it is opened (DeviceProof): open (a few seeded cases of its operations against the CPU's results, recorded under the cache folder's tuning/proof so a warm start reads the record), full (every case, odd shapes and timings), off (no proof) or throw (as open, and a case that differs stops the device instead of sending its operation to the host); `idrak devices` `--prove` runs the full proof on demand | OnDevice |
| `IDRAK_REFUSED_KERNELS` | fall back | throw: a kernel the driver refuses reaches the caller instead of falling back (to find the fault) | OnDevice |
| `IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE` | on | 0 or false: an integrated CUDA, Vulkan or HIP device whose system memory is larger than its own is not listed a second time (after every device, as "NAME, system memory") with its tensors there | OnDevice |
| `PROCESSOR_IDENTIFIER` | as the system sets it | The processor's name on Windows (device listings, tuning keys) | OnDevice |

### Vulkan

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_VULKAN_REFUSE_KERNELS` | none | Kernels the Vulkan backend treats as refused by the driver (tests and diagnostics): names, or name:sized for the subgroup-size request only | OnDevice |
| `IDRAK_VULKAN_KERNELS` | on | 0 or false: every operation through the host fallback (to compare or isolate a kernel) | OnDevice |
| `IDRAK_VULKAN_HIDE` | none | Runs a Vulkan device as a lower device or an older driver would (comma-separated; to prove those paths on this one): api=1.1 or api=1.2 (a lower Vulkan version: features core above it only where their extension is listed), plain (Vulkan 1.1 with no optional feature: the floor every type runs on), and features the kernels do not use: 8bit, 16bit (storage access), int8, int16, int64, float16, float64 (arithmetic), dot (integer dot products), bf16, float8, coop.f16, coop.s8, coop.bf16, coop.fp8, coop2, coop (every cooperative-matrix kind), subgroups (reductions through workgroup memory alone), sizecontrol (no per-kernel subgroup size), rte16, infnan (no SignedZeroInfNanPreserve: the driver may assume every float is finite), timestamps, push (descriptor sets, never pushed), graphs (no recorded graphs: steps run directly), layout (explicit workgroup layout), memorymodel (no Vulkan memory model: no pass whose workgroups hand each other their writes), blocks (no block lane of decoding attention), floatrows (no few-rows lane of the float32 product), stagedterms (no staged term lane of the 16-bit float prompts), parts (a pass's batch submitted whole, not in parts as it is recorded), coop2staged (no staged cooperative\_matrix2 lane of the float32 product), coop2half (no cooperative\_matrix2 float16 lane of the quantized prompt products), coop2piped (no cooperative\_matrix2 lanes of the quantized prompt products staged ahead); and the tuner's ways with a fallback: retime.alone (every tie set used at a point of the pass takes its sample there, not only the first, each sample one use rather than the set's every place in the pass), retime.replay (a decoding step's tie keeps its replay's winner, not re-timed in the real decoding step's chunks), retime.passes (a prompt's tie re-timed by its uses' segments in the pass, not over whole prompt passes), tune.parts (a measurement runs every candidate whole, not leaving the clearly slower ones out on parts first: of a product's rows, of a row kernel's columns, of the rows each expert takes), tune.screen (a replayed measurement leaves the clearly slower candidates out only where they would outlast the tuning budget, not always), tune.settle (a measurement right after another warms the device up as long as one after a pause), tune.prebuild (a measurement's candidates build their pipelines one after another in their first runs, not side by side before them) | OnDevice |
| `IDRAK_VULKAN_WIDTH` | measured | Forces the kernels' workgroup width (a power of two within the device's limits; diagnostics only) | OnDevice |
| `IDRAK_VULKAN_WIDTH_PROBE` | on | 0: keep the formula's width without measuring | OnDevice |
| `IDRAK_VULKAN_HANDOFF_CHECK` | on | 0, false, off or no: the kernels whose workgroups hand each other their writes (the fused residual and norm pass, decoding attention's block lane) are offered without the check a device runs once per driver when it opens (they against the composition, bit for bit; a device that fails it composes them, its telemetry says why); `IDRAK_VULKAN_HIDE`=memorymodel takes them away | OnDevice |
| `IDRAK_VULKAN_STORAGE` | measured | staging, mapped-device, mapped-cached or mapped-uncached: the memory tensors are kept in | OnDevice |
| `IDRAK_VULKAN_MEMORY_BUDGET` | on where reported | 0 or false: the driver's memory budget (VK\_EXT\_memory\_budget) is not read; the memory available is the heap less what is in use and the reserve | OnDevice |
| `IDRAK_VULKAN_STAGING` | not set | 1 or true: copies go through staging buffers everywhere | OnDevice |
| `IDRAK_VULKAN_STAGING_BYTES` | from the heap | The staging buffer's size in bytes (tests) | OnDevice |
| `IDRAK_VULKAN_PAGE_BYTES` | from the heap | The size of the memory pages storages are carved from, in bytes (tests) | OnDevice |
| `IDRAK_VULKAN_MAX_STORAGE_BYTES` | maxStorageBufferRange | Lowers the largest storage binding, to reach the windowed paths on any device (tests) | OnDevice |
| `IDRAK_VULKAN_MAX_ALLOCATIONS` | the driver's cap | Lowers the memory allocation count cap (to reproduce a low cap on any device) | OnDevice |
| `IDRAK_VULKAN_PIPELINE_CACHE` | on | 0, false, off or no: no pipeline cache file is kept (the driver's own cache alone); on: the device's compiled pipelines kept beside the Vulkan tuning cache (vulkan-pipelines-DEVICE.bin), read at start where it is this device's and driver's | OnDevice |
| `IDRAK_VULKAN_PIPELINE_CACHE_MB` | 1024 | The most MiB a Vulkan pipeline cache file holds: past it, the file is deleted and the next process keeps only its own pipelines | OnDevice |
| `IDRAK_VULKAN_BATCH_COMMANDS` | measured | Commands recorded per submitted batch | OnDevice |
| `IDRAK_VULKAN_IN_FLIGHT` | measured | Batches in flight at once | OnDevice |
| `IDRAK_VULKAN_BARRIERS` | where storages are shared | all: a barrier before every command (diagnostics: results that change with it point to a missed dependency) | OnDevice |
| `IDRAK_VULKAN_BARRIER_KERNELS` | none | Kernel names (comma-separated; copy and fill for copies and fills): a barrier before each of their commands (diagnostics) | OnDevice |
| `IDRAK_VULKAN_KERNEL_LOG` | none | A file the names of the Vulkan commands recorded are appended to, once each (diagnostics) | OnDevice |
| `IDRAK_VULKAN_CHECK_NAN` | not set | 1: read back what every Vulkan kernel writes and report the first that writes NaN or +inf, naming it (slow; records no graphs; diagnostics) | OnDevice |
| `IDRAK_VULKAN_PROFILE` | none | A file the Vulkan queue's trace is appended to: each command recorded, each batch submitted (its device time on two timestamps, the host's wait for it), each graph recorded or replayed, each pipeline built (its kernel, the build's time, the calls that asked for it), each read and write of device memory by the host (diagnostics) | OnDevice |
| `IDRAK_VULKAN_PROFILE_COMMANDS` | not set | 1 with `IDRAK_VULKAN_PROFILE`: each Vulkan command also timed alone on the device (a barrier and timestamps around it; records no graphs; diagnostics) | OnDevice |
| `VK_ICD_FILENAMES` | the loader's search | The Vulkan loader: which driver (ICD) files to use (needed for Turnip on a phone) | `doctor`, `devices`, `version`, `report`, `init`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `agent`, `serve`, `ui`, `memory`, `merge`, `convert`, `bench`, `eval`, `score`, `profile`, `check`, `tuning show`, `tune`, `train`, `resume`, `predict`, `distill`, `create`, `pretrain`, `suggest`, `explain`, `rag index`, `rag ask`, `rag search`, `rag eval`, `test`, `trace`, `demo`, `onnx import`, `onnx export`, `onnx check`, `vlm check`, `transcribe`, `speak`, `voice add`, `data mel`, `setup android` |
| `VK_DRIVER_FILES` | the loader's search | The Vulkan loader: the newer name of `VK_ICD_FILENAMES` | `doctor`, `devices`, `version`, `report`, `init`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `agent`, `serve`, `ui`, `memory`, `merge`, `convert`, `bench`, `eval`, `score`, `profile`, `check`, `tuning show`, `tune`, `train`, `resume`, `predict`, `distill`, `create`, `pretrain`, `suggest`, `explain`, `rag index`, `rag ask`, `rag search`, `rag eval`, `test`, `trace`, `demo`, `onnx import`, `onnx export`, `onnx check`, `vlm check`, `transcribe`, `speak`, `voice add`, `data mel`, `setup android` |
| `VK_INSTANCE_LAYERS` | none | The Vulkan loader: layers to enable (e.g. validation), read by the loader itself | OnDevice |

### Tuning and caches

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_CACHE` | ~/.cache/idrak | The cache folder: downloaded models, tuning choices, compiled kernels (`--cache` wins for the tool; an app sets ComputeResources.CacheFolder) | every command |
| `IDRAK_AUTOTUNE` | 1 (measure) | 0, false, off or no (every backend alike): the formulas only, no measuring of kernel choices on the device | OnDevice |
| `IDRAK_TUNING_CACHE` | on, under the cache folder | 0, false, off or no: measured choices are not kept (CPU, CUDA, HIP, Vulkan and the cluster's); a path: the CUDA and HIP choices' folder, with Vulkan's file vulkan-tuning.tsv (unless `IDRAK_VULKAN_TUNING_CACHE` names one). Processes saving at once both keep their choices (a lock beside each file) | Caches |
| `IDRAK_TUNE_NEIGHBOUR_OCTAVES` | 1 | How far a measured kernel choice reaches, in octaves of the work that follows the data (a convolution's, product's or attention's batch and lengths): a size class none measured takes the nearest measured class's choice within it instead of measuring (ComputeResources.TuningNeighbourOctaves); 0: every class measured | OnDevice |
| `IDRAK_TUNE_BUDGET_MS` | 500 | How long the first use of a shape may stall while its kernel choices are measured, in milliseconds: each candidate runs once, and where every candidate's full rounds would outlast it, only those clearly slower than the quickest single run are left out; the rest are always measured in full (ComputeResources.TuningBudget; Vulkan and HIP) | OnDevice |
| `IDRAK_CPU_HIDE` | none | The CPU tuner's ways with a fallback, taken away (comma-separated): retime.pass (a measured choice's tie keeps its head to head's winner, not re-timed again inside the real pass), tune.quiet (every measurement waits for the runtime's quiet, also where its candidates' code settled before), rows.stream (a few rows of x by a B transposed, MatMul's transposeB, by the tiles, not the rows' own kernel: the same bits), tune.cold (a stored weight's product candidates timed on the weight itself, warm in the cache, not on its copies rotated past the caches while the CPU holds more than they do), retime.group (each choice of a grouped or gate/up pass a point of its own in the pass, not one point for the pass's choices) | OnDevice |
| `IDRAK_TUNE_LOG` | not set | 1: print every tuning measurement (candidates, time ratios, the choice) to the error output | OnDevice |
| `IDRAK_TUNE_BUSY` | not set | 1: refuse a kernel choice measured while the device was busy (a calibration read timed as each measurement starts and ends, past three times its idle spread) and measure it again, at most three times; a choice still refused is used in this process only and not saved (CUDA, Vulkan and HIP) | OnDevice |
| `IDRAK_VULKAN_TUNE_OPS` | every operation | Operation names (comma-separated: MatMul, Rows, Splits, SpanAttention, …): only these measure their Vulkan kernel choices, the others keep the stored or formula's (diagnostics: isolating one operation's measurement) | OnDevice |
| `IDRAK_VULKAN_TUNING_CACHE` | follows `IDRAK_TUNING_CACHE` (`<cache>`/vulkan/tuning.tsv) | 0, false, off or no: no Vulkan tuning file; a path: the file, over `IDRAK_TUNING_CACHE` | Caches |
| `IDRAK_HIP_KERNEL_CACHE` | `<cache>`/hip/kernels | 0, false, off or no: HIP's kernel set is not kept (assembled at every start); a path: the folder | Caches |

### Memory

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_OFFLOAD` | not set | 1 or true: move tensors to system memory when device memory runs out | OnDevice |
| `IDRAK_KV_CACHE_TYPE` | auto | float32, float16, int8 (a float32 scale a row) or bfloat16 forces the key/value caches' format (KeyValueLayouts.DefaultLayout; `--kv` over it); auto: float16 where one float16 rounding of the keys and values passes the precision gate of the model's key and value weights' types and the device holds such a cache (CUDA), float32 otherwise (F16, BF16, F32 models) | OnDevice |
| `IDRAK_KV_GROW` | on (grow) | 0: each new decoding context reserves its key/value caches' whole capacity at once; else they start at what the first step needs (rounded up to 256 positions) and double up to the capacity when needed (DecodingContext.DefaultGrowCaches) | OnDevice |
| `IDRAK_KV_SHARE_PREFIX` | 0 | 1, true, on or yes: a model's generations keep their key/value caches in pages they share (TextGenerator.SharePrefix): a prompt that starts as another's, running now or earlier, reads its pages instead of computing and holding them again, the replies the same; serve's concurrent requests with one system prompt hold it once | `chat`, `run`, `complete`, `agent`, `serve`, `ui` |
| `IDRAK_KV_PAGE_TOKENS` | 64 | The positions a page of the shared key/value cache holds (`IDRAK_KV_SHARE_PREFIX`; TextGenerator.PageTokens): prompts share whole pages | `chat`, `run`, `complete`, `agent`, `serve`, `ui` |
| `IDRAK_CPU_THREADS` | every core | The most CPU threads the library's kernels, loaders and parsers use (ComputeResources.MaxCpuThreads; `--threads` wins for a command) | every command |
| `IDRAK_CPU_MEMORY_LIMIT_MB` | unlimited | The most MiB of tensor memory on the CPU (ComputeResources.CpuMemoryLimit) | every command |
| `IDRAK_CPU_POOL_IDLE_MS` | 30000 | How long, in ms, a size of the CPU pool stays cached with none of its blocks taken or given back before they are freed; 0: kept until a miss (ComputeResources.CpuPoolIdle) | every command |
| `IDRAK_GPU_POOL_IDLE_MS` | 30000 | How long, in ms, a size of a CUDA, Vulkan or HIP device's pool (its cached blocks, and the pinned system blocks it keeps for reuse) stays cached with none of its blocks taken or given back before they go back to the driver, once the device has finished with them; 0: kept until a release or a miss (ComputeResources.GpuPoolIdle) | every command |
| `IDRAK_CPU_POOL_GIVE_BACK_MB` | a sixty-fourth of the CPU's memory | The MiB the CPU pool's frees (a released model, the idle sizes) add up to before the runtime's heap is compacted and the memory goes back to the system; negative: never (ComputeResources.CpuPoolGiveBack) | every command |
| `IDRAK_GPU_MEMORY_LIMIT_MB` | the card's memory | The most MiB of tensor memory on each CUDA, Vulkan or HIP device (ComputeResources.GpuMemoryLimit) | OnDevice |
| `IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB` | measured: what the driver took for the device beyond Idrak's own (its start, its kernels' loads) | The least MiB `IDRAK_GPU_MEMORY_RESERVE_MB`'s default keeps free on each device, where a sixteenth is less (ComputeResources.GpuMemoryReserveFloor) | OnDevice |
| `IDRAK_GPU_MEMORY_RESERVE_MB` | a sixteenth of the card, at least the floor | MiB kept free on each CUDA, Vulkan or HIP device for the display and other programs (ComputeResources.GpuMemoryReserve); 0: none | OnDevice |
| `IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB` | measured: the most a step needed beyond what it left | The least MiB `IDRAK_OFFLOAD_RETURN_HEADROOM_MB`'s default keeps free, where an eighth is less (ComputeResources.OffloadReturnHeadroomFloor) | OnDevice |
| `IDRAK_OFFLOAD_RETURN_HEADROOM_MB` | an eighth of the card, at least the floor | MiB kept free when offloaded tensors come back to the CUDA, Vulkan or HIP device (ComputeResources.OffloadReturnHeadroom) | OnDevice |
| `IDRAK_ACTIVATION_ESTIMATE` | 1 (estimate) | 0 or false: a tune starts from its activation settings and steps down only when a step runs out of device memory, instead of starting each batch shape at the rung its estimated memory fits (FineTuningOptions.EstimateActivations; `--no-activation-estimate`) | `tune`, `train`, `distill`, `reinforce`, `test` |
| `IDRAK_WORKSPACE_SHARE` | 0.5 | The share of a device's free memory one operation's working buffers may take at once (unfolded convolution patches, composed attention scores, a measured batch); in (0, 1\] (ComputeResources.WorkspaceShare) | OnDevice |
| `IDRAK_PREFILL_CHUNK` | 0 (measured) | The positions a prompt's pass feeds the model at a time, a long prompt cached piece by piece so the pass holds one piece's activations (GenerationOptions.PrefillChunk when that is 0); 0: as many as the workspace share of the device's free memory holds, the whole prompt on a device that reports none | `chat`, `run`, `batch`, `compare`, `complete`, `agent`, `serve`, `ui`, `bench`, `eval`, `reinforce`, `distill` |
| `IDRAK_PREFILL_MIN_CHUNK` | 256 | The fewest positions a measured piece of a prompt's pass takes (`IDRAK_PREFILL_CHUNK` 0): each piece is a pass through every layer, so little memory measured free never makes a long prompt a pass per few positions (GenerationOptions.PrefillMinChunk when that is 0) | `chat`, `run`, `batch`, `compare`, `complete`, `agent`, `serve`, `ui`, `bench`, `eval`, `reinforce`, `distill` |
| `IDRAK_TRACK_STORAGES` | not set | 1 or true: record every storage a device makes with the method that made it, for Backend.LiveStorages (a debug listing) | OnDevice |
| `IDRAK_GPU_CHUNK_MB` | 32 of the device's allocation pages | MiB of the chunks long-lived blocks (weights, attention caches) share on a CUDA, Vulkan or HIP device; 0: each block its own allocation | OnDevice |
| `IDRAK_GPU_STACK_BYTES` | none beyond what kernels need | The stack of each CUDA, Vulkan or HIP device thread, reserved for every thread the device can run at once | OnDevice |
| `IDRAK_LOOKUP_TABLES` | auto | auto, host or device: where a frozen model's separate token table lives (auto: on the CUDA, Vulkan or HIP device until it is full) | OnDevice |
| `IDRAK_OOM_POLICY` | split | What a training step that runs out of memory does (OutOfMemoryPolicies): split (cut into twice as many parts after each failure, their gradients added up) or none (the failure is thrown) | OnDevice |

### CPU

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_CPU_PARALLEL_ELEMENTS` | measured | Overrides the element-wise parallel cut-over (tests and benchmarks) | OnDevice |
| `IDRAK_CPU_VECTORS` | auto | The vector paths of the CPU's kernels: auto, native, portable or scalar (ComputeResources.CpuVectors; every path gives the same results) | OnDevice |
| `IDRAK_MEMORY_REFRESH_MS` | 250 | How long a reading of the system's memory is kept before it is read again, in ms; 0: read on every call | OnDevice |

### HIP

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_HIP_RUNTIME` | the system's search | A HIP runtime (a file name or path) tried before the graphics driver's | OnDevice |
| `IDRAK_HIP_CODE_OBJECT` | 5, then 4 | The code object version Idrak writes HIP's GCN kernels in (5 or 4), when the runtime needs one | OnDevice |
| `IDRAK_HIP_ARGUMENT_BYTES` | 4096 | The most bytes of kernel arguments a HIP GCN kernel may declare: one of the library's past it is left out (its operation through the host fallback), a plug-in's refused | OnDevice |
| `IDRAK_HIP_HIDE` | none | HIP's tuner ways with a fallback, taken away (comma-separated): retime.pass (a stored product's tie keeps its head to head's winner, not re-timed again inside the real pass), retime.passes (a prompt's tie re-timed by its uses' segments in the pass, not over whole prompt passes), retime.group (each ask of a grouped product a point of its own in the pass, not one point for the group's choice and its parts'), offload (an allocation past the device's limit fails as before, never pinned system memory, whatever `IDRAK_OFFLOAD` says), stage (offloaded weights read in place over the bus, no device copies per layer), prefetch (each layer's copies on the work stream when it is staged, none in the background), digits (a stored product never takes x as int8 digits by the dot products of four bytes), tile.piped (a prompt's stored product never takes the pipelined tile beside the tiled kernel), tile.piped2 (nor the pipelined tile that reads its LDS two k a batch), attention.tiled.h (a prompt over a float16 key/value cache never takes the tiled attention kernels, attention\_decode\_h a block a row instead), attention.tiled.stored (nor attention over a cache of bfloat16 or int8 rows, its span kernel a block a row instead), tile.gated (a prompt's gate and up projections never take the fused gate/up tiles: the two products, then the activation), attention.deep (a float16 cache's decoding never takes its deep-loads kernel, attention\_decode\_h\_deep), rows.preload (a decoding step's stored products, groups and gate/up pairs never take the few-row forms that issue a round's loads at once), rows.ahead (nor those that issue their loads a block ahead), rows.quads (a stored product over int8 or int16 rows under a float32 scale never takes the few-row forms that read its codes 16 bytes at a time and its scale once a row), rows.quads.ahead (nor, over int8 or int16 rows under a float32 scale, the few-row forms that read the codes 16 bytes at a time with their loads issued ahead), tile.wide (nor the wide tile of 8 x 8 outputs a work-item over blocks of 128 x 128), tile.wide4 (nor its 8 x 4 form over blocks of 128 rows by 64) | OnDevice |
| `IDRAK_HIP_HOST_MEMORY` | measured | The kind of HIP's pinned blocks that hold offloaded tensors in system memory: coherent (fine-grained: the device reads them without its caches), noncoherent (coarse-grained: kept in the device's caches between synchronization points) or auto (a kernel's read in place of a block of each kind timed at the first offload and the faster kept with the device's tuning; the coherent kind where the device does not report mapping host memory) | OnDevice |
| `IDRAK_HIP_KERNELS` | on | 0 or false: HIP's GCN kernels stay off, every operation through the host fallback (to compare or isolate a kernel) | OnDevice |
| `IDRAK_HIP_POINTWISE_BLOCKS` | 8 | Blocks of 256 an element-wise HIP launch may take per compute unit (its grid-stride loop takes the rest) | OnDevice |
| `IDRAK_HIP_ATTENTION_SPLIT` | measured, else 512 | Key positions one split of a HIP attention row takes (a multiple of 256; 0: no splits); unset, the split count is measured per shape (decoding's and over tables of ranges), 512 positions a split while nothing is measured; the splits are merged in split order | OnDevice |
| `IDRAK_HIP_ATTENTION_ROWS` | measured | Query rows of a head one block of HIP's tiled attention takes (2, 4 or 8, sharing each key and value tile; 0 or 1: a block a row), within the device's LDS; unset, a prompt's lane is measured per shape (the tiled kernel at 2, 4 or 8 rows against the decoding kernel) | OnDevice |
| `IDRAK_HIP_GRAPHS` | on | 0, false, off or no: HIP records no graphs (a decoding step runs launch by launch); on where the runtime has the graph calls and records an empty stream | OnDevice |
| `IDRAK_HIP_FINISH` | block | How HIP finishes split sums and the fused decoding kernels' tails: block (the launch's last block, counted by a self-resetting counter: one launch) or launch (a second kernel); both add in the same order | OnDevice |
| `ROCM_PATH` | /opt/rocm | Where ROCm is (Linux) | OnDevice |

### Model and data sources

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_VOICES` | voices/ under `IDRAK_CACHE` or ~/.cache/idrak | The installed voices' folder (`--voices` wins; with `--cache` given and this unset: voices/ under it) | VoiceStore |
| `IDRAK_ESPEAK` | espeak-ng on the PATH | The espeak-ng program the phonemizer runs for a speech model whose text front end wants phonemes (Idrak.Audio.Plugins.EspeakNg.EspeakNgPhonemizer) | `speak`, `pretrain`, `tune`, `serve` |
| `IDRAK_ESPEAK_VOICE` | the checkpoint's language | The espeak-ng voice the phonemizer uses instead of the model's language | `speak`, `pretrain`, `tune`, `serve` |
| `IDRAK_TOKENIZER_FORMAT` | the first file found: tokenizer.json, then a SentencePiece model, then vocab.txt | Which tokenizer file a model folder is read from when it holds several: tokenizer.json, sentencepiece or vocab.txt (TokenizerOptions.Format) | Tokenizing |
| `IDRAK_TOKENIZER_CACHE` | 100000 | Encoded words a tokenizer keeps, so a repeated word is looked up instead of encoded again; 0: none (TokenizerOptions.PieceCacheLimit) | Tokenizing |
| `IDRAK_TOKENIZER_CLEANUP` | the model's tokenizer\_config.json (else off) | 1: a decode takes out the space before punctuation and English contractions (" ." to "."); 0: keeps it (TokenizerOptions.CleanUpSpaces) | Tokenizing |
| `IDRAK_TOKENIZER_MAX_WORD_CHARS` | the tokenizer's own (100) | WordPiece: a longer word (in characters) is one unknown token (TokenizerOptions.MaxInputCharsPerWord) | Tokenizing |
| `IDRAK_TOKENIZER_ALPHA` | not set (sampling off) | Unigram: subword regularization, each encode samples a segmentation with probability by exp(alpha x its score) (TokenizerOptions.SamplingAlpha) | Tokenizing |
| `IDRAK_TOKENIZER_NBEST` | `-1` (the whole lattice) | Unigram sampling: draw from this many best segmentations; 1: the best; 0 or less: the whole lattice (TokenizerOptions.SamplingBest) | Tokenizing |
| `IDRAK_TOKENIZER_SEED` | not set (unseeded) | Unigram sampling: the seed of the tokenizer's draws, so the same encodes sample the same segmentations (TokenizerOptions.SamplingSeed) | Tokenizing |
| `IDRAK_TOKENIZER_WORKERS` | 0 (every core) | Threads a batch encode spreads over (TokenizerOptions.Workers) | Tokenizing |
| `HF_TOKEN` | the saved login | The Hugging Face access token for gated and private models and datasets | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add`, `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `HUGGING_FACE_HUB_TOKEN` | not set | The older name of `HF_TOKEN` | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add`, `data`, `data mix`, `tune`, `doctor` |
| `HF_TOKEN_PATH` | `<HF_HOME>`/token | The file holding the saved Hugging Face token | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add`, `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `HF_HOME` | ~/.cache/huggingface | The Hugging Face folder (its hub cache is searched for models; its token file is read) | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add`, `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `HF_HUB_CACHE` | `<HF_HOME>`/hub | The Hugging Face hub cache searched for already downloaded models | Models |
| `HF_ENDPOINT` | https://huggingface.co | The Hugging Face hub address (a mirror) | `pull`, `list`, `rm`, `show`, `search`, `verify`, `convert`, `diff`, `inspect`, `chat`, `run`, `batch`, `compare`, `complete`, `embed`, `tokenize`, `template`, `agent`, `serve`, `ui`, `memory`, `merge`, `bench`, `eval`, `score`, `profile`, `check`, `tune`, `distill`, `create`, `pretrain`, `data stats`, `data tokenizer`, `data tokens`, `rag index`, `rag ask`, `rag search`, `rag eval`, `suggest`, `vlm check`, `transcribe`, `speak`, `voice add`, `data`, `data mix`, `tune`, `doctor` |
| `OLLAMA_MODELS` | the store's own folder in the home folder | The local model store whose GGUF models are read by name | Models |
| `GITHUB_TOKEN` | not set | A token for private repositories and higher rate limits (github: data sources) | `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `GH_TOKEN` | not set | Read when `GITHUB_TOKEN` is not set | `data`, `data mix`, `tune` |
| `GITHUB_API_URL` | https://api.github.com | The repository API root (an enterprise server) | `data`, `data mix`, `tune`, `doctor` |
| `KAGGLE_USERNAME` | from kaggle.json | The Kaggle account name (kaggle: data sources) | `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `KAGGLE_KEY` | from kaggle.json | The Kaggle API key | `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `KAGGLE_CONFIG_DIR` | ~/.kaggle | The folder holding kaggle.json | `data`, `data mix`, `tune`, `login`, `logout`, `doctor` |
| `ZENODO_TOKEN` | not set | A token for restricted Zenodo records (zenodo: data sources) | `data`, `data mix`, `tune` |
| `IDRAK_TEMPLATE_MAX_STEPS` | 10000000 | The most steps a chat template's render takes (each statement and expression is one); more stops it with an error naming the template (JinjaOptions.MaxSteps) | Models |
| `IDRAK_TEMPLATE_MAX_OUTPUT` | 67108864 | The most characters a chat template's render writes or builds in one string; more stops it with an error naming the template (JinjaOptions.MaxOutputChars) | Models |

### Audio

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_MP3_BITRATE` | 128 for stereo, 64 for mono (96 and 64 below 32 kHz) | The MP3 encoder's constant bit rate in kbit/s (Mp3EncodeOptions.Bitrate) | `speak` |
| `IDRAK_MP3_RATE` | the sound's rate | The rate MP3 is written at, in Hz: 32000, 44100, 48000, 16000, 22050 or 24000 | `speak` |
| `IDRAK_MP3_CHANNELS` | joint | How two channels are written to MP3: joint, stereo or mono (the channels' mean) | `speak` |
| `IDRAK_MP3_QUALITY` | standard | The MP3 encoder's effort a granule: fast, standard or high | `speak` |
| `IDRAK_MP3_LOWPASS` | by the bit rate | The MP3 encoder's low-pass in Hz; 0: none | `speak` |
| `IDRAK_MP3_FRAMES_PER_TASK` | by the length | Frames an MP3 encoding task takes at once (the frames are encoded in parallel) | `speak` |
| `IDRAK_AUDIO_CLEAN` | none | The audio pipeline transcribe runs the sound through before the model hears it, files and `--live` (`--audio-clean` wins, none turns it off): "highpass=80, dehum=50, presence=3, agc"; `idrak audio processors` lists the processors | `transcribe` |
| `IDRAK_RNNOISE_MODEL` | rnnoise/rnnoise.rnnn under `IDRAK_CACHE` or ~/.cache/idrak | The rnnoise processor's model file when a step gives no model=PATH (RNNoise's classic format) | `audio process`, `audio processors`, `transcribe`, `speak`, `pretrain`, `voice train`, `data audio` |
| `IDRAK_FLAC_VERIFY_MD5` | off | 1: a FLAC file's samples are checked against the MD5 its stream info holds (FlacOptions.VerifyMd5); off by default, as it costs more than the decode | OnDevice |

### The tool

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_CONFIG` | ~/.idrak/config.json | The config file (`--config` wins) | every command |
| `HOME` | the user's home folder | The folder ~ stands for (the config file, the shell's history); an app with none sets its own | `config get`, `config set`, `shell` |
| `IDRAK_CONFIG_PROFILE` | the config's "profile" | The config profile to use (a name under "profiles" in the config) | every command |
| `IDRAK_PORT` | the config's serve.port, else 7317 | The port serve and ui listen on and the client commands call when `--port` is not given | `serve`, `ui`, `api`, `ping`, `server ps`, `server stop`, `server load`, `server unload` |
| `IDRAK_MCP_TRANSPORT` | stdio | MCP's transport without `--transport`: stdio or http (streamable HTTP, local) | `mcp serve`, `serve` |
| `IDRAK_MCP_ADDRESS` | 127.0.0.1:0 (the system picks a port, printed) | The http transport's host:port without `--mcp-address`; a remote host needs `--mcp-allow-remote` | `mcp serve`, `serve` |
| `IDRAK_MCP_TOKEN` | a random token, printed | The bearer token the http MCP transport requires when `--mcp-token` is not given; none: no token | `mcp serve`, `serve` |
| `IDRAK_MCP_MAX_SESSIONS` | 1024 | Most open http MCP sessions without `--mcp-max-sessions` (0: no limit); over it 503, Retry-After | `mcp serve`, `serve` |
| `IDRAK_MCP_REPLACE_IDLE` | 0 | 1: at the limit a new http session closes the longest-idle one (`--mcp-replace-idle`); 0: 503 | `mcp serve`, `serve` |
| `IDRAK_API_KEY` | not set | The key serve requires and the client commands (api, ping, server ...) send when `--api-key` is not given | `serve`, `ui`, `api`, `ping`, `server ps`, `server stop`, `server load`, `server unload`, `cluster ui`, `cluster sim` |
| `IDRAK_SERVE_REQUIRE_KEY` | 0 | 1, true, on or yes: serve and ui refuse to listen on an address other machines reach (0.0.0.0, a LAN address) without a key (`--require-key`); 0: they print a warning first | `serve`, `ui` |
| `IDRAK_SERVE_CONTROL_ORIGINS` | none | Browser origins (comma-separated, \* for any) whose pages may call serve's control endpoints (POST /idrak/load, /idrak/unload, /idrak/stop) when `--control-origins` is not given; the server's own page and the origins `--cors` names may always | `serve`, `ui` |
| `IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS` | 0 | 1, true, on or yes: serve and ui refuse every image URL a proxy would carry (`--refuse-proxied-image-urls`); 0: an https one goes through a tunnel to the address checked, a plain http one through a proxy is refused | `serve`, `ui` |
| `IDRAK_SERVE_PRIVATE_IMAGE_URLS` | 0 | 1, true, on or yes: with `--allow-image-urls`, image downloads may reach loopback, link-local, private, multicast and reserved addresses (`--allow-private-image-urls`); 0: refused, a 400 naming the URL | `serve`, `ui` |
| `IDRAK_SERVE_ANY_CONTENT_TYPE` | 0 | 1, true, on or yes: serve's JSON routes read a body whatever its Content-Type says (`--any-content-type`); 0: another declared type is a 415 | `serve`, `ui` |
| `IDRAK_PROGRESS` | console on a terminal, else none | The progress reporter: console (one line redrawn in place), plain (a line at intervals), json (a JSON object a line) or quiet; also read by ProgressReporters.Start in the library (an app's choice wins) | every command |
| `IDRAK_TRACE` | not set | 1 or true: errors print the stack as well | every command |
| `IDRAK_LANG` | en | The language of the tool's messages: en or ar (`--lang` and the config's "lang" win); JSON stays English | every command |
| `IDRAK_LANG_RENDER` | auto | How Arabic reaches the terminal: auto, visual (shaped and reordered by the tool), visual-right or logical (`--lang-render` and the config's "lang-render" win) | every command |
| `NO_COLOR` | not set | Set and not empty: no colour in the output | every command |
| `TERM` | as the terminal sets it | dumb: no colour in the output; mlterm...: the terminal shows Arabic itself (`--lang-render` auto) | every command |
| `TERM_PROGRAM` | as the terminal sets it | mintty or Apple\_Terminal: the terminal shows Arabic right to left itself; vscode, iTerm.app, WezTerm: it does not (`--lang-render` auto) | every command |
| `VTE_VERSION` | as the terminal sets it | 5800 or above (VTE 0.58, GNOME Terminal and others): the terminal shows Arabic right to left itself (`--lang-render` auto) | every command |
| `KONSOLE_VERSION` | as the terminal sets it | Set (Konsole): the terminal shows Arabic right to left itself (`--lang-render` auto) | every command |
| `MLTERM` | as the terminal sets it | Set (mlterm): the terminal shows Arabic right to left itself (`--lang-render` auto) | every command |
| `WT_SESSION` | as the terminal sets it | Set (Windows Terminal): Arabic is shaped and reordered by the tool (`--lang-render` auto) | every command |
| `IDRAK_UPDATE_INDEX` | the package feed | Where `idrak update` reads the published versions (a URL or a local file; mirrors and tests) | `update` |

### Tests and diagnostics

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_BENCH_WARMUP` | 2s | The longest warm-up of one kernel benchmark measurement before its timed calls (a duration: 500ms, 2s; 0: none beyond the first, cold call); `--warmup` wins | `bench` |
| `IDRAK_BENCH_WARMUP_CALLS` | 100000 | The most warm-up calls of one kernel benchmark measurement; `--warmup-calls` wins | `bench` |
| `IDRAK_BENCH_SETTLE` | 5 | Percent: a kernel benchmark's warm-up stops once its last rounds' medians agree within it and the last round compiled no method; `--settle` wins | `bench` |
| `IDRAK_BENCH_SETTLE_ROUNDS` | 3 | How many warm-up rounds in a row must agree before a kernel benchmark's timed calls; `--settle-rounds` wins | `bench` |
| `IDRAK_BENCH_WARMUP_ROUND` | 100ms | The shortest warm-up round of a kernel benchmark (at least one call); `--warmup-round` wins | `bench` |
| `IDRAK_BENCH_FILL_ROUNDS` | 1000 | The most warm-up runs a model benchmark adds while the device re-times its measured choices' ties in the real step or pass (0: none); `--fill-rounds` wins | `bench` |
| `IDRAK_BENCH_FILL_FULL_EVERY` | 32 | While only a prompt's ties are open, a model benchmark's fill run is the prompt alone and every Nth in a row a whole generation (1: every run whole); `--fill-full-every` wins | `bench` |
| `IDRAK_BENCH_DOCUMENTS_CASES` | all | The cases `idrak bench documents` runs, comma-separated (open, text-lines, text-content, text-parallel, images, draw, write-image, write-vector, edit-incremental, edit-rewrite, fill, sign, check) or all; `--cases` wins | `bench documents` |
| `IDRAK_BENCH_DOCUMENTS_SETS` | samples,large | The sets `idrak bench documents` runs on: samples, large (the sample generator's, under test-output/documents), or folders and PDF files, comma-separated; `--sets` wins | `bench documents` |
| `IDRAK_BENCH_DOCUMENTS_DPI` | 150,300 | The resolutions `idrak bench documents` draws pages at, in dots per inch, comma-separated; `--dpi` wins | `bench documents` |
| `IDRAK_BENCH_DOCUMENTS_REPEAT` | 3 | The warm runs of each `idrak bench documents` case after its cold one (the median is kept); `--repeat` wins | `bench documents` |
| `IDRAK_BENCH_DOCUMENTS_DRAW_FILES` | 50 | The most files an `idrak bench documents` drawing case takes from a set, spread evenly (0: all); `--draw-files` wins | `bench documents` |
| `IDRAK_BENCH_DOCUMENTS_DRAW_PAGES` | 10 | The most pages an `idrak bench documents` drawing case draws of a file (0: all); `--draw-pages` wins | `bench documents` |
| `IDRAK_BENCH_DOCUMENTS_FONT` | none (such text is left out and counted) | A font file `idrak bench documents`' write-vector case writes text in whose font a file does not embed; `--font` wins | `bench documents` |
| `IDRAK_DEVICES` | every listed device | Devices the test runner uses, comma-separated (cpu, cuda:0, vulkan:0, ...) | `test`, `report` |
| `IDRAK_FILTER` | every test | Run only tests whose names contain this text | `test`, `report` |
| `IDRAK_TIMEOUT` | 300 | Seconds a running test may go without progress (since its start or its last step done) before it is reported as HANG and the run stops | `test`, `report` |
| `IDRAK_SPIRV_VAL` | spirv-val on PATH | The SPIR-V validator the kernel tests use | `test` |
| `IDRAK_PROFILE` | 0 | 1, true, on or yes: profile every command as `--profile` does (a report of its time, memory, kernel choices measured, host fallbacks and inference stages when it ends); 0, false, off or no: only with `--profile` | every command |
| `IDRAK_VERBOSE` | 0 | 1, true, on or yes: every command verbose as `--verbose` makes it (its own extra lines, and the library's work as it happens on the error stream: prompt passes, decoding, kernel choices measured, host fallbacks, device failures, graph recordings that failed); 0, false, off or no: only with `--verbose` (the test runner takes `--verbose` and `--profile` as flags only) | every command |
| `IDRAK_PROFILE_COLD` | 1 | 1 or 0: a repeated profile (ProfileOptions.FromEnvironment, as the test runner reads it) runs its workload once cold first; not for `--profile`, which watches the one run | `test` |
| `IDRAK_PROFILE_WARM` | 3 | The warm runs a repeated profile measures (the test runner's); not for `--profile` | `test` |
| `IDRAK_PROFILE_PROBES` | all | The probes a profile runs, separated by commas (all, none, or names such as cpu,heap,jit,memory,tuning,fallbacks,graphs,inference); for `--profile` the default is every probe that does not change the run, and a named intrusive one (operations, kernels, stages, timings) measures the run itself, its cost in the times | every command |
| `IDRAK_PROFILE_STATISTIC` | median | median, mean, min or max: the warm runs' figure a repeated profile reports; not for `--profile` | `test` |
| `IDRAK_PROFILE_FORMAT` | table | The writer a profile is written with (table, markdown, csv or json), `--profile`'s included | every command |
| `IDRAK_PROFILE_OUT` | the console (`--profile`: the error stream) | A file a profile is appended to (`--profile`'s report too; its folder is made) | every command |
| `PATH` | as the system sets it | Where the coding tools and the tests look for programs | `agent`, `tools test`, `test` |
| `PATHEXT` | as the system sets it | Program extensions on Windows (the coding tools' program search) | `agent`, `tools test` |

### Reinforcement learning

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_RL_ALGORITHM` | ppo | The algorithm: reinforce, ppo, grpo or distill (a language model's), or dqn (off-policy, an environment of numbers) | `reinforce` |
| `IDRAK_RL_ESTIMATOR` | the algorithm's (grpo: group; ppo: gae, returns without a critic; else returns) | The advantage estimator: gae, group, leave-one-out or returns | `reinforce` |
| `IDRAK_RL_GROUP` | auto (8, 4 or 2 dividing the episodes for group and leave-one-out, else 1) | The episodes of a group: reset with the same seed and compared with each other | `reinforce` |
| `IDRAK_RL_EPISODES` | 16 | The episodes of each iteration's rollout, played at once (a multiple of the group) | `reinforce` |
| `IDRAK_RL_ENVIRONMENTS` | every CPU thread (`IDRAK_CPU_THREADS`) | The most environments stepped at once; results do not depend on it | `reinforce` |
| `IDRAK_RL_PARALLEL_STEPS` | auto (measured on the first rounds) | on, off or auto: whether environments step in parallel | `reinforce` |
| `IDRAK_RL_ITERATIONS` | 100 | The iterations of a run (a rollout, its advantages, the updates) | `reinforce` |
| `IDRAK_RL_EPOCHS` | the algorithm's (ppo 4, else 1) | Passes over each rollout's episodes | `reinforce` |
| `IDRAK_RL_MINIBATCH` | 0 (the whole rollout) | Episodes per update (optimizer step) | `reinforce` |
| `IDRAK_RL_GAMMA` | 0.99 | The discount γ of gae and returns | `reinforce` |
| `IDRAK_RL_LAMBDA` | 0.95 | GAE's λ | `reinforce` |
| `IDRAK_RL_GROUP_SCALE` | the estimator's (true) | true or false: the group estimator divides by the group's deviation | `reinforce` |
| `IDRAK_RL_NORMALIZE_ADVANTAGES` | the estimator's (false) | true or false: gae and returns normalize the batch's advantages | `reinforce` |
| `IDRAK_RL_CLIP` | 0.2 | The ratio's clip ε of ppo and grpo | `reinforce` |
| `IDRAK_RL_KL` | 0 | The weight β of the KL penalty to the reference (above 0 needs a reference policy) | `reinforce` |
| `IDRAK_RL_KL_ESTIMATOR` | k3 | The KL estimator: k1, k2 or k3 | `reinforce` |
| `IDRAK_RL_ENTROPY` | 0 | The weight of the entropy bonus | `reinforce` |
| `IDRAK_RL_VALUE` | 0.5 | The weight of the value head's squared error | `reinforce` |
| `IDRAK_RL_NORMALIZE` | the loss's (ppo, reinforce: token; grpo: sequence) | How a policy loss divides the step's sum: token, sequence or constant | `reinforce` |
| `IDRAK_RL_MAX_GRAD_NORM` | 1 | The largest gradient norm an update applies (0: no clip) | `reinforce` |
| `IDRAK_RL_SCHEDULE` | constant | The learning-rate schedule over the run's updates: cosine, linear, constant or wsd | `reinforce` |
| `IDRAK_RL_WARMUP` | 0 | The schedule's warm-up share of the updates | `reinforce` |
| `IDRAK_RL_TEMPERATURE` | 1 | The temperature rollouts sample at (and `idrak distill` `--on-policy`'s student) | `reinforce`, `distill` |
| `IDRAK_RL_MAX_STEPS` | 0 (the environment's own limit) | The most steps of an episode before the trainer cuts it | `reinforce` |
| `IDRAK_RL_SEED` | 0 | The run's seed: every episode, draw and shuffle derives from it | `reinforce` |
| `IDRAK_RL_EVALUATE_EVERY` | 0 (no evaluation) | Greedy evaluation episodes after every this many iterations | `reinforce` |
| `IDRAK_RL_EVALUATION_EPISODES` | 8 | The episodes of an evaluation | `reinforce` |
| `IDRAK_RL_SAVE_EVERY` | 0 (at the end only) | A checkpoint after every this many iterations | `reinforce` |
| `IDRAK_RL_CHECKPOINTS` | none | The folder checkpoints are written to (iteration-N folders) | `reinforce` |
| `IDRAK_RL_RESUME` | none | A checkpoint to resume from: an iteration-N folder, or a checkpoint folder (its latest) | `reinforce` |
| `IDRAK_RL_LOG` | none (`idrak reinforce`: DIR/log.jsonl) | A file each iteration is appended to as a JSON line (the cluster dashboard shows a reinforce run from it) | `reinforce` |
| `IDRAK_RL_PASS_RETURN` | 1 | The return an episode passes at: an iteration's pass rate is the share of its episodes that reach it (none: no pass rate) | `reinforce` |
| `IDRAK_RL_PAIRS` | none (a policy loss) | Preference rounds: the PreferencePairSources name whose pairs each iteration trains on (group: the best and worst answer of a group by reward; verdict: a rejected answer against the text kept) | `reinforce` |
| `IDRAK_RL_PREFERENCE_LOSS` | dpo | The preference loss of `IDRAK_RL_PAIRS`: dpo, orpo or simpo | `reinforce` |
| `IDRAK_RL_PREFERENCE_REFERENCE` | previous | What the preference loss trains against: previous (the adapter as the iteration began) or base (adapters off) | `reinforce` |
| `IDRAK_RL_PAIR_OPTIONS` | none | The pair source's options as key=value pairs separated by commas (group: margin; verdict: verdicts) | `reinforce` |
| `IDRAK_RL_PREFERENCE_LOSS_OPTIONS` | none | The preference loss's options as key=value pairs separated by commas (dpo: beta, label-smoothing; orpo: lambda; simpo: beta, gamma) | `reinforce` |
| `IDRAK_RL_OPTIMIZER` | adam | A module policy's optimizer: adamw, adam or sgd | `reinforce` |
| `IDRAK_RL_LEARNING_RATE` | 0.0003 | A module policy's learning rate (the schedule's base) | `reinforce` |
| `IDRAK_RL_HIDDEN` | 64,64 | The hidden widths of the networks `idrak reinforce` builds for an environment of numbers (none: one linear layer) | `reinforce` |
| `IDRAK_RL_ACTIVATION` | tanh | The activation between those networks' layers: tanh, relu, gelu or sigmoid | `reinforce` |
| `IDRAK_RL_VALUE_HEAD` | auto (ppo, gae or a value baseline: on; else off) | on, off or auto: a module policy built from settings has a critic beside its actor | `reinforce` |
| `IDRAK_RL_SHARDS` | 0 (one per rank; 1 in one process) | The shards a rollout (or an on-policy distillation step's prompts) is cut into: a shard's episodes act together (one call of the policy a round), and on a cluster each rank plays its shards' episodes; a seeded run gives the same episodes on any rank count that shares it | `reinforce`, `distill` |
| `IDRAK_RL_SPREAD` | blocks | How a rollout's episodes (or a distillation step's prompts) are cut into shards: blocks (runs in number order, a group's together) or interleaved (episode k in shard k mod the shards) | `reinforce`, `distill` |
| `IDRAK_RL_SPREAD_PASSES` | on | on or off: on a cluster, a language-model policy's behaviour and reference passes are spread over the ranks (each a run of the batch's sequences, gathered) rather than run whole on every rank | `reinforce` |
| `IDRAK_RL_DQN_LOSS` | dqn | The off-policy trainer's algorithm: dqn | `reinforce` |
| `IDRAK_RL_DQN_DOUBLE` | the loss's (off) | on or off: double Q-learning (van Hasselt et al. 2016), the next action chosen by the online network and valued by the target one | `reinforce` |
| `IDRAK_RL_DQN_HUBER` | the loss's (1) | The Huber loss's δ of DQN's temporal-difference error (0: the squared error) | `reinforce` |
| `IDRAK_RL_DQN_STEPS` | 100000 | The environment steps of an off-policy run (every environment's together) | `reinforce` |
| `IDRAK_RL_DQN_ENVIRONMENTS` | 1 | The environments an off-policy run plays side by side (a round steps each once) | `reinforce` |
| `IDRAK_RL_DQN_REPLAY` | 100000 | The transitions the replay buffer keeps (fixed when the trainer is made; the oldest overwritten) | `reinforce` |
| `IDRAK_RL_DQN_BATCH` | 32 | The transitions of each off-policy update's mini-batch | `reinforce` |
| `IDRAK_RL_DQN_LEARNING_STARTS` | 100 | The steps taken with random actions, and before any update, to fill the replay buffer | `reinforce` |
| `IDRAK_RL_DQN_TRAIN_EVERY` | 4 | The rounds between two off-policy trainings | `reinforce` |
| `IDRAK_RL_DQN_GRADIENT_STEPS` | 1 | The updates of each off-policy training | `reinforce` |
| `IDRAK_RL_DQN_TARGET_EVERY` | 10000 | The environment steps between two updates of DQN's target network | `reinforce` |
| `IDRAK_RL_DQN_TAU` | 1 | How far each target update moves the target network to the online one (1: a copy; below 1: Polyak averaging) | `reinforce` |
| `IDRAK_RL_DQN_EPSILON_START` | 1 | ε of the ε-greedy actions at the start of an off-policy run | `reinforce` |
| `IDRAK_RL_DQN_EPSILON_END` | 0.05 | ε once its linear decay is over | `reinforce` |
| `IDRAK_RL_DQN_EPSILON_FRACTION` | 0.1 | The share of the run's steps over which ε falls from its start to its end | `reinforce` |
| `IDRAK_RL_DQN_LEARNING_RATE` | 0.0001 | The off-policy trainer's learning rate (the schedule's base) | `reinforce` |
| `IDRAK_RL_DQN_MAX_GRAD_NORM` | 10 | The largest gradient norm an off-policy update applies (0: no clip) | `reinforce` |
| `IDRAK_RL_DQN_REPORT_EVERY` | 1000 | The environment steps between two reports of an off-policy run (progress, telemetry, the log's line) | `reinforce` |
| `IDRAK_RL_DQN_EVALUATE_EVERY` | 0 (no evaluation) | Greedy evaluation episodes of an off-policy run after every this many steps | `reinforce` |
| `IDRAK_RL_DQN_SAVE_EVERY` | 0 (at the end only) | A checkpoint of an off-policy run (networks, optimizer, replay buffer, episodes under way) after every this many steps | `reinforce` |
| `IDRAK_RL_TURNS` | auto | How a multi-turn episode of a language model trains: auto (one sequence when its ids are prefix-stable, else a sequence per turn), episode or turn | `reinforce`, `distill` |
| `IDRAK_RL_BEHAVIOR` | recompute | Where a language-model policy's behaviour log-probabilities come from: recompute (the training forward, once per rollout batch) or sampler (as sampled) | `reinforce`, `distill` |
| `IDRAK_RL_TEACHER_WEIGHT` | 0 (`idrak reinforce`: 1 with a teacher) | The weight of the on-policy distillation term beside a policy loss (0: none) | `reinforce`, `distill` |
| `IDRAK_RL_DIVERGENCE` | reverse | The on-policy distillation divergence: forward, reverse or jsd (TeacherDivergences) | `reinforce`, `distill` |
| `IDRAK_RL_WORKSPACES` | the CPU threads, fewer when the free disk holds fewer than two copies of a task's workspace each | The most coding episodes running tools, builds and tests at once (the coding environment's workspaces) | `reinforce` |
| `IDRAK_RL_KEEP_WORKSPACES` | false | true: the coding environment keeps every episode's workspace (and the prepared copies) for inspection instead of deleting them | `reinforce` |
| `IDRAK_RL_DISTILL_MIX` | 0 | λ of on-policy distillation: the share of a step's prompts trained on the data's answers instead of the student's samples, in \[0, 1\] | `reinforce`, `distill` |
| `IDRAK_RL_ENV` | prompts | The environment kind `idrak reinforce` trains in: prompts, coding, csharp, or one of numbers (bandit, cartpole, pendulum, mountain-car) | `reinforce` |
| `IDRAK_RL_REWARD` | the environment's (prompts: exact; coding: tests-passed) | The reward expression of `idrak reinforce`'s environment: a reward or metric name, or weighted terms such as exact:1,length:0.1 | `reinforce` |
| `IDRAK_RL_KV` | auto (float32) | The key/value cache format a language-model policy generates its replies with: auto or float32 (`idrak reinforce`'s `--kv`) | `reinforce` |
| `IDRAK_RL_MAX_NEW` | 256 | The longest reply a language-model policy samples, in tokens (`idrak reinforce`'s `--max-new`) | `reinforce` |
| `IDRAK_RL_TEACHER` | none | A teacher model for `idrak reinforce`: its distributions on the model's own replies, a term beside the reward (or alone with `--algorithm` distill) | `reinforce` |
| `IDRAK_RL_TEACHER_DEVICE` | the model's device | The device `idrak reinforce` loads the teacher on (cpu, cuda:N, vulkan:N) | `reinforce` |
| `IDRAK_CSHARP_PACKAGES` | the machine's NuGet folder | The csharp environment's package folder every episode restores from (`NUGET_PACKAGES` for its commands; Idrak.Reinforcement.Plugins) | `reinforce` |
| `IDRAK_CSHARP_PROTECT` | Directory.Build.props/.targets, Directory.Packages.props, global.json, \*Tests and \*Test projects | The csharp environment's protected files: globs (separated by commas) whose edits count as test edits | `reinforce` |

### Cluster

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_CLUSTER_TOPOLOGY` | none: one node with the devices given | The topology file of a cluster run (`idrak cluster init` writes it) | ClusterRun |
| `IDRAK_CLUSTER_NODE` | the node named after this host | Which node of the topology file this machine is | ClusterRun |
| `IDRAK_RANK` | from the topology file | This process's rank; needed only on a node with several ranks when a process is started by hand | ClusterRun |
| `IDRAK_WORLD_SIZE` | the topology file's device count | The number of ranks; with a file, only checked against it | ClusterRun |
| `IDRAK_COORDINATOR` | the topology's first node's address | host:port where rank 0 listens | ClusterRun |
| `IDRAK_CLUSTER_TRANSPORT` | auto | The transport (sim, shared-memory, pcie-host, nvlink, direct-link or tcp), or auto for the fastest available per pair | ClusterRun |
| `IDRAK_CLUSTER_SELECTOR` | fastest | The transport selector | ClusterRun |
| `IDRAK_CLUSTER_COLLECTIVE` | hierarchical with several nodes, else ring | The collective algorithm (naive, ring or hierarchical) | ClusterRun |
| `IDRAK_CLUSTER_KEY` | not set: nothing listens beyond this machine | The shared secret every rank proves in its first message (at least 16 characters); never an option, never written | ClusterRun |
| `IDRAK_CLUSTER_PORT` | 0 (the system picks) | The port this rank listens on for its peers | ClusterRun |
| `IDRAK_CLUSTER_TIMEOUT` | 120 | Seconds any wait for a peer lasts | ClusterRun |
| `IDRAK_CLUSTER_RETRIES` | 3 | Connection attempts at the rendezvous | ClusterRun |
| `IDRAK_CLUSTER_STOP` | auto: shared for in-process simulated ranks, else all-reduce | How the ranks agree on a stop one of them asks for (Ctrl+C, a timeout): all-reduce, shared, or an app's; every rank then stops at the same step | ClusterRun |
| `IDRAK_CLUSTER_STOP_EVERY` | 1 | Step boundaries between the stop agreement's own one-value all-reduces when no collective of the step carried the flag | ClusterRun |
| `IDRAK_CLUSTER_STOP_WAIT` | 0 (as long as the step takes) | Seconds a rank that asked to stop waits for the ranks to agree before it leaves its step on its own, saying why | ClusterRun |
| `IDRAK_CLUSTER_CHUNK_BYTES` | measured at the first collective over a real transport, kept in the tuning cache | The bytes of a chunk in flight (B, KB, MB, GB); on the simulator unset is one message a piece | ClusterRun |
| `IDRAK_CLUSTER_CHUNK_PROBE` | 4 MiB | The all-reduce each candidate chunk size is timed with when the chunk is measured (B, KB, MB, GB) | ClusterRun |
| `IDRAK_CLUSTER_TUNING_FILE` | the tuning cache's cluster/tuning.txt | The file the measured chunk and bucket sizes are kept in (empty: none kept) | ClusterRun |
| `IDRAK_CLUSTER_IN_FLIGHT` | 2 | Chunks in flight each way: messages a peer has not taken yet, per peer and tag | ClusterRun |
| `IDRAK_CLUSTER_RECEIVE_BYTES` | none (`IDRAK_CLUSTER_IN_FLIGHT` bounds it) | The most bytes received from one peer under one tag and not yet taken; a larger message travels alone (B, KB, MB, GB) | ClusterRun |
| `IDRAK_CLUSTER_ASYNC_STAGING` | 1 | 1 or 0: a finished gradient bucket is copied to the host in the background (pinned slots), not on the training thread | ClusterRun |
| `IDRAK_CLUSTER_DEVICE_COLLECTIVES` | 1 | 1 or 0: collectives over pcie-host or nvlink keep chunks on the device and sum them there (the same sums) | ClusterRun |
| `IDRAK_CLUSTER_DEVICE_ACTIVATIONS` | 1 | 1 or 0: a pipeline's activations cross between stages device to device over pcie-host or nvlink (the same values) | ClusterRun |
| `IDRAK_CLUSTER_DIRECT_WAKE` | 1 | 1 or 0: a waiting receive on a real transport is woken by the thread that queued its message, not through the thread pool | ClusterRun |
| `IDRAK_CLUSTER_OWN_TENSORS` | 1 | 1 or 0: a pipeline stage or a parameters shard reads only its own tensors from the checkpoint (0: every rank loads the whole model first) | ClusterRun |
| `IDRAK_CLUSTER_STREAMED_SAVE` | 1 | 1 or 0: a pipeline's or a sharded run's checkpoint is streamed to rank 0 a tensor at a time (0: every share gathered whole first) | ClusterRun |
| `IDRAK_CLUSTER_SHARE_TUNING` | 1 | 1 or 0: every rank runs rank 0's measured kernel choices (variants, splits, the width, the attention path) instead of measuring its own, so a seeded run on N ranks runs one process's kernels; a rank on another device or driver keeps its own | ClusterRun |
| `IDRAK_CLUSTER_SOCKET_BUFFER` | the system's | The socket buffers' size (B, KB, MB, GB) | ClusterRun |
| `IDRAK_CLUSTER_BUCKET_BYTES` | measured on the first step (kept in the tuning cache over a real transport) | The size of a gradient bucket: gradients are reduced a bucket at a time, each sent once the backward pass finished it (B, KB, MB, GB) | ClusterRun |
| `IDRAK_CLUSTER_MESSAGE_COST` | measured on this machine | Seconds one collective's messages cost beyond their bytes, which the measured bucket size counts | ClusterRun |
| `IDRAK_CLUSTER_OVERLAP` | 1 | 1 or 0: gradient buckets are reduced while the backward pass continues (the same result either way) | ClusterRun |
| `IDRAK_CLUSTER_COMPRESSION` | top-k with `IDRAK_CLUSTER_TOPK`, else none | How gradient buckets are compressed on their way: none or top-k | ClusterRun |
| `IDRAK_CLUSTER_TOPK` | 0 (every value) | The share of gradient values sent, largest first, from 0 to 1 | ClusterRun |
| `IDRAK_CLUSTER_ERROR_FEEDBACK` | 1 | 1 or 0: what a compression did not send (values top-k leaves out) is added to the next step's values | ClusterRun |
| `IDRAK_CLUSTER_LOCAL_SGD` | 0 (every step) | Local SGD: each rank steps on its own gradients and the weights are averaged every this many steps | ClusterRun |
| `IDRAK_CLUSTER_SYNC_WEIGHTS` | 0 (never) | Rank 0 sends its weights every this many steps (ranks of different device kinds round apart) | ClusterRun |
| `IDRAK_CLUSTER_REBALANCE_EVERY` | 0 (the first warm steps only) | Re-measure each rank's speed and re-split the batch every this many steps | ClusterRun |
| `IDRAK_CLUSTER_REBALANCE_STEPS` | 3 | Warm steps each rank times before a step's rows are split by the ranks' measured speeds; 0 keeps equal splits | ClusterRun |
| `IDRAK_CLUSTER_REBALANCE_TOLERANCE` | 0.1 | How far apart the ranks' measured speeds may be (fastest over slowest, minus 1) and still split equally | ClusterRun |
| `IDRAK_CLUSTER_GRADIENT_SYNC` | local-sgd with `IDRAK_CLUSTER_LOCAL_SGD`, else all-reduce | How gradients are kept in step across the ranks (all-reduce or local-sgd) | ClusterRun |
| `IDRAK_CLUSTER_START` | broadcast | broadcast or check: rank 0's starting values sent to every rank, or every rank's hash compared | ClusterRun |
| `IDRAK_CLUSTER_SHARD` | none | none, optimizer, gradients or parameters: the state split across ranks (ZeRO-style) | ClusterRun |
| `IDRAK_CLUSTER_GATHER_BYTES` | each rank's share of the trained parameters | With `IDRAK_CLUSTER_SHARD`=parameters: the most bytes of weights one layer gathers whole before its forward (B, KB, MB, GB) | ClusterRun |
| `IDRAK_CLUSTER_PLACEMENT` | single | single or pipeline: how the model is placed | ClusterRun |
| `IDRAK_CLUSTER_MICROBATCHES` | the gradient accumulation | A pipeline's micro-batches in flight in a step (the step's sequences shared out among them) | ClusterRun |
| `IDRAK_CLUSTER_SCHEDULE` | gpipe | A pipeline's schedule: the order of each stage's forward and backward passes | ClusterRun |
| `IDRAK_CLUSTER_STAGES` | one per rank | A pipeline's stages, dividing the ranks; each stage's ranks are data-parallel replicas | ClusterRun |
| `IDRAK_CLUSTER_PIPELINE_BALANCE` | auto | auto, bytes or memory: cut a pipeline's stages to equal bytes or by the ranks' memory, measured on each rank as the ranks join (else declared in the topology); auto: by memory when it differs | ClusterRun |
| `IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE` | 0.1 | How far apart the ranks' measured memory may be (most over least, minus 1) and an automatic cut still gives the stages equal bytes | ClusterRun |
| `IDRAK_CLUSTER_STAGE_LAYERS` | sized by measured memory | The top-level modules (layers) each pipeline stage holds, in stage order ("3,5,2"); overrides the measured memory | ClusterRun |
| `IDRAK_CLUSTER_PIPELINE_CUTS` | measured | A pipeline's cuts by hand: the first top-level module of each stage after the first ("3,6") | ClusterRun |
| `IDRAK_CLUSTER_SUGGEST_SHARE` | 0.2 | The share of a step spent on the network above which the advisor suggests sending less | ClusterRun |
| `IDRAK_CLUSTER_SUGGEST` | while someone listens | Whether a run measures its first warm steps for the cluster advisor's suggestions (1 or 0) | ClusterRun |
| `IDRAK_CLUSTER_SUGGEST_STEPS` | 3 | The warm steps the cluster advisor measures before it suggests (the first, cold step and steps that ran a tuning aside) | ClusterRun |
| `IDRAK_CLUSTER_SUGGEST_MAX_STEPS` | 20 | The steps the cluster advisor measures at most, warm and cold, before it suggests from the warm ones it has | ClusterRun |
| `IDRAK_CLUSTER_PROFILES_FILE` | a file per link in the tuning cache's cluster folder | The one file every calibrated link profile is kept in and read from (empty: none kept) | ClusterRun |
| `IDRAK_CLUSTER_SEED` | the topology file's | The seed of a simulation's jitter and faults | ClusterRun |
| `IDRAK_CLUSTER_MODE` | in-process | in-process or localhost: where a simulation's ranks run | ClusterRun |
| `IDRAK_CLUSTER_THROTTLE` | 1 | 1 or 0: localhost transfers are paced to the topology's links | ClusterRun |
| `IDRAK_CLUSTER_FAILURES` | the topology file's | The failure model of a simulation (none, slow-worker, dropped-worker, link-loss, partition, late-join, mixed) | ClusterRun |
| `IDRAK_CLUSTER_REPLAY_STEP` | not set: the whole run | The step a replay reruns | ClusterRun |
| `IDRAK_CLUSTER_CLOCK` | wall | wall or simulated: the clock throughput figures use | ClusterRun |
| `IDRAK_CLUSTER_CARVE_FROM` | each topology entry's own device | The device on this machine every fake device of a simulation is carved from (cuda:0, cpu), so a topology written for other machines runs here | ClusterRun |
| `IDRAK_CLUSTER_EVENT_LOG` | the run folder's (cluster sim), else kept in memory | The file a simulation's event log (faults, each rank's clock per step, state changes, transfers) is written to | ClusterRun |
| `IDRAK_CLUSTER_EVENT_LOG_FLUSH` | 1 | Steps between the event log's writes to its file while a simulation runs (0: at the end only) | ClusterRun |
| `IDRAK_CLUSTER_RELEASE_DEVICES` | 1 | 1 or 0: an in-process run gives its carved devices back when it ends (and a failed rank's at once: their separate backends disposed, the device's memory as before the run), or keeps them for the next run that carves alike | ClusterRun |
| `IDRAK_CLUSTER_LOG_TRANSFERS` | 1 | 1 or 0: a simulation's event log, and a run's log (transfers over real transports), record every transfer | ClusterRun |
| `IDRAK_CLUSTER_FAULT_RATE` | 0.1 | The chance a simulated step draws a fault (the built-in failure models), from 0 to 1 | ClusterRun |
| `IDRAK_CLUSTER_SLOW_FACTOR` | 4 | How many times as long a slow worker's transfers take, 1 or more | ClusterRun |
| `IDRAK_CLUSTER_FAULT_DURATION` | 0 (the rest of the run) | Seconds of simulated time a slow worker, a lossy link or a partition lasts; a partition for the rest of the run, or the timeout or longer, times out | ClusterRun |
| `IDRAK_CLUSTER_LOSS_SHARE` | 0.2 | The share of messages a lossy link loses on top of its profile's, from 0 to 1 | ClusterRun |
| `IDRAK_CLUSTER_LATE_STEPS` | 2 | How many steps late a late joiner connects | ClusterRun |
| `IDRAK_CLUSTER_DEVICE` | the rank's topology entry | The device this rank runs on (cluster start sets it for each rank it starts) | ClusterRun |
| `IDRAK_CLUSTER_RUN` | derived from the coordinator | A name the ranks of one run share, so two runs on one machine never meet (the launchers set a new one per run) | ClusterRun |
| `IDRAK_CLUSTER_PARENT` | not set | The launcher's process id: a rank ends when its launcher is gone (the launchers set it) | ClusterRun |
| `IDRAK_CLUSTER_RETRY_DELAY` | 1 | Seconds before the first retry at the rendezvous, doubled at each later one | ClusterRun |
| `IDRAK_CLUSTER_SHM_BYTES` | 4 MiB | The size of each shared-memory ring (one per pair of ranks and direction on a machine; B, KB, MB, GB) | ClusterRun |
| `IDRAK_CLUSTER_SHM_FOLDER` | the system's temporary folder | The folder the shared-memory rings are mapped from | ClusterRun |
| `IDRAK_CLUSTER_SHM_SPIN` | one doorbell wake, measured | Seconds a shared-memory reader or writer spins before it blocks on its doorbell | ClusterRun |
| `IDRAK_CLUSTER_SHM_CHECK` | 1 | Seconds between an idle shared-memory reader's checks that its writers' processes still run | ClusterRun |
| `IDRAK_CLUSTER_CONTROL` | not set (the dashboard sets it for a localhost run it starts) | The control file a launcher pauses, resumes and stops a run's processes through: rank 0 reads it as each step begins, reinforce's at each iteration (run, pause or stop; a one-process reinforce reads it too) | ClusterRun |
| `IDRAK_CLUSTER_CONTROL_POLL` | 0.2 | Seconds between rank 0's reads of the control file while the run is paused | ClusterRun |
| `IDRAK_CLUSTER_UI_PORT` | 0 (the system picks, printed) | The port the cluster dashboard listens on when `--port` is not given | `cluster ui`, `cluster sim` |
| `IDRAK_CLUSTER_UI_HOST` | 127.0.0.1 | The address the cluster dashboard listens on; off this machine, requests need an API key (`idrak server keys add`, `IDRAK_API_KEY`) | `cluster ui`, `cluster sim` |
| `IDRAK_CLUSTER_UI_HISTORY` | 20000 | Records the dashboard keeps per run for a page that connects late | `cluster ui`, `cluster sim` |
| `IDRAK_CLUSTER_UI_POLL` | 0.5 | Seconds between the dashboard's reads of a followed run folder while a page listens | `cluster ui`, `cluster sim` |
| `IDRAK_CLUSTER_PROBE_BYTES` | 32 MiB (at most an eighth of the free memory) | The bytes a link measurement copies (same-device, shared-memory, pcie) | `cluster init`, `cluster inspect`, `cluster ui`, `test` |

### Command sandbox

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_SANDBOX` | process | The sandbox the coding tools run commands in: process (a plain process: programs allowed, time, output and memory limits) or container (`IDRAK_SANDBOX_PROGRAM`, `IDRAK_SANDBOX_IMAGE`) | `agent`, `reinforce`, `test` |
| `IDRAK_SANDBOX_PROGRAM` | docker, else podman, found on the PATH | The container sandbox's program (a path, or a name on the PATH) | `agent`, `reinforce`, `test` |
| `IDRAK_SANDBOX_IMAGE` | none: the container sandbox refuses | The image the container sandbox runs every command in (it holds the programs the commands start) | `agent`, `reinforce`, `test` |
| `IDRAK_SANDBOX_NETWORK` | off | The container sandbox's network: off (none), on (the program's default network), or a network's name | `agent`, `reinforce`, `test` |
| `IDRAK_CODING_LANGUAGES` | all | The coding languages the coding tools and agent work with (programs, folders skipped, prompt lines): all, detected in the workspace, none, or names such as csharp,typescript | `agent`, `reinforce`, `test` |
| `IDRAK_AGENT_COMMANDS` | the languages' build and test runners, then git | The programs the coding tools' run\_command may start, separated by commas (they replace the languages' defaults; name node, npx or ng here to allow them) | `agent`, `reinforce`, `test` |
| `IDRAK_WRITE_POLICY` | allow (`idrak agent`: ask, unless `--yes`) | The write policy the coding tools' write\_file and edit\_file ask first: allow or ask | `agent`, `reinforce`, `test` |

### Fonts

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_FONT_MAPS` | on | 0, off, false or no: the library's font maps are not matched against fonts read, so a legacy font is used as it is (`--font-maps` builtin=off) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_SIDECARS` | on | 0, off, false or no: a map beside a font (FONT.map.json) is not applied (`--font-maps` sidecars=off) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_DIGITS` | on | 0, off, false or no: Latin digits are not drawn into mapped fonts that lack them (`--font-maps` digits=off) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_MARKS` | on | 0, off, false or no: combining marks are not drawn into mapped fonts that lack them (`--font-maps` marks=off) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_PAIRS` | 0.5 | The chance (0 to 1) a page drawn in a mapped font joins the font's letter pairs (drawn per page from its seed; 0 or off: never) (`--font-maps` pairs=0.3) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_STYLE2` | 0.5 | The chance (0 to 1) a page drawn in a mapped font writes its second style of letter pairs (drawn per page from its seed; 0 or off: never; `--font-maps` style2=) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_WORDS` | 0.5 | The chance (0 to 1) a page drawn in a mapped font writes the words the font draws whole as one glyph (drawn per page from its seed; 0 or off: never; `--font-maps` words=) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_ALTERNATES` | 1 | The chance (0 to 1) a page drawn in a font with a hand's alternates (a made font's several fills of a glyph, its ALTS feature) picks among them, one per glyph from the page's seed (0 or off: never; `--font-maps` alternates=) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_SHORT_MARKS` | auto | Which bases take a mapped font's lower marks drawn for short letters: auto (bases under the height the font's own lower marks clear), a share (0 to 1) of the tall letters' height, or 0 or off: never (`--font-maps` short-marks=off) | `data synth`, `data fonts` |
| `IDRAK_FONT_MAP_LETTERS` | on | 0, off, false or no: letters mapped fonts lack are not composed from their own glyphs (`--font-maps` letters=off) | `data synth`, `data fonts` |
| `IDRAK_WOFF_MAX_BYTES` | a quarter of the memory free when a WOFF font is read | The most bytes the font inside a WOFF file may take once unpacked (bytes, or with k, m or g); a file whose tables claim more is refused before anything is inflated, naming the limit (Idrak.Imaging.Plugins' WoffFormat.MaxFontBytes) | `data synth`, `data fonts` |
| `IDRAK_WOFF_COMPRESSION` | 9 | The zlib level, 0 to 9, the woff font writer compresses each table at (0: every table stored); a table stays stored when compressing does not make it smaller (Idrak.Imaging.Plugins' WoffWriter.CompressionLevel) | `data redact`, `bench documents` |
| `IDRAK_FONT_CURVE_TOLERANCE` | 1 | How far a curve a font writer converts to another kind (cubic to quadratic) may stray from the original, in font units (FontWriteOptions.CurveTolerance) | `data redact`, `bench documents` |

### Documents

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_DOCUMENT_MAX_OBJECTS` | one per KiB of the memory free when a document is opened | The most objects a document file may hold; a file that claims more fails naming the limit (DocumentOptions.MaxObjects) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_MAX_DEPTH` | 64 (and no deeper than the reading thread's stack holds, checked at each level) | The deepest nesting a document file may hold: containers within containers, content drawn within content (DocumentOptions.MaxDepth) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_LAYOUT` | lines | The layout that arranges a document page's text runs into lines and text: lines, content or tagged (the order a tagged file gives; DocumentOptions.Layout) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_MAX_STREAM_BYTES` | a quarter of the memory free when a document is opened | The most bytes one decoded part of a document file may take (bytes, or with k, m or g); a file that passes it fails naming the limit (DocumentOptions.MaxStreamBytes) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_CACHE_BYTES` | an eighth of the memory free when a document is opened | The most bytes a document keeps decoded for reuse (fonts and other shared parts; bytes, or with k, m or g; 0: nothing kept; DocumentOptions.CacheBytes) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_IMAGE_ENCODING` | auto | How a document writer stores page images: auto (JPEG for photographs and scans, exact for line art and few levels, measured per image), flate (exact) or jpeg (DocumentWriteOptions.ImageEncoding; data synth `--pdf-images` wins) | `data redact`, `bench documents`, `data synth` |
| `IDRAK_DOCUMENT_JPEG_QUALITY` | 90 | The quality of the JPEG images a document writer stores, 1 to 100 (DocumentWriteOptions.JpegQuality; data synth `--quality` wins) | `data redact`, `bench documents`, `data synth` |
| `IDRAK_DOCUMENT_EMBED_FONTS` | subset | How a document writer embeds fonts: subset (only the glyphs used) or whole (DocumentWriteOptions.EmbedFonts; data synth `--pdf-fonts` wins) | `data redact`, `bench documents`, `data synth` |
| `IDRAK_DOCUMENT_SAVE_MODE` | incremental | How an edited document is saved: incremental (the source's bytes kept, changes appended, earlier signatures stay valid) or rewrite (one clean file; DocumentWriteOptions.SaveMode) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_DPI` | 150 | The resolution a document page is drawn at, in dots per inch (DocumentDrawOptions.Dpi); data synth's pages are drawn at it, so a page's pixels at it give its size in a PDF (`--dpi` wins) | `data redact`, `bench documents`, `data synth` |
| `IDRAK_DOCUMENT_BAND_PIXELS` | 131072 (128 Ki) | About how many pixels a band of a document page being drawn holds, 1 to 67108864: the page is drawn a band of rows at a time, the bands spread over the cores, each band in work about 40 bytes a pixel (DocumentDrawOptions.BandPixels, its rows within MinBandRows and MaxBandRows) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SHADING_STEPS` | 1024 | The steps of the table a document page's axial and radial shadings are drawn through, read between them, 2 to 1048576: fewer are quicker to make and coarser (DocumentDrawOptions.ShadingSteps) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_MAX_TILE_PIXELS` | 1048576 (1 Mi) | The most pixels the tile a document page's tiling pattern is drawn into may hold, 1 to 67108864: an upright tiling whose cell is larger, and any turned one, is drawn into a smaller tile and read back from it (DocumentDrawOptions.MaxTilePixels) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_FILL_FLATNESS` | 0.03125 (1/32) | How far, in pixels (0.001 to 16), the lines a curve of a document page's fills, glyphs and clips is flattened into may stray from it (DocumentDrawOptions.FillFlatness) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_STROKE_FLATNESS` | 0.1 | How far, in pixels (0.001 to 16), the lines a stroked curve of a document page is flattened into, and a round join's, cap's or dot's polygon, may stray from the true curve (DocumentDrawOptions.StrokeFlatness) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_FONTS` | none (text whose font is not embedded is left out and counted) | A folder of fonts for document text whose font the file does not embed, matched by name and then by the characters they cover (DocumentDrawOptions.Fonts) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_ONLINE` | off | on: a signature check may fetch revocation data the document lacks online; off, nothing is fetched (SignatureCheckOptions.Online) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_RSA_BITS` | 2048 | The fewest bits an RSA key of a signer's path may have, 0 (any size) to 16384: a path with a shorter key fails a signature check's chain step, naming its size (SignatureCheckOptions.MinimumRsaKeyBits) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_CHAIN` | 12 | The most certificates a signer's path may hold, its own and the trusted one's included, 1 to 64: a longer path fails a signature check's chain step (SignatureCheckOptions.MaxChainLength) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_POLICIES` | any | The certificate policies a signer's path must be valid for, object identifiers separated by commas (RFC 5280's initial policy set; any: every policy); a path for none fails a signature check's chain step when an explicit policy is required (SignatureCheckOptions.InitialPolicies) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_EXPLICIT_POLICY` | off | on: a signer's path must be valid for one of the initial policies, else a signature check's chain step fails (SignatureCheckOptions.RequireExplicitPolicy) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_INHIBIT_MAPPING` | off | on: the policy mappings of a signer's path's CAs are refused, so a mapped policy leaves the path (SignatureCheckOptions.InhibitPolicyMapping) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_INHIBIT_ANY_POLICY` | off | on: anyPolicy in a signer's path's certificates is not taken as every policy (SignatureCheckOptions.InhibitAnyPolicy) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_GRACE` | 0 | How long past its next update a revocation list or an OCSP response is still fresh, seconds or a number with s, m, h or d (0 to 3650 days); stale data is fetched again online, else a signature check's revocation step says not checked (stale) (SignatureCheckOptions.FreshnessGrace) | `data redact`, `bench documents` |
| `IDRAK_DOCUMENT_SIGNATURE_NAME_CHECKS` | 1048576 | The most name comparisons a signer's path's name constraints may ask for, 1 to 1073741824: a path asking for more fails a signature check's chain step (SignatureCheckOptions.MaxNameConstraintChecks) | `data redact`, `bench documents` |

### Code data

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `IDRAK_CODE_FAMILIES` | all | The task families a code extraction runs (their names, separated by commas, or all) | `data code` |
| `IDRAK_CODE_SKIPPED_FOLDERS` | .git, .vs, .idea and the coding languages' build folders | The folders a code extraction never reads (names separated by commas) | `data code` |
| `IDRAK_CODE_MAX_FILE_BYTES` | 1048576 | The largest file a code extraction reads, in bytes (larger ones are often generated) | `data code` |
| `IDRAK_CODE_DEDUPE` | 0.85 | The similarity in (0, 1\] above which two rows of a code extraction are near duplicates (1: exact copies only) | `data code` |
| `IDRAK_CODE_SEED` | 0 | The seed of a code extraction's split (the same seed gives the same split) | `data code` |
| `IDRAK_CODE_SPLIT_BY` | project | What a code extraction's split groups by (splits are by group, never by random row) | `data code` |
| `IDRAK_CODE_EVAL_FRACTION` | 0.1 | The share of groups a code extraction holds out for evaluation, in \[0, 1) | `data code` |
| `IDRAK_CODE_EVAL_GROUPS` | none (the fraction) | The groups a code extraction holds out for evaluation, by name (separated by commas) | `data code` |
| `IDRAK_CODE_MAX_TASKS` | no limit | The most tasks a code extraction keeps (0: no limit) | `data code` |
| `IDRAK_CODE_MAX_TIME` | no limit | The longest a code extraction runs, in seconds, before it writes what it has (0: no limit) | `data code` |
| `IDRAK_CODE_FORMATS` | JsonLines | The formats a code extraction writes rows in (data format names, such as JsonLines,Parquet) | `data code` |
| `IDRAK_CODE_CONCURRENCY` | the CPU threads (ComputeResources) | How many files or tasks a code extraction works on at once (0: the CPU threads) | `data code` |
| `IDRAK_CODE_VERIFIER` | coding | The verifier that proves a code extraction's drafts (its name), or none to write them unproven | `data code` |
| `IDRAK_CODE_MOVE_WAIT` | 5 | How long, in seconds, a code extraction tries again to move a task folder into its place while another process holds a file in it (a scanner; 0: one attempt) | `data code` |

### .NET

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `HTTPS_PROXY` | none | The proxy for https downloads (read by .NET's HTTP client; also https\_proxy) | Network |
| `HTTP_PROXY` | none | The proxy for http downloads (read by .NET's HTTP client) | Network |
| `NO_PROXY` | none | Hosts reached without the proxy (read by .NET's HTTP client) | Network |
| `DOTNET_GCHeapHardLimit` | not set | Caps the .NET heap reservation; needed on Android, whose address space is too small for the default | every command |

### Set for the coding tools' commands

| Variable | Default | Meaning | Commands |
|---|---|---|---|
| `DOTNET_CLI_TELEMETRY_OPTOUT` | 1 | Set for the commands the coding tools run (no telemetry prompt) | `agent`, `tools test` |
| `DOTNET_NOLOGO` | 1 | Set for the commands the coding tools run (no logo) | `agent`, `tools test` |
| `DOTNET_SKIP_FIRST_TIME_EXPERIENCE` | 1 | Set for the commands the coding tools run (no first-run text) | `agent`, `tools test` |
| `CI` | 1 | Set for the commands the coding tools run (non-interactive tools) | `agent`, `tools test` |
| `FORCE_COLOR` | 0 | Set for the commands the coding tools run (no colour) | `agent`, `tools test` |
| `NG_CLI_ANALYTICS` | false | Set for the commands the coding tools run (no analytics prompt) | `agent`, `tools test` |
| `npm_config_yes` | true | Set for the commands the coding tools run (no npm questions) | `agent`, `tools test` |
| `npm_config_fund` | false | Set for the commands the coding tools run (no funding messages) | `agent`, `tools test` |
| `npm_config_audit` | false | Set for the commands the coding tools run (no audit) | `agent`, `tools test` |
| `NUGET_PACKAGES` | the csharp environment's package folder | Set for the csharp environment's commands when it has a package folder (`IDRAK_CSHARP_PACKAGES`) | `reinforce` |
| `MSBUILDDISABLENODEREUSE` | 1 | Set for the csharp environment's commands unless node-reuse=true (build nodes end with their build) | `reinforce` |
| `UseSharedCompilation` | unset | Set to false for the csharp environment's commands with build-server=false (each build compiles in its own process) | `reinforce` |
| `DOTNET_EnableEventPipe` | 1 | Set for the run `idrak trace` `--stacks` traces: the .NET runtime's own tracing on from its start | `trace` |
| `DOTNET_EventPipeOutputPath` | the trace file | Set for the run `idrak trace` `--stacks` traces: where the runtime writes its .nettrace | `trace` |
| `DOTNET_EventPipeConfig` | the sample profiler, GC and JIT events | Set for the run `idrak trace` `--stacks` traces: the providers the runtime traces | `trace` |
| `DOTNET_EventPipeOutputStreaming` | 1 | Set for the run `idrak trace` `--stacks` traces: the trace written as it comes, so a run stopped early keeps it | `trace` |

## Help text mismatches

Where a command's help text and its option parsing disagree. Each line was found by comparing the options the help describes with the parser's lists (`ValueOptions`, `Flags`, `ShortForms` and the common options); the parser is what the tool does.

- `idrak ui`: the help says every `idrak serve` option applies, but the parser accepts neither `--moe-experts` nor the MCP and tool options of `serve` (`--tools`, `--mcp`, `--transport`, `--mcp-address`, `--mcp-token`, `--mcp-allow-remote`, `--mcp-max-sessions`, `--mcp-replace-idle`): each is refused as an unknown option.
