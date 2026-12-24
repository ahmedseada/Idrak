# Applications that can be built with Idrak

Idrak is a deep-learning library for .NET 10 written entirely in C#: tensors with automatic differentiation, layers
and training, CUDA, Vulkan and HIP devices whose kernels are generated in C#, language, vision and speech model
families, retrieval, serving, documents and PDF, fonts and imaging, reinforcement learning, and a simulated and real
cluster layer. This document has two parts:

1. **The package sweep**: every project under `src/` (31 projects: 23 working packages and 8 reserved names), what each
   one can do, what it depends on, the devices it runs on, and the `idrak` commands that already use it.
2. **The application catalogue**: the applications those capabilities make possible, including combinations across
   packages that no command shows yet, each with its category, scope, build size, model size class, devices, the
   packages and types it would use, and its starting point.

It is based on the library's code on the `migration` branch (public types, registries, option bags and the commands'
parsers). Every `idrak` command named here links to its section in the [CLI reference](cli.md), which lists its
arguments, options and environment variables.

## Contents

- [Labels used in this document](#labels-used-in-this-document)
- [Part 1: The package sweep](#part-1-the-package-sweep)
  - [Package summary](#package-summary)
  - [How the packages fit together](#how-the-packages-fit-together)
  - [Foundation: Idrak.Abstraction and Idrak](#foundation-idrakabstraction-and-idrak)
  - [Devices: Idrak.Gpu](#devices-idrakgpu)
  - [Distributed: Idrak.Network and Idrak.Cluster](#distributed-idraknetwork-and-idrakcluster)
  - [Data and documents: Idrak.Data](#data-and-documents-idrakdata)
  - [Imaging and fonts: Idrak.Imaging and Idrak.Imaging.Plugins](#imaging-and-fonts-idrakimaging-and-idrakimagingplugins)
  - [Language: Idrak.Text and Idrak.Text.Plugins](#language-idraktext-and-idraktextplugins)
  - [Vision: Idrak.Vision and Idrak.Vision.Plugins](#vision-idrakvision-and-idrakvisionplugins)
  - [Audio and speech: Idrak.Audio and Idrak.Audio.Plugins](#audio-and-speech-idrakaudio-and-idrakaudioplugins)
  - [Reinforcement learning: Idrak.Reinforcement and Idrak.Reinforcement.Plugins](#reinforcement-learning-idrakreinforcement-and-idrakreinforcementplugins)
  - [Serving and interchange: Idrak.AspNetCore, Idrak.Mcp and Idrak.Onnx.Runtime](#serving-and-interchange-idrakaspnetcore-idrakmcp-and-idrakonnxruntime)
  - [Apps and tools: Idrak.Maui, Idrak.Cli and Idrak.Cli.Commands](#apps-and-tools-idrakmaui-idrakcli-and-idrakclicommands)
  - [Testing: Idrak.Abstraction.Testing](#testing-idrakabstractiontesting)
  - [Reserved packages](#reserved-packages)
- [Part 2: The application catalogue](#part-2-the-application-catalogue)
  - [Catalogue summary](#catalogue-summary)
  - one section per category (listed under the summary)
- [Views of the catalogue](#views-of-the-catalogue)
  - [By size](#by-size)
  - [By model size](#by-model-size)
  - [By scope](#by-scope)
  - [Applications that need a capability not built yet](#applications-that-need-a-capability-not-built-yet)

## Labels used in this document

**Size** (the effort to build the application on top of the library):

| Label | Meaning |
|---|---|
| Small | Glue code over one or two packages, or an existing command used as it is or wrapped; no new component. |
| Medium | Several packages combined behind an application shell (a user interface, a service, storage, a job runner). |
| Large | Many packages, new components of the application's own (a family, an environment, a pipeline), long-running training or several machines. |

**Scope** (the shape of the finished application):

| Label | Meaning |
|---|---|
| Single-file tool | One C# file run with `dotnet run app.cs`, or one command line. |
| Desktop or CLI app | A program a person runs on their own machine: a console tool or a desktop window. |
| Mobile app | An Android app built on `Idrak.Maui`. |
| Service or API | A long-running server that other programs or browsers call. |
| Multi-machine platform | Work spread over several devices or machines through the cluster layer. |

**Model size class** (the parameters of the model the application runs or trains):

| Label | Meaning |
|---|---|
| None | No neural model, or only fixed algorithms (PDF, fonts, codecs, signal processing). |
| Tiny | Under 100M parameters (networks built from scratch, CRNN line readers, small encoders, classic-control policies). |
| Small | 0.1B to 1B parameters. |
| Medium | 1B to 8B parameters. |
| Large | Over 8B parameters. |

A family is named only where a package is built for it (the families in `Idrak.Text.Plugins`, `Idrak.Vision.Plugins`
and `Idrak.Audio.Plugins`). Families read their sizes from each checkpoint's `config.json` or GGUF metadata; no
package holds a table of sizes, so the class says what the application needs, not a limit of the code.

**Devices**: CPU, CUDA, Vulkan, HIP, and Android (an Android phone on its CPU, and on Vulkan where the phone's driver
allows). Every operation has a CPU kernel, so anything that runs on CUDA, Vulkan or HIP also runs on the CPU. On HIP,
Idrak's own GCN kernels run what they cover and the rest takes the host fallback.

**Starting point**: an `idrak` command that already does part of the work, linked to its reference, with an example
invocation; or "API only" when the application is built from the library's types alone.

---

# Part 1: The package sweep

## Package summary

| Package | Purpose | Depends on (Idrak) | Devices | Already used by |
|---|---|---|---|---|
| `Idrak.Abstraction` | Every shared contract with its default: tensors, autograd, modules, devices and the CPU device, operations, optimizers, schedules, data and document contracts, tokenizers, chat, tools, retrieval, serving, telemetry, profiler, reinforcement and cluster contracts | none | CPU (x64, ARM64, Android); the contracts of the others | every command |
| `Idrak` | Layers, network builder, `GraphModule`, `Trainer`, datasets and loaders, element types and quantized blocks, checkpoint formats, pretrained loading, tokenizers, generation, model packages, predictors, the inference engine, ONNX export and import, pipeline stages | Abstraction | any device it is given | [`train`](cli.md#idrak-train), [`predict`](cli.md#idrak-predict), [`pull`](cli.md#idrak-pull), [`onnx import`](cli.md#idrak-onnx-import), [`demo`](cli.md#idrak-demo) |
| `Idrak.Gpu` | The CUDA, Vulkan and HIP devices, with kernels generated in C# (PTX, SPIR-V, GCN), measured kernel choices and persisted tuning; plug-in kernels | Abstraction | CUDA, Vulkan, HIP | [`devices`](cli.md#idrak-devices), [`kernels`](cli.md#idrak-kernels), [`bench`](cli.md#idrak-bench) |
| `Idrak.Network` | Real transports (shared memory, TCP, direct link, host-staged and peer copies), collectives, gradient syncs, compression, the GPipe schedule, the link bench and the `network` probe | Abstraction | CPU and every device | [`transports`](cli.md#idrak-transports), [`cluster bench`](cli.md#idrak-cluster-bench), `--cluster` on training commands |
| `Idrak.Cluster` | A cluster simulated on one machine: carved devices, the `sim` transport on a virtual clock, link profiles, failure models, event logs and replay, localhost clusters, topology building, calibration | Abstraction | CPU, CUDA, Vulkan, HIP | [`cluster sim`](cli.md#idrak-cluster-sim), [`cluster ui`](cli.md#idrak-cluster-ui) |
| `Idrak.Data` | Row datasets (seven formats, archives, seven sources), streamed operations and recipes, chat transcripts, annotation formats, code-repository extraction, downloads; the PDF reader, writer, editor, signer, checker and redactor | Idrak, Imaging | CPU | [`data`](cli.md#idrak-data), [`data redact`](cli.md#idrak-data-redact), [`data code`](cli.md#idrak-data-code) |
| `Idrak.Imaging` | Image codecs, Pillow-exact transforms, preprocessors on the device, the font engine (OpenType, CFF, Type 1, shaping, bidi), text layout and rendering, font writing, page drawing, synthetic pages and about sixty scan and paper effects | Idrak | CPU; preprocessing also on CUDA, Vulkan, HIP | [`data synth`](cli.md#idrak-data-synth), [`data fonts`](cli.md#idrak-data-fonts) |
| `Idrak.Imaging.Plugins` | WOFF 1.0 fonts read and written | Imaging | CPU | `data fonts`, `data synth` (`.woff` files) |
| `Idrak.Text` | Generation and chat, Jinja templates, conversations with tools, fine-tuning (LoRA, DoRA, DPO, ORPO, SimPO), distillation, evaluation, retrieval and RAG, synthetic pages, the coding agent, language-model reinforcement learning, pre-training | Idrak, Data, Imaging, Network | any device | [`chat`](cli.md#idrak-chat), [`tune`](cli.md#idrak-tune), [`rag ask`](cli.md#idrak-rag-ask), [`agent`](cli.md#idrak-agent) |
| `Idrak.Text.Plugins` | Language-model families (Llama, Mistral, Mixtral, Qwen 2 and 3 with their MoE forms, Gemma 1 to 3, BERT, T5, mT5), tool-call and fill-in-the-middle formats, the C#, TypeScript, Angular and Python coding languages, C# task families | Text | any device | [`chat`](cli.md#idrak-chat), [`run`](cli.md#idrak-run), [`serve`](cli.md#idrak-serve) |
| `Idrak.Vision` | Image model loading, classifiers, detectors, segmenters, region classification, masks and metrics, losses and box matching, augmentations, connected components, line segmentation and reading, the vision transformer encoder | Imaging | any device | [`train`](cli.md#idrak-train), [`predict`](cli.md#idrak-predict) |
| `Idrak.Vision.Plugins` | Vision-language families (Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA, the from-scratch IdrakVision) and the CRNN line recognizer | Vision, Text.Plugins | any device | [`chat`](cli.md#idrak-chat) with `--image`, [`vlm check`](cli.md#idrak-vlm-check) |
| `Idrak.Audio` | Audio codecs, resampling, STFT and log-mel, live capture and playback, live transcription, recognition and synthesis contracts, voices and voice stores, about thirty audio processors, speech data and speech training (CTC, seq2seq, TTS, adversarial), audio-language parts | Idrak, Text | any device; codecs and processors on the CPU; capture on Windows, Linux, Android | [`transcribe`](cli.md#idrak-transcribe), [`speak`](cli.md#idrak-speak), [`audio process`](cli.md#idrak-audio-process) |
| `Idrak.Audio.Plugins` | Speech families: Whisper, VITS, OpenVoice, RNNoise, espeak-ng, and the from-scratch IdrakAudio (CTC, seq2seq, TTS, audio-language) | Audio | any device; RNNoise on the CPU | [`transcribe`](cli.md#idrak-transcribe), [`voice train`](cli.md#idrak-voice-train) |
| `Idrak.Reinforcement` | Advantage estimators, policy losses, the on-policy trainer, rollouts across ranks, module policies, the replay buffer and DQN | Idrak | any device; environments on CPU threads | [`reinforce`](cli.md#idrak-reinforce) |
| `Idrak.Reinforcement.Plugins` | Environments: classic control (cart-pole, pendulum, mountain car, bandit), coding tasks, the C# variant; their rewards; the container sandbox | Reinforcement, Text, Text.Plugins | CPU; commands in a process or a container | [`reinforce`](cli.md#idrak-reinforce) |
| `Idrak.AspNetCore` | The engine in dependency injection and its endpoints: predictions, generation, a chat API, an OpenAI-style `/v1` API, status | Imaging (and ASP.NET Core) | the engine's devices | [`serve`](cli.md#idrak-serve), [`ui`](cli.md#idrak-ui) |
| `Idrak.Mcp` | Model Context Protocol client and server: MCP tools in conversations, tools and the engine's models served over stdio or HTTP | Abstraction (and the MCP SDK) | the engine's devices | [`mcp serve`](cli.md#idrak-mcp-serve), [`serve`](cli.md#idrak-serve) with `--mcp` |
| `Idrak.Onnx.Runtime` | ONNX models run by ONNX Runtime as Idrak modules | Idrak (and ONNX Runtime) | ONNX Runtime's CPU provider unless configured | [`onnx check`](cli.md#idrak-onnx-check) |
| `Idrak.Maui` | The library in .NET MAUI apps: a host page, ten feature labs (devices, models, chat, transcribe, speak, audio studio, read text, image, generate, terminal) and a planned search, services for models, downloads, settings and memory pressure | Idrak, Gpu, Data, Text, Audio, Imaging | Android (CPU, Vulkan), Windows | none |
| `Idrak.Cli.Commands` | Every `idrak` command as a library any host can run | 16 packages | every device | all 136 commands |
| `Idrak.Cli` | The `idrak` tool: the program, and the servers that need ASP.NET Core | Cli.Commands, AspNetCore | every device | all 136 commands |
| `Idrak.Abstraction.Testing` | The conformance and stress kit for contracts and plug-ins | Abstraction | CPU (some suites any device) | none |
| `Idrak.Diffusion`, `Idrak.Diffusion.Plugins`, `Idrak.Video`, `Idrak.Video.Plugins`, `Idrak.Data.Plugins`, `Idrak.HarfBuzz`, `Idrak.CoreML`, `Idrak.Extensions` | Reserved names with no types yet | see [Reserved packages](#reserved-packages) | none | none |

## How the packages fit together

```text
Idrak.Abstraction        contracts and the CPU device; no dependencies
├── Idrak                layers, training, models, engine, ONNX
│   ├── Idrak.Imaging    codecs, fonts, page drawing
│   │   ├── Idrak.Imaging.Plugins     WOFF
│   │   ├── Idrak.Vision              image models
│   │   │   └── Idrak.Vision.Plugins  vision-language families, CRNN (also on Idrak.Text.Plugins)
│   │   └── Idrak.AspNetCore          HTTP endpoints
│   ├── Idrak.Data       datasets, PDF (also on Idrak.Imaging)
│   ├── Idrak.Text       language, RAG, agent (also on Data, Imaging, Network)
│   │   ├── Idrak.Text.Plugins        language families, coding languages
│   │   └── Idrak.Audio               sound, speech
│   │       └── Idrak.Audio.Plugins   speech families
│   ├── Idrak.Reinforcement           RL algorithms
│   │   └── Idrak.Reinforcement.Plugins  environments (also on Text, Text.Plugins)
│   └── Idrak.Onnx.Runtime            ONNX Runtime modules
├── Idrak.Gpu            CUDA, Vulkan, HIP
├── Idrak.Network        real transports and collectives
├── Idrak.Cluster        the simulator
├── Idrak.Mcp            Model Context Protocol
└── Idrak.Abstraction.Testing  conformance kit

Idrak.Maui           on Idrak, Gpu, Data, Text, Audio, Imaging
Idrak.Cli.Commands   on 16 packages;  Idrak.Cli on Cli.Commands and AspNetCore
```

Three rules shape every application:

- **Families are handed over, never looked up by default.** The library ships no model family. A checkpoint loads
  when the application passes a family list: `PretrainedOptions.Families = BuiltInFamilies.All` (text),
  `BuiltInVisionFamilies.All` (vision-language, which includes the text families), `BuiltInAudioFamilies` (speech),
  or an `IFamilyProvider` of its own. Without one, loading stops with "The family 'X' is not registered". The `idrak`
  tool hands all of them over, so its commands load Hugging Face folders, GGUF files and model ids directly.
- **Devices are handed over too.** `Idrak` references only `Idrak.Abstraction`; an application that wants CUDA,
  Vulkan or HIP adds `Idrak.Gpu` and walks `BuiltInDevices.All` (cpu, cuda, vulkan, hip) to find a device by name
  (`cuda:0`). Anything a device has no kernel for runs on the CPU.
- **Names resolve through registries an application can extend.** Optimizers, schedules, tool-call formats,
  key/value cache layouts, codecs, transforms, transports, collectives, rewards and environments are picked by name,
  and an application's own implementations are passed in the same lists.

## Foundation: Idrak.Abstraction and Idrak

### Idrak.Abstraction

The contracts every other package builds on, each with its default implementation, and the CPU device. It has no
dependencies and is the only package a plug-in needs.

- **Tensors and autograd:** `Tensor` (arithmetic, activations, reductions, softmax, shape operations, products,
  normalizations, rotary positions, causal, row and span attention, embeddings and gathers, convolutions and pooling,
  CTC, box IoU and focal losses, token cross-entropy and divergences, dropout, typed storage), `TensorScope`,
  `Autograd` with custom `DifferentiableFunction`s, `ComputeGraph` (capture and replay), `ActivationMemory`
  (recompute, checkpoint blocks), `KeySpans` attention masks.
- **Devices:** `Device`, `DeviceType` (Cpu, Cuda, Vulkan, Hip), `ComputeResources` (threads, memory caps, pools,
  offloading, the cache folder; each with an environment variable), the `Backend` contract and its capability
  interfaces (graph capture, kernel profiler, offloading, peer copies, stored and half key/value caches, memory
  reports), `DeviceProof` (20 seeded cases that check a device against the CPU and pick the default device), separate
  backends with their own memory cap, file-mapped weights, deferred tensors.
- **The CPU device:** SIMD paths for AVX-512, AVX10, AVX2 with FMA, AVX-VNNI, SSE2, and ARM64 AdvSimd with dot
  products, a portable 128-bit path and a scalar path, all giving the same bits; its own parallel loop; vector widths
  and kernel variants measured per shape and kept per machine; machine detection on Windows, Linux, Android, macOS and
  iOS, container memory limits included.
- **Operations:** `Ops`, one descriptor for each of 135 operations (elementwise, reductions, products, softmax and
  losses, normalizations, indexing, convolution and pooling, LSTM and GRU cells and sequences, optimizer steps,
  attention, sampling, mixture-of-experts routing, quantized products); `Kernels.Chain` (which kernel each operation
  runs on a device) and `Kernels.Trace` (calls and host fallbacks).
- **Element types:** `IElementType`, `TypeDescription` (a bit-level description from which any block or scaled type
  is read), and 21 types in `Idrak.Abstraction.Types` (BF16, F16, F32, F64, F8E4M3, F8E5M2, F8E8M0, F4E2M1, integers
  from 2 to 64 bits, Bool, group and row scales).
- **Modules and training:** `Module`, LoRA and DoRA adapters (`LoraAdapter`, `DoraAdapter`), the optimizers `Sgd`,
  `Adam` and `AdamW` with the registry `OptimizerKinds` (adamw, adam, sgd), `LearningRateSchedules` (cosine, linear,
  constant, wsd), the classic schedulers, `OutOfMemoryPolicies` (split, none).
- **Data contracts:** sample sources and streams, `ImageData`, image codecs, encoders and 19 named transforms,
  detection and segmentation annotations, augmentations; the document model (`IDocument`, pages, text runs, images,
  paths, forms, 19 annotation kinds, signatures, encryption, writers and editors, redaction areas); fonts, shaping,
  rasterizers, font maps, font writers and font makers; synthetic pages (layouts, shapes, pens, scan profiles).
- **Generation:** `ITokenizer` (with `CharTokenizer` and `WordTokenizer`), chat messages, templates (`ChatMLTemplate`),
  `IChatModel`, chat parts (text, image), `ToolCallFormats` (json, pythonic), fill-in-the-middle contracts,
  `DecodingContext`, paged key/value caches with shared prefixes (`KeyValuePages`), `KeyValueLayouts` (float32,
  float16, int8, bfloat16, auto), `DecoderSpec` (a decoder described by its settings, mixture of experts included),
  `RopeScalings` (linear, yarn, dynamic), position biases, `TokenSampler` (on-device, reproducible sampling),
  `GenerationOptions`, speculative decoding contracts, CTC decoders (greedy, beam), `TuningMetrics` (cer, wer, number,
  exact, contains, f1), the image side of vision-language models, feature caches.
- **Tools and sandboxes:** `Tool`, `[Tool]`, `ToolRegistry` (validation, allow rules, approvals, timeouts),
  `ChatTools.WithTools` (server-side tool rounds), `IToolProvider`, and `ICommandSandbox` with `CommandLimits`.
- **Retrieval and serving:** `IEmbedder`, `IVectorStore` with `InMemoryVectorStore`, `VectorIndex` (exact, dot or
  cosine, saved and loaded); engine contracts (`IEngineModel`, leases, batchers, `IModelCatalog`, `ModelHost`),
  `IPredictor`, `KeepAlive`.
- **Diagnostics:** `Telemetry` with 30 event kinds over 13 levels and console, JSON Lines, metrics and channel hooks;
  the `Profiler` with 13 probes (bandwidth, cpu, heap, jit, memory, tuning, fallbacks, graphs, inference, operations,
  kernels, stages, timings) and table, markdown, csv and json writers; progress reporters; setting advisors.
- **Reinforcement and cluster contracts:** environments and spaces, policies, rewards, estimators, losses, rollout
  batches, preference pairs (group, verdict); transports, collectives, gradient syncs, pipeline plans, fault models,
  link profiles, topologies (`ClusterTopology`), stop agreements, steering, `ClusterOptions`.
- **Text utilities:** managed Unicode normalization (NFC, NFD, NFKC, NFKD), handwriting habits.

Not yet: no sandbox implementation lives here (Idrak.Text has `process`, Idrak.Reinforcement.Plugins `container`);
some CPU operations read float32 values only.

### Idrak

The core package: building, training and running networks, and loading pretrained models. It depends only on
`Idrak.Abstraction`.

- **Layers** (`Idrak.Layers`): activations, `Linear` (stored and quantized weights, LoRA and DoRA), 1-D and 2-D
  convolutions and their transposes, pooling, `Upsample`, batch, group, layer and RMS norms, weight norm,
  `Embedding`, positional encodings, `LSTM` and `GRU` (stacked, bidirectional), `MultiHeadAttention`,
  `TransformerEncoderLayer`, relative-position and cross attention, decoder blocks (grouped-query attention, RoPE,
  sliding windows, softcaps, gated feed-forwards, `MixtureOfExperts` with expert caching), `SequenceEncoder`,
  VITS-style flows and splines, `Sequential`, `PackedSequences` and `PaddedSequences`, image prefill for
  vision-language prompts.
- **Network builder and graphs:** `Network` and `NetworkBuilder` (fluent layers, `ToJson` and `FromJson`), the
  presets `Architectures.Mlp`, `Cnn`, `Rnn`, `TransformerClassifier` and `Gpt`; `GraphModule`, a graph of 36
  operations serialized as `idrak-graph/1`; `DecoderBuilder` builds a decoder from a `DecoderSpec`.
- **Training:** `Trainer` and `TrainingRun` (callbacks, metrics, early stopping, resumable checkpoints that continue
  bit for bit, an out-of-memory policy, data-parallel clusters), seven losses plus label smoothing, token
  cross-entropy, distillation and CTC; metrics and `RegressionReport`; the `EarlyStopping`, `Checkpoint` and `CsvLog`
  callbacks; activation checkpointing; `GroupedOptimizer` and `HostOptimizer` (the optimizer's step on the CPU).
- **Datasets** (`Idrak.Datasets`): `Dataset` (CSV, arrays, class labels; split, scale, deduplicate, near-duplicates
  by embedding), lazy `CsvSource`, `TokenFileSource` (memory-mapped token files), `NpySource`, `TokenFileWriter`,
  `StandardScaler` and `MinMaxScaler`, `DataLoader` (transforms, sharding across ranks).
- **Element types and quantization:** `BuiltInTypes.All`: the float, integer and bool types, MXFP4 and 23 ggml block
  types (Q2_K to Q8_K, IQ1 to IQ4, TQ1_0, TQ2_0 and the others). Weights stay in their stored type;
  `PretrainedOptions.Weights` re-encodes them to any type.
- **Pretrained models** (`Idrak.Models`): `PretrainedModel.Load` and `Create`; safetensors, GGUF (versions 2 and 3)
  and PyTorch zip checkpoints read without running code; PEFT adapters (LoRA, DoRA) loaded, merged or saved; Hugging
  Face checkpoints written; weight placement (device, split, stream, auto) and expert placement (resident, offload,
  auto) for models larger than device memory; deferred loads for pipeline stages; encoders (`PretrainedEncoderModel`,
  with classification, masked-LM and pooler heads) and encoder-decoders (`PretrainedSeq2SeqModel`); `ModelSource`
  (folders, the local store, GGUF; Hugging Face ids through Idrak.Data).
- **Tokenizers:** BPE, WordPiece and Unigram from `tokenizer.json`, sentencepiece or `vocab.txt`, GGUF tokenizer
  conversion, and trainers for all three (`TokenizerTrainers`).
- **Generation** (`Idrak.Generation`): `TextGenerator` (streaming, batches, paged caches, graph replay, speculative
  drafts), `Seq2SeqGenerator`, `BeamSearch`.
- **Inference** (`Idrak.Inference`): model packages (`.ikm`, holding architecture, weights, scaler and tokenizer),
  `.ikw` weight files, `Predictor` (typed inputs and outputs, classes, batching), and the `InferenceEngine` (named
  models of any kind, load on first use, keep-alive, leases, micro-batching, queue limits, statistics).
- **ONNX** (`Idrak.Onnx`): export at opset 17 of every built-in layer, and import of about fifty operators (convolutions, pooling,
  normalizations, LSTM and GRU, products, activations, shape operations) into a layer chain or a `GraphModule`, with custom operator translators.
- **Pipelines:** `PipelineStage` places a network's layers across ranks and runs GPipe steps and generation across
  stages; `PipelineBoundary` carries activations over a transport.
- **Diagnostics:** device listings, the kernel profiler (CUDA and HIP), `ModelMemory` (weights, caches and
  activations estimated before loading).

Not yet: the trainer refuses pipeline placement (`PipelineStage` does it); ONNX import takes one input and one
output; PEFT reads LoRA and DoRA only; offloaded mixture-of-experts experts cannot be trained.

## Devices: Idrak.Gpu

The CUDA, Vulkan and HIP devices, with no native files: kernels are generated in C# (PTX for CUDA, SPIR-V for
Vulkan, GCN assembly for HIP) and finished on the user's machine by the driver or by Idrak's own GCN assembler. It
depends only on `Idrak.Abstraction`.

- **Discovery:** `BuiltInDevices.All` (cpu, cuda, vulkan, hip); CUDA through the NVIDIA driver (compute 5.0 and
  later), Vulkan through any Vulkan 1.1 driver (discrete, integrated, software, phone), HIP through the AMD graphics
  driver or ROCm's runtime with no SDK. Each can open separate backends with their own memory cap.
- **Kernels on all three:** matrix products, including products that decode quantized weights in registers; decode,
  tiled, span and row attention; float16 and stored key/value caches; convolution and pooling; normalizations; the
  whole decoding step (RoPE, masks, sampling, penalties, history); mixture-of-experts routing; CTC and cross-entropy
  losses; optimizer steps; reductions and pointwise operations; graph recording and replay; device timing and memory
  reports; measured choices shared between ranks.
- **CUDA:** flash attention, tensor-core lanes (int8, bf16, f16, and block-scaled float4 on the newest targets), CUDA
  graphs with a token loop that replays a decoding step in one launch, fused LSTM and GRU kernels, peer copies,
  offloading to pinned host memory with prefetch, a kernel profiler, plug-in PTX kernels (`CudaKernel`).
- **Vulkan:** cooperative matrices (KHR and NV), fused decoding kernels, packed-sequence attention, recorded command
  buffers, page sub-allocation and memory budgets for drivers that cap allocations, a system-memory device variant,
  a refusal ladder so a driver that rejects a kernel never takes the device down, plug-in SPIR-V kernels
  (`VulkanKernel`); it loads `libvulkan.so` on Android.
- **HIP:** Idrak's own GCN kernels for products, attention, caches, convolution, CTC, decoding, sampling, routing and
  training, assembled by Idrak's assembler (register allocation, wait counts, hazards; ISA 9 to 12) into code objects;
  hipGraph capture; offloading; a kernel profiler; plug-in GCN kernels (`GcnKernel`).
- **Tuning:** every device-dependent choice (tiles, splits, lanes, widths, the attention path) is measured on the
  device and kept in a cache per device and driver; `IDRAK_AUTOTUNE=0` keeps the formula defaults.

Not yet: Vulkan has no host offloading, fused recurrent kernels, peer copies or kernel profiler; CUDA has no
packed-sequence attention kernel; HIP has no peer copies, no loop graphs and no matrix-core instructions, and takes the
host fallback for block-typed stored operands, very large buffers and 64-bit indices; there is no Metal device.

## Distributed: Idrak.Network and Idrak.Cluster

### Idrak.Network

The real transports and the collective algorithms of a cluster; it depends only on `Idrak.Abstraction`.

- **Transports** (by name): `shared-memory` (a memory-mapped ring per direction), `tcp` (a keyed rendezvous at the
  coordinator, then a socket per pair), `direct-link` (a cable: direct-link, thunderbolt, usb4), `pcie-host` (device
  memory staged through the host), `nvlink` and `p2p` (peer copies where the driver grants them); `fastest` picks the
  fastest transport per pair. Every connection proves the cluster key with an HMAC challenge each way; without a key
  nothing listens beyond loopback.
- **Collectives:** `naive`, `ring` and `hierarchical` all-reduce, all-gather, reduce-scatter, broadcast, barrier and
  all-to-all, each summing in a fixed order so every rank ends with the same bits.
- **Gradient syncs:** `all-reduce` (bucketed, overlapped with the backward pass, token-weighted, rows rebalanced by
  the ranks' measured speeds, late joiners), `local-sgd`, and `sharded` (ZeRO-style: optimizer, gradients or
  parameters); compression `none` or `top-k` with error feedback.
- **Pipelines and control:** the `gpipe` schedule, stop agreements, control-file steering, the `cluster` advisor that
  suggests settings from warm steps, `LinkBench` (bandwidth and latency per pair) and the `network` profiler probe.

Not yet: no 1F1B schedule, no RDMA or UDP transport (names kept for plug-ins), no encryption of frames after the
authenticated hello.

### Idrak.Cluster

A cluster of devices and machines simulated on one machine, so distributed training is proven locally and a run
predicts the network time of a cluster nobody owns yet; it depends only on `Idrak.Abstraction`.

- `SimulatedDevices` (`sim:N`): devices carved from a physical one with a hard memory cap.
- The `sim` transport on a deterministic `VirtualClock` (bandwidth, latency, jitter, loss), `InProcessCluster` (every
  rank a thread), built-in link profiles (Ethernet rates, InfiniBand, RoCE, NVLink, Wi-Fi, Thunderbolt, USB4, and
  links measured on this machine).
- Failure models (`none`, `slow-worker`, `dropped-worker`, `link-loss`, `partition`, `late-join`, `mixed`, `live`)
  drawn from the seed and step; `EventLog` and `ClusterReplay` rerun a run bit for bit; `ClusterRunControl` pauses,
  resumes, stops and injects faults.
- `LocalhostCluster` (one process per rank over the real transports, throttled to the topology's links);
  `TopologyBuilder` (the questions of `idrak cluster init`), `TopologyInspection.PredictAllReduce`, `LinkCalibration`
  from benches and logs, the `cluster` profiler probe, and the dashboard behind `idrak cluster ui`.

Not yet: links with no rate refuse to predict rather than guess; a carved device cannot be carved again.

## Data and documents: Idrak.Data

Row datasets and the whole PDF stack, in managed code that runs on any platform. It depends on `Idrak` and
`Idrak.Imaging`.

- **Row datasets:** formats JSON Lines, JSON, CSV, TSV, Parquet (Snappy, Gzip, Brotli, LZ4), text and source code
  (about fifty file extensions); zip, tar and gzip archives read entry by entry; sources `hf:`, `github:`, `kaggle:`,
  `zenodo:`, http, folders and files, each with `?options` (`DatasetSpec`).
- **Streamed operations** (`DatasetRows`): map, filter, take, skip, shuffle, deduplicate, normalize, select and rename
  columns, weighted mixing of sources, hashed splits, counting, writing; `DatasetRecipe` files that build train and
  evaluation sets in one step.
- **Chat data:** `ChatRows` recognizes OpenAI and Hugging Face messages, ShareGPT, Alpaca, TRL prompt and completion
  and preference rows, and question and answer pairs, and maps columns into conversations with templates.
- **Annotations and tables:** COCO, YOLO and VOC read and written (`AnnotationFormats`); `TableSamples` turns columns
  into training samples.
- **Code repositories:** `CodeExtractor` walks a repository and writes pretraining rows and proven coding tasks (each
  task's check fails on its workspace and passes with its solution).
- **Downloads:** a resuming, retrying `Downloader` with a shared cache; `HuggingFaceModels` downloads model folders
  (the model source behind Hugging Face ids).
- **PDF reading** (`DocumentFiles.Open`): PDF 1.0 to 2.0, broken cross-references rebuilt, text in reading order
  (bidirectional), runs with fonts and glyphs, images (raw and JPEG built in; JPEG 2000, CCITT and JBIG2 through
  supplied codecs), vector content, shadings and blend modes, embedded files, form fields (XFA data included),
  annotations, bookmarks, page labels, signatures; encrypted files (RC4 and AES up to AES-256); problems reported as
  issues, not thrown; limits for hostile files.
- **PDF writing** (`PdfWriter`): pages of images, paths and glyphs, fonts embedded as TrueType subsets with ToUnicode
  maps, pages copied from other files (merge, split), attachments, form fields, outlines, page labels, annotations and
  links, AES-256 encryption, signing; deterministic bytes; a scan image with hidden OCR text makes a searchable PDF.
- **PDF editing:** information, fields and rich text set, forms flattened, annotations added and removed, pages
  inserted, removed, moved, rotated and overlaid (stamps, watermarks, page numbers), encryption added or removed,
  incremental saves or clean rewrites.
- **Redaction:** glyphs, path parts and image pixels removed for real under areas found by text search or by the
  file's own redaction marks.
- **Signing and checking (PAdES):** in-house CMS; RSA (PKCS#1 v1.5 and PSS) and ECDSA; certificate chains with name
  constraints and policies, CRLs and OCSP, timestamps; baseline B, T and LT signatures with visible appearances;
  checks of the digest, signature, chain, timestamp, revocation and later changes.
- **Drawing pages:** any page drawn to pixels at any resolution through Idrak.Imaging's drawer.

Not yet: Parquet's Zstandard codec; JPEG 2000, CCITT and JBIG2 decoding built in; ICC profiles; B-LTA timestamps;
Office formats (reserved for `Idrak.Data.Plugins`); a row-per-page PDF dataset format and document chunking for
retrieval.

## Imaging and fonts: Idrak.Imaging and Idrak.Imaging.Plugins

### Idrak.Imaging

Images, fonts, text layout and page drawing, almost all in CPU code spread over the cores; it depends on `Idrak`.

- **Codecs:** PNG (every depth and colour type), JPEG (baseline and progressive; a libjpeg-turbo-exact encoder), BMP
  and Netpbm; `ImageFileFormats` reads and saves by extension.
- **Pillow-exact operations** (`PillowImageOps`): resize with five filters, pad, contrast, brightness, sharpness,
  autocontrast, equalize, gamma, invert, binarize (Otsu), rank, median, min and max filters, Gaussian blur, unsharp
  mask, JPEG round trip; the same as 19 named transforms.
- **Model preprocessing:** `ImagePreprocessor` reproduces transformers' image processors (SigLIP, Gemma 3, CLIP,
  LLaVA) and runs resize, rescale and normalize as one operation on CUDA, Vulkan or HIP; `ChatImageDecoder` applies
  the EXIF orientation.
- **Font engine:** OpenType (TrueType and CFF outlines, collections), bare CFF and Type 1 fonts, legacy font maps,
  OpenType features, HarfBuzz-style shaping with every GSUB and GPOS lookup kind (an Arabic-script shaper and a
  general one), Unicode bidi.
- **Text layout and rendering:** `TextLayout` (wrapping, alignment, justification, fallback fonts), `TextRenderer`
  and an exact-coverage rasterizer.
- **Font writing:** `TrueTypeWriter` writes whole fonts or subsets; `TracedFontMaker` builds a font from traced glyph
  images.
- **Page drawing:** `CoverageDocumentDrawer` draws any document page (fills, strokes with two pen models, glyphs with
  substitute fonts, images, masks, shadings, patterns, transparency groups, the 16 blend modes, annotation
  appearances) in bands over the CPU cores; `ShapedTextSetter` sets form text for every script.
- **Synthetic pages:** page layouts (letter, plain, shapes), 17 shapes and their profiles, pens, glyph poses, and
  about sixty seeded scan and paper effects (rotation, perspective, noise, folds, stains, fax, photocopy, glare,
  moire and others) grouped in 15 scan profiles; pages kept as vectors can be written to PDF.
- **Augmentations and datasets:** flips, shifts, rotations, Gaussian noise; `ImageFolderSource` (class folders).

Not yet: lossless, hierarchical, arithmetic and 12-bit JPEG; variable fonts (CFF2); writing OpenType CFF, WOFF 2 and
the kern, BASE, JSTF and MATH tables.

### Idrak.Imaging.Plugins

Font formats the library does not ship, written on the public API: `WoffFormat` reads WOFF 1.0 (every table checked
and inflated, with a size limit for untrusted files) and `WoffWriter` writes it (zlib-packed tables, deterministic
bytes). It depends on `Idrak.Imaging`; the `idrak` tool reads `.woff` files with it. Not yet: WOFF 2.0 and font
collections.

## Language: Idrak.Text and Idrak.Text.Plugins

### Idrak.Text

Everything a language model does once it is loaded; it depends on `Idrak`, `Idrak.Data`, `Idrak.Imaging` and
`Idrak.Network`.

- **Generation and chat:** `CreateGenerator` and `CreateChat` on a loaded `PretrainedModel`; `ChatGenerator`
  (reasoning, answer and tool calls split while streaming; batches; image and audio parts); `Conversation` with tools
  run automatically for a number of rounds; `ImageReader` (a vision-language model reading page images);
  `FakeChatModel` for tests; the `web_fetch` tool.
- **Chat templates:** a Jinja engine (`JinjaTemplate`) that runs the models' own templates with render limits;
  `JinjaChatTemplate` reads them from a model folder and detects the tool-call format by rendering a probe call.
- **Engine models:** `GenerativeModels` adds the engine kinds `text`, `chat` and `seq2seq` with their hosting
  settings, images and tools.
- **Fine-tuning:** `FineTuner` and `FineTuningSession` (LoRA or DoRA adapters saved in PEFT format, packing,
  activation checkpointing, an activation-memory ladder on out-of-memory, the optimizer on the CPU, data-parallel
  clusters, resumable checkpoints); the losses token cross-entropy, distillation, on-policy distillation, DPO, ORPO
  and SimPO; `ConversationTuning` prepares chat, ShareGPT and transcript data with images and sound, and trains the
  projector or tower of a vision-language model.
- **Distillation:** live teachers, stored top-k logits, teacher-written answers, the divergences forward, reverse and
  JSD, `OnPolicyDistiller`.
- **Evaluation:** `ChatEvaluation` (the metrics cer, wer, number, exact, contains, f1), `AnswerScorer`
  (log-probability choice among candidate answers, for classification and multiple choice), lenient JSON repair,
  semi-global text matching.
- **Retrieval and RAG:** `Chunker` (words or sentences), `Bm25Index`, `TextEncoder` (embeddings from a decoder or a
  BERT or T5 encoder, and contrastive training), `RetrievalIndex` (BM25, vectors and reciprocal rank fusion, saved and
  loaded), `CrossEncoder` reranking over any module, `Rag` pipelines with citations, a search tool for agents.
- **Synthetic training pages:** `SyntheticPages` draws records' text as scanned or vector pages (images or PDFs) with
  their text as the answer; `RandomText` writes random documents in English or Arabic or from word pools.
- **Coding agent:** `CodingAgent` with `CodingTools` (list, read, search, edit and write files inside one workspace,
  run allowlisted programs without a shell), write policies (allow, ask), the `process` sandbox, coding languages
  handed over by plug-ins.
- **Reinforcement learning for language models:** `LanguageModelPolicy`, the `prompts` environment, text rewards
  (metric, regex, json, length, judge, sum, and weighted expressions), a judge-model reward.
- **Pre-training:** `Pretrainer` (stages that train the decoder, embeddings, head, tower or projector from token files
  or records, distillation, clusters, pipeline placement).

Not yet: Jinja `include`, `import` and `extends`; a persistent conversation store (Idrak.Maui adds one); batch chat
with images; a pretrained reranker loader.

### Idrak.Text.Plugins

The language-model families, written on the public API; it depends on `Idrak.Text` (and Roslyn for the C# task
families). Hand-over point: `BuiltInFamilies.All`.

| Family namespace | Architectures | Kind | Extras |
|---|---|---|---|
| `Qwen` | Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE (safetensors and GGUF) | decoder, mixture of experts | tool calls `qwen3-coder`, fill-in-the-middle `qwen` |
| `Llama` | Llama (GGUF `llama` also reads Mistral and Mixtral files) | decoder | the `llama3` RoPE scaling |
| `Mistral` | Mistral, Mixtral | decoder, mixture of experts | tool calls `mistral`, fill-in-the-middle `mistral` |
| `Gemma` | Gemma, Gemma 2, Gemma 3 (and the text decoder of Gemma 3 vision models) | decoder | fill-in-the-middle `gemma` |
| `Bert` | BERT (model, masked LM, sequence classification) | encoder | sentence vectors through `TextEncoder` |
| `T5` | T5, mT5 (encoder-decoder and encoder) | encoder-decoder, encoder | beam search |
| `DeepSeek` | none of its own (DeepSeek distills of Qwen load as Qwen2) | formats only | tool calls `deepseek`, fill-in-the-middle `deepseek` |
| `Harmony` | none | formats only | tool calls `harmony` |

Coding languages: `csharp` (dotnet restore, build and test), `typescript` and `angular` (npm, tsc), `python`
(markers only). The C# task families `method-body` and `test-subject` turn a C# repository into coding tasks. The
families that can be created from a spec and pre-trained: Llama, Qwen2, Qwen3, Mistral and Gemma.

Not yet: no DeepSeek-V2/V3, gpt-oss, Phi or Falcon architecture; Gemma 3 as an embedding model is refused.

## Vision: Idrak.Vision and Idrak.Vision.Plugins

### Idrak.Vision

Image models over any network; it depends on `Idrak.Imaging`.

- `ImageModels.Load` reads safetensors folders or `.onnx` files through families, for five tasks: classification,
  detection, segmentation, features and line recognition.
- **Classifiers and regions:** `RegionClassifier` (batched classification of image regions), `ContentFrame` (framing
  and reframing content), `ChannelStatistics`, component proposals.
- **Detectors:** `ModelDetector` with decoders (`boxes-scores`) and `NonMaxSuppression`; **segmenters:**
  `ModelSegmenter`, `SegmentationMask`, `SegmentationMetrics`; the metrics `coco`, `voc`, `voc07` and `miou`.
- **Training pieces:** the losses `iou`, `giou`, `diou`, `ciou`, `l1`, `smooth-l1`, `focal` and `dice`; the box
  matchers `iou-threshold` and `hungarian`; `DetectionObjective`; augmentations that move boxes and masks with the
  pixels (resized crop, rotation, affine, colour jitter, cutout, mosaic, mixup, noise, resize); `AugmentedImageLoader`.
- **Pages and lines:** `ConnectedComponents`, `Foreground` (Otsu), the `projection` line segmenter (with deskew),
  `ModelLineReader` with CTC decoding.
- `VisionTransformerEncoder`: SigLIP, CLIP or from-scratch towers.

Not yet: no image model family of its own; the `boxes-scores` decoder has no training head; one line segmenter.

### Idrak.Vision.Plugins

The vision-language families and the line recognizer; it depends on `Idrak.Vision` and `Idrak.Text.Plugins`.
Hand-over point: `BuiltInVisionFamilies.All` (which also carries every text family).

| Family namespace | Architecture | Trainable parts |
|---|---|---|
| `Qwen` | Qwen2-VL and Qwen2.5-VL (vision tower, patch merger, M-RoPE decoder) | projector, tower |
| `Gemma` | Gemma 3 vision-language (SigLIP tower, pan and scan) | projector, tower |
| `Llava` | LLaVA 1.5 style (CLIP tower) | projector |
| `IdrakVision` | the from-scratch vision-language family (every size a setting) | projector, tower |
| `Crnn` | `CrnnForLineRecognition`, a convolutional-recurrent text-line reader (left to right or right to left) | the whole model |

## Audio and speech: Idrak.Audio and Idrak.Audio.Plugins

### Idrak.Audio

Sound in and out, the speech models' contracts and speech training; it depends on `Idrak` and `Idrak.Text`.

- **Codecs:** WAV (PCM, float, extensible), FLAC and MP3/MP2 decoding; WAV and MP3 encoding with bit rate, mode and
  quality settings.
- **Signal processing:** sinc resampling (host or device), STFT and inverse STFT, mel filterbanks, log-mel features
  matching Whisper's, a differentiable log-mel, Griffin-Lim and HiFi-GAN vocoders, 30 audio processors in a pipeline
  (high-pass, denoise, trim, normalize, gate, compressor, limiter, AGC, BS.1770 loudness, EQ, de-hum, de-click,
  de-clip, de-ess, de-reverb and others), splitting by silence or length, augmentations (speed, noise, spec-mask).
- **Live audio:** capture and playback on Windows (winmm), Linux (ALSA) and Android 8 and later (AAudio), sound piped
  on standard input, and `LiveTranscriber` with a commit policy for words that have settled.
- **Speech contracts:** `ISpeechRecognizer` (transcription, translation, timestamps, chunked long audio, temperature
  fallback), subtitles (SRT, VTT), `ISpeechSynthesizer` (voices, noise scales, vocoders, sentence pieces), text
  romanizers and phonemizers, speaker encoders, `IVoiceConverter`, voice stores (`FolderVoiceStore`, with consent
  records), `VoicedSynthesizer`.
- **Speech training:** `SpeechTrainer` for CTC and seq2seq (out-of-memory halving, evaluation by CER or WER,
  distillation), alignment (CTC Viterbi, monotonic alignment), `SpeechSynthesisTrainer` for duration TTS, and
  `AdversarialSynthesisTrainer` (HiFi-GAN discriminators, mel, KL and feature-matching losses) for fine-tuning a voice.
- **Audio-language models:** audio parts in chat (`ChatAudio`) and the audio encoder and projector contracts.

Not yet: Ogg and AAC; FLAC encoding; macOS and iOS capture; no phonemizer or romanizer of its own beyond what the
plug-ins add.

### Idrak.Audio.Plugins

The speech families; it depends on `Idrak.Audio`. Hand-over point: `BuiltInAudioFamilies`.

| Family namespace | What it does | Notes |
|---|---|---|
| `Whisper` | speech recognition and translation (`WhisperForConditionalGeneration`) | greedy and beam search, timestamps, language detection, temperature fallback; fine-tunable |
| `Vits` | speech synthesis (`VitsModel`, MMS-TTS voices) | multi-speaker checkpoints; adversarial fine-tuning of single-speaker voices; the Arabic romanizer `uroman-arabic` |
| `OpenVoice` | voice conversion and speaker embeddings (V1 and V2) | the speaker encoder the voice stores use |
| `RnNoise` | learned noise suppression as the `rnnoise` live audio processor | CPU only, 48 kHz internally |
| `EspeakNg` | the `espeak-ng` phonemizer | runs the espeak-ng program the user installs |
| `IdrakAudio` | the from-scratch family: CTC and seq2seq recognition, TTS, an audio-language encoder | every size a setting |

## Reinforcement learning: Idrak.Reinforcement and Idrak.Reinforcement.Plugins

### Idrak.Reinforcement

The general algorithms, with no environment or model family; it depends on `Idrak`.

- The advantage estimators `gae`, `group` (GRPO), `leave-one-out` (RLOO) and `returns`; the policy losses
  `reinforce`, `ppo` and `grpo` (clipped ratios, KL penalties by the k1, k2 or k3 estimator); every sum in a fixed
  order.
- `ReinforcementTrainer` (collect, estimate, mini-batch epochs, schedules, greedy evaluation, checkpoints that resume
  bit for bit, steering) and `RolloutCollector` (parallel environments, shards across cluster ranks).
- `ModulePolicy` (categorical or Gaussian over a module, with a critic and a frozen reference) and `PolicyNetworks`.
- Off-policy learning: `ReplayBuffer`, the `dqn` loss (Huber, double Q-learning), `OffPolicyTrainer` (DQN).
- Preference training from episodes (the pair sources `group` and `verdict`, DPO against the previous or base policy).

Not yet: DQN takes discrete actions only.

### Idrak.Reinforcement.Plugins

The environments; it depends on `Idrak.Reinforcement`, `Idrak.Text` and `Idrak.Text.Plugins`.

- **Classic control:** `cartpole`, `pendulum` and `mountain-car`, matched step by step against Gymnasium 1.2.1, and a
  multi-armed `bandit`.
- **Coding:** the `coding` environment (an episode is a task with hidden tests; the agent's tool calls run in a
  workspace), the task layer (`CodingTask`, `CodingSuite`, `CodingVerifier`), the rewards `tests-passed`,
  `verify-fraction`, `rounds` and `tool-errors`, and the `container` sandbox (Docker or Podman, network off by
  default).
- **C#:** the `csharp` variant (restore, build, test; protected test files) with the rewards `csharp-tests` and
  `csharp-build`.

## Serving and interchange: Idrak.AspNetCore, Idrak.Mcp and Idrak.Onnx.Runtime

### Idrak.AspNetCore

Thin ASP.NET Core endpoints over the inference engine; it depends on `Idrak.Imaging` and ASP.NET Core.
`services.AddIdrak()` registers the engine; `MapPredictor` (one item or a batch), `MapGenerate` (JSON or server-sent
events), `MapChatApi` (a chat API with streaming, tools run by the client or the server, images, `/tags`, `/ps` and
`/version`), `MapCompletionsApi` (an OpenAI-style `/v1`: models, chat completions with tools and `image_url` parts,
multipart uploads, completions with beam settings, embeddings) and `MapIdrakStatus` (models and devices).
`ImageInputOptions` limits images and guards URL fetches. A request field it does not implement (several choices,
JSON schemas, log-probabilities, a forced tool choice and others) is refused by name, never ignored.

### Idrak.Mcp

The Model Context Protocol in both directions; it depends on `Idrak.Abstraction` and the MCP SDK. As a client,
`McpTools.ConnectStdioAsync` and `ConnectHttpAsync` turn an MCP server's tools into Idrak `Tool`s for any
conversation or registry. As a server, `McpTools.ServerTools` serves a tool registry, and the engine's models as the
tools `generate`, `chat` and `embed`; `McpHost.StartAsync` runs it inside any process over `stdio` or its own `http`
transport (a bearer token, sessions, idle limits, the sessionless 2026-07-28 revision). MCP traffic has its own
telemetry level and profiler probe.

### Idrak.Onnx.Runtime

`OnnxModule` runs an ONNX model with ONNX Runtime as an Idrak module (inference only), so it works with predictors,
the engine and the endpoints; its plug-in provides `OnnxRuntimeLoader`, which `idrak onnx check` compares Idrak's own
import with. It depends on `Idrak` and Microsoft.ML.OnnxRuntime. Limits: one input and one output, float32 or integer
inputs, the CPU provider unless a session option chooses another.

## Apps and tools: Idrak.Maui, Idrak.Cli and Idrak.Cli.Commands

### Idrak.Maui

The library in .NET MAUI apps, for Android phones (Android 8 and later) and Windows desktops; it depends on `Idrak`,
`Idrak.Gpu`, `Idrak.Data`, `Idrak.Text`, `Idrak.Audio` and `Idrak.Imaging`, and targets `net10.0-android`,
`net10.0-windows` and plain `net10.0` (for tests). There is no iOS or Mac Catalyst build.

- **Setup:** `builder.UseIdrak(options => ...)` reads the saved settings, applies them to the library (device,
  threads, memory limits, offloading, tuning, the cache folder, the Hugging Face token) and registers every service
  as a replaceable singleton. `IdrakMauiOptions` also carries the app's model families (`ModelFamilies`,
  `SpeechFamilies`, `SynthesisFamilies`, `VoiceConverterFamilies`), its audio processors, captures and playbacks, and
  its features and sections.
- **Features** (`MobileFeatures`; an app adds its own or replaces one by name): Devices, Models, Chat, Transcribe,
  Speak, Studio (audio processing), Read text (OCR with a vision-language model), Image (transforms and scan effects),
  Generate (synthetic pages, as `idrak data synth` writes them), Terminal, and a planned Search.
- **Models on the device:** `ModelService` hosts the chat, vision, speech and synthesis models with keep-alive and a
  limit on loaded models, and releases memory on the system's memory-pressure signals; `ChatModelService` and
  `VisionReaderService` check that weights and caches fit the device before loading (`ModelDoesNotFitException`);
  devices are the CPU or Vulkan inside the app (CUDA and HIP names are accepted where present).
- **Downloads and storage:** `ModelStore` pulls Hugging Face models with resumed downloads and a free-space check,
  using the token from secure storage.
- **Chat, speech and images:** Markdown answers, streaming, a thinking switch, dictation, conversations kept on disk
  (`FileConversationStore`); live transcription from the microphone or a file; speech with installed voices, saved as
  WAV or MP3; an audio studio with A/B listening; camera photos turned upright and read by a vision-language model.
- **App shell:** an adaptive host page (bottom bar on a phone, a rail on a wide window), settings pages over every
  option, a progress centre that rate-limits updates, drawn controls (waveform, meters, sparklines), light and dark
  themes, a start-up sequence with a splash.
- **Terminal:** a terminal page over an `ICommandRunner` contract that the app supplies (for example by running the
  `idrak` commands through `Idrak.Cli.Commands`); on a phone it allows no child processes or listeners.

Not yet: Idrak.Maui ships no model families (the app hands them over), chat takes text only (images go through the
Read text lab), and the Search feature is planned.

### Idrak.Cli.Commands and Idrak.Cli

`Idrak.Cli.Commands` holds the 136 commands of the `idrak` tool in 13 groups (setup and health, run models, serve,
models, voices, audio, train, cluster, data, retrieval, measure, design, developers) as a library: a host runs them in
its own process through `IdrakCommands.Run`, with a `CommandHost` that says what it allows (child processes, a network
listener, the console's keyboard), and a command that needs more is refused with the reason. It references 16 packages and hands every family, device kind,
environment, sandbox and coding language over to the commands. `Idrak.Cli` is the `idrak` program itself
(`dotnet tool install --global Idrak.Cli`) plus the servers that need ASP.NET Core: `serve`, `ui` and the cluster
dashboard. Plug-in assemblies load with `-P`. The [CLI reference](cli.md) documents every command.

## Testing: Idrak.Abstraction.Testing

The conformance and stress kit for anyone who implements a contract; it depends only on `Idrak.Abstraction` and uses
no test framework. `Conformance` checks an implementation against fixed and seeded random cases and returns a report:
tokenizers (pretrained ones too), fill-in-the-middle formats, text matchers, keyword indexes, tuning data formats,
sequence encoders, seq2seq models, poolers, position biases, vision encoders, image model families, line segmenters,
augmentations, annotation formats, box matchers, vision losses (gradients against central differences), detection and
segmentation metrics, glyph sources, outline tracers, font makers and writers, font mappers, page layouts, pens,
shapes, audio codecs, STFT, speech recognizers, voice converters and stores, optimizer kinds, schedules, rewards,
advantage estimators, preference sources, policy losses, environment kinds, network recipes, feature caches,
transports, collectives, link profiles and topologies. `Stress.Run` runs a suite on several threads and checks that
device memory comes back; `Regression` saves and replays failing cases; `ContractSuite<T>` is the base for a suite of
one's own. It has no device-backend suite yet.

## Reserved packages

Eight names are kept for planned packages. Each holds no types, is not packed, and adds nothing beyond its dependency.

| Package | Reserved for | Depends on |
|---|---|---|
| `Idrak.Diffusion` | image and audio generation by denoising: UNet and DiT denoisers, noise schedules and samplers, latent codecs (VAE), text conditioning | Abstraction |
| `Idrak.Diffusion.Plugins` | the diffusion model families | Diffusion |
| `Idrak.Video` | video in and out: frame decoding and encoding, frame sampling, video datasets | Abstraction |
| `Idrak.Video.Plugins` | the video model families | Video |
| `Idrak.Data.Plugins` | document formats on the documents contract, starting with Office (Word, Excel, PowerPoint) | Data |
| `Idrak.HarfBuzz` | HarfBuzz as a second text shaper | Imaging |
| `Idrak.CoreML` | Apple's Neural Engine through Core ML | Abstraction |
| `Idrak.Extensions` | helpers over the contracts that apps share | Abstraction |

Applications that need one of them are marked in the catalogue as needing a capability not built yet.

---

# Part 2: The application catalogue

The catalogue lists 129 applications in 19 categories. Each one is built from the capabilities in Part 1; many combine packages in ways no command does yet. Every entry gives what the application does, the features a user sees, the packages and types it uses, its scope, size and model size class, the devices it runs on, and its starting point: an existing `idrak` command with an example invocation, or "API only". Applications that need a capability the library does not have yet are marked **Needs a capability not built yet**; a **Note** marks a limit or work the application does with the API.

## Catalogue summary

Categories:

- [Text and chat](#text-and-chat) (9)
- [Retrieval and search](#retrieval-and-search) (6)
- [Agents and tools](#agents-and-tools) (6)
- [Code tools](#code-tools) (6)
- [Training and fine-tuning](#training-and-fine-tuning) (6)
- [Model building and classic ML](#model-building-and-classic-ml) (6)
- [Reinforcement learning](#reinforcement-learning) (7)
- [Documents and PDF](#documents-and-pdf) (9)
- [Imaging, fonts and synthetic data](#imaging-fonts-and-synthetic-data) (6)
- [Vision and OCR](#vision-and-ocr) (8)
- [Audio and speech](#audio-and-speech) (11)
- [Data and datasets](#data-and-datasets) (6)
- [Serving and APIs](#serving-and-apis) (7)
- [Cluster and distributed](#cluster-and-distributed) (6)
- [Mobile and desktop apps](#mobile-and-desktop-apps) (6)
- [Devices, benchmarking and profiling](#devices-benchmarking-and-profiling) (7)
- [Interchange and packaging](#interchange-and-packaging) (5)
- [Library extension and conformance](#library-extension-and-conformance) (5)
- [Planned capabilities](#planned-capabilities) (7)

### What each application is

| ID | Application | Category | Scope | Size | Model size | Starting point |
|---|---|---|---|---|---|---|
| TX1 | [Local chat assistant](#tx1-local-chat-assistant) | Text and chat | Desktop or CLI app | Small | Small to Medium | `idrak chat` |
| TX2 | [Batch content generator](#tx2-batch-content-generator) | Text and chat | Desktop or CLI app | Small | Small to Medium | `idrak batch` |
| TX3 | [Summarizer and rewriter with an encoder-decoder](#tx3-summarizer-and-rewriter-with-an-encoder-decoder) | Text and chat | Desktop or CLI app | Small | Small | `idrak run` |
| TX4 | [Text continuation and writing aid](#tx4-text-continuation-and-writing-aid) | Text and chat | Single-file tool | Small | Small to Medium | `idrak complete` |
| TX5 | [Model comparison workbench](#tx5-model-comparison-workbench) | Text and chat | Desktop or CLI app | Small | Small to Medium | `idrak compare` |
| TX6 | [Large-model chat on a modest machine](#tx6-large-model-chat-on-a-modest-machine) | Text and chat | Desktop or CLI app | Medium | Medium to Large | `idrak memory`, `idrak run`, `idrak serve` |
| TX7 | [Zero-shot text classifier](#tx7-zero-shot-text-classifier) | Text and chat | Desktop or CLI app | Small | Small to Medium | `idrak tune` |
| TX8 | [Email-to-JSON extractor](#tx8-email-to-json-extractor) | Text and chat | Single-file tool | Small | Small to Medium | `idrak run` |
| TX9 | [Faster chat with a draft model](#tx9-faster-chat-with-a-draft-model) | Text and chat | Desktop or CLI app | Medium | Small to Large | API only |
| RS1 | [Document Q&A over a folder](#rs1-document-qa-over-a-folder) | Retrieval and search | Desktop or CLI app | Small | Small to Medium | `idrak rag ask`, `idrak rag index` |
| RS2 | [Hybrid search service](#rs2-hybrid-search-service) | Retrieval and search | Service or API | Medium | Tiny to Small | `idrak rag search` |
| RS3 | [Custom embedding model trainer](#rs3-custom-embedding-model-trainer) | Retrieval and search | Desktop or CLI app | Medium | Tiny to Small | `idrak rag eval` |
| RS4 | [Reranking search pipeline](#rs4-reranking-search-pipeline) | Retrieval and search | Service or API | Medium | Tiny to Small | API only |
| RS5 | [Retrieval quality harness](#rs5-retrieval-quality-harness) | Retrieval and search | Desktop or CLI app | Small | None to Small | `idrak rag eval` |
| RS6 | [PDF knowledge base](#rs6-pdf-knowledge-base) | Retrieval and search | Service or API | Medium | Small to Medium | `idrak rag index` |
| AG1 | [Tool-using assistant with C# tools](#ag1-tool-using-assistant-with-c-tools) | Agents and tools | Desktop or CLI app | Small | Small to Medium | `idrak chat`, `idrak tools test` |
| AG2 | [MCP tool server for in-house tools](#ag2-mcp-tool-server-for-in-house-tools) | Agents and tools | Service or API | Small | None | `idrak mcp serve` |
| AG3 | [MCP-connected local assistant](#ag3-mcp-connected-local-assistant) | Agents and tools | Desktop or CLI app | Small | Small to Medium | `idrak chat` |
| AG4 | [Server-side agent API](#ag4-server-side-agent-api) | Agents and tools | Service or API | Medium | Small to Medium | `idrak serve` |
| AG5 | [Web research helper](#ag5-web-research-helper) | Agents and tools | Desktop or CLI app | Medium | Small to Medium | API only |
| AG6 | [Local models as tools for other assistants](#ag6-local-models-as-tools-for-other-assistants) | Agents and tools | Service or API | Small | Small to Medium | `idrak serve` |
| CD1 | [Repository coding agent](#cd1-repository-coding-agent) | Code tools | Desktop or CLI app | Small | Medium to Large | `idrak agent` |
| CD2 | [Sandboxed build fixer](#cd2-sandboxed-build-fixer) | Code tools | Service or API | Medium | Medium to Large | `idrak agent` |
| CD3 | [Code completion server](#cd3-code-completion-server) | Code tools | Service or API | Medium | Small to Medium | API only |
| CD4 | [Coding benchmark runner](#cd4-coding-benchmark-runner) | Code tools | Desktop or CLI app | Medium | Medium to Large | `idrak data code` |
| CD5 | [Code dataset builder](#cd5-code-dataset-builder) | Code tools | Desktop or CLI app | Small | None | `idrak data code` |
| CD6 | [Prompt and tokenizer inspector](#cd6-prompt-and-tokenizer-inspector) | Code tools | Single-file tool | Small | None | `idrak template`, `idrak tokenize` |
| TR1 | [LoRA fine-tuning studio](#tr1-lora-fine-tuning-studio) | Training and fine-tuning | Desktop or CLI app | Medium | Small to Medium | `idrak tune` |
| TR2 | [Preference tuning pipeline](#tr2-preference-tuning-pipeline) | Training and fine-tuning | Desktop or CLI app | Medium | Small to Medium | `idrak data validate`, `idrak tune` |
| TR3 | [Knowledge distillation workshop](#tr3-knowledge-distillation-workshop) | Training and fine-tuning | Desktop or CLI app | Medium | Small to Large | `idrak distill` |
| TR4 | [Small language model from scratch](#tr4-small-language-model-from-scratch) | Training and fine-tuning | Desktop or CLI app | Large | Tiny to Small | `idrak create`, `idrak data tokenizer`, `idrak data tokens`, `idrak pretrain` |
| TR5 | [Vision-language fine-tuning for documents](#tr5-vision-language-fine-tuning-for-documents) | Training and fine-tuning | Desktop or CLI app | Medium | Medium | `idrak tune init`, `idrak tune` |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | Training and fine-tuning | Desktop or CLI app | Small | None to Medium | `idrak runs compare`, `idrak viz` |
| ML1 | [Tabular predictor builder](#ml1-tabular-predictor-builder) | Model building and classic ML | Desktop or CLI app | Small | Tiny | `idrak predict`, `idrak suggest`, `idrak train` |
| ML2 | [Prediction microservice](#ml2-prediction-microservice) | Model building and classic ML | Service or API | Small | Tiny | `idrak new` |
| ML3 | [Time-series forecaster](#ml3-time-series-forecaster) | Model building and classic ML | Desktop or CLI app | Medium | Tiny | `idrak train` |
| ML4 | [Neural network teaching lab](#ml4-neural-network-teaching-lab) | Model building and classic ML | Desktop or CLI app | Small | Tiny | `idrak demo`, `idrak explain` |
| ML5 | [Network design advisor](#ml5-network-design-advisor) | Model building and classic ML | Desktop or CLI app | Small | Tiny to Small | `idrak suggest` |
| ML6 | [Text classifier on a BERT encoder](#ml6-text-classifier-on-a-bert-encoder) | Model building and classic ML | Service or API | Medium | Tiny to Small | API only |
| RL1 | [Classic-control RL lab](#rl1-classic-control-rl-lab) | Reinforcement learning | Desktop or CLI app | Small | Tiny | `idrak reinforce` |
| RL2 | [Reasoning tuner with verifiable rewards](#rl2-reasoning-tuner-with-verifiable-rewards) | Reinforcement learning | Desktop or CLI app | Large | Small to Medium | `idrak reinforce` |
| RL3 | [Coding-agent RL trainer](#rl3-coding-agent-rl-trainer) | Reinforcement learning | Desktop or CLI app | Large | Small to Medium | `idrak reinforce` |
| RL4 | [Judge-model reward pipeline](#rl4-judge-model-reward-pipeline) | Reinforcement learning | Desktop or CLI app | Medium | Small to Medium | API only |
| RL5 | [Custom simulation environment platform](#rl5-custom-simulation-environment-platform) | Reinforcement learning | Desktop or CLI app | Large | Tiny | API only |
| RL6 | [Feedback-driven assistant tuning](#rl6-feedback-driven-assistant-tuning) | Reinforcement learning | Service or API | Medium | Small to Medium | `idrak reinforce` |
| RL7 | [Bandit testing simulator](#rl7-bandit-testing-simulator) | Reinforcement learning | Single-file tool | Small | Tiny | `idrak reinforce` |
| DC1 | [PDF content extractor](#dc1-pdf-content-extractor) | Documents and PDF | Desktop or CLI app | Small | None | `idrak bench documents` |
| DC2 | [PDF redaction tool](#dc2-pdf-redaction-tool) | Documents and PDF | Desktop or CLI app | Small | None | `idrak data redact` |
| DC3 | [PDF page organizer](#dc3-pdf-page-organizer) | Documents and PDF | Desktop or CLI app | Small | None | API only |
| DC4 | [PDF form filler](#dc4-pdf-form-filler) | Documents and PDF | Service or API | Medium | None | API only |
| DC5 | [PDF signing and verification service](#dc5-pdf-signing-and-verification-service) | Documents and PDF | Service or API | Medium | None | `idrak bench documents` |
| DC6 | [Searchable PDF maker for scans](#dc6-searchable-pdf-maker-for-scans) | Documents and PDF | Desktop or CLI app | Medium | Tiny or Medium | `idrak predict` |
| DC7 | [PDF thumbnailer and renderer](#dc7-pdf-thumbnailer-and-renderer) | Documents and PDF | Single-file tool | Small | None | `idrak bench documents` |
| DC8 | [Report and letter generator](#dc8-report-and-letter-generator) | Documents and PDF | Service or API | Medium | None | API only |
| DC9 | [PDF protection tool](#dc9-pdf-protection-tool) | Documents and PDF | Single-file tool | Small | None | API only |
| IM1 | [Synthetic OCR training-set generator](#im1-synthetic-ocr-training-set-generator) | Imaging, fonts and synthetic data | Desktop or CLI app | Small | None | `idrak data synth`, `idrak data text` |
| IM2 | [Font checker and subsetter](#im2-font-checker-and-subsetter) | Imaging, fonts and synthetic data | Desktop or CLI app | Small | None | `idrak data fonts` |
| IM3 | [Handwriting font maker](#im3-handwriting-font-maker) | Imaging, fonts and synthetic data | Desktop or CLI app | Medium | None | API only |
| IM4 | [Image batch processor](#im4-image-batch-processor) | Imaging, fonts and synthetic data | Single-file tool | Small | None | API only |
| IM5 | [Multilingual text renderer](#im5-multilingual-text-renderer) | Imaging, fonts and synthetic data | Service or API | Medium | None | API only |
| IM6 | [Text corpus generator](#im6-text-corpus-generator) | Imaging, fonts and synthetic data | Single-file tool | Small | None | `idrak data text` |
| VS1 | [Image classifier trainer](#vs1-image-classifier-trainer) | Vision and OCR | Desktop or CLI app | Small | Tiny | `idrak predict`, `idrak train` |
| VS2 | [Object detection pipeline](#vs2-object-detection-pipeline) | Vision and OCR | Desktop or CLI app | Large | Tiny to Small | `idrak train` |
| VS3 | [Semantic segmentation tool](#vs3-semantic-segmentation-tool) | Vision and OCR | Desktop or CLI app | Medium | Tiny | `idrak predict`, `idrak train` |
| VS4 | [Text-line OCR engine](#vs4-text-line-ocr-engine) | Vision and OCR | Desktop or CLI app | Medium | Tiny | `idrak predict`, `idrak train` |
| VS5 | [Page reader with a vision-language model](#vs5-page-reader-with-a-vision-language-model) | Vision and OCR | Desktop or CLI app | Small | Medium | `idrak chat`, `idrak run` |
| VS6 | [Visual question-answering API](#vs6-visual-question-answering-api) | Vision and OCR | Service or API | Medium | Medium | `idrak serve` |
| VS7 | [From-scratch vision-language model](#vs7-from-scratch-vision-language-model) | Vision and OCR | Desktop or CLI app | Large | Small to Medium | `idrak create init`, `idrak create`, `idrak pretrain` |
| VS8 | [Mark and region reader](#vs8-mark-and-region-reader) | Vision and OCR | Desktop or CLI app | Medium | Tiny | `idrak train` |
| AU1 | [Meeting and lecture transcriber](#au1-meeting-and-lecture-transcriber) | Audio and speech | Desktop or CLI app | Small | Tiny to Medium | `idrak transcribe` |
| AU2 | [Live captioning](#au2-live-captioning) | Audio and speech | Desktop or CLI app | Small | Tiny to Small | `idrak transcribe` |
| AU3 | [Article read-aloud](#au3-article-read-aloud) | Audio and speech | Desktop or CLI app | Small | Tiny | `idrak speak` |
| AU4 | [Consented voice cloning](#au4-consented-voice-cloning) | Audio and speech | Desktop or CLI app | Medium | Tiny to Small | `idrak speak`, `idrak voice add` |
| AU5 | [Custom voice fine-tuning](#au5-custom-voice-fine-tuning) | Audio and speech | Desktop or CLI app | Medium | Tiny | `idrak voice train` |
| AU6 | [Speech recognition fine-tuning](#au6-speech-recognition-fine-tuning) | Audio and speech | Desktop or CLI app | Medium | Tiny to Small | `idrak pretrain` |
| AU7 | [Podcast and voice cleanup studio](#au7-podcast-and-voice-cleanup-studio) | Audio and speech | Desktop or CLI app | Small | None to Tiny | `idrak audio process`, `idrak audio processors` |
| AU8 | [Speech dataset preparation tool](#au8-speech-dataset-preparation-tool) | Audio and speech | Desktop or CLI app | Small | None to Tiny | `idrak data audio`, `idrak data mel` |
| AU9 | [Small on-device speech recognizer](#au9-small-on-device-speech-recognizer) | Audio and speech | Desktop or CLI app | Large | Tiny | `idrak create init`, `idrak pretrain` |
| AU10 | [Voice assistant](#au10-voice-assistant) | Audio and speech | Desktop or CLI app | Medium | Tiny to Medium | API only |
| AU11 | [Audio-language chat](#au11-audio-language-chat) | Audio and speech | Desktop or CLI app | Large | Small to Medium | `idrak chat`, `idrak create init`, `idrak pretrain` |
| DS1 | [Dataset assembly pipeline](#ds1-dataset-assembly-pipeline) | Data and datasets | Desktop or CLI app | Small | None | `idrak data mix`, `idrak data` |
| DS2 | [Chat-data converter and validator](#ds2-chat-data-converter-and-validator) | Data and datasets | Single-file tool | Small | None | `idrak data convert`, `idrak data validate` |
| DS3 | [Tokenizer and token-file builder](#ds3-tokenizer-and-token-file-builder) | Data and datasets | Desktop or CLI app | Small | None | `idrak data tokenizer`, `idrak data tokens` |
| DS4 | [Dataset quality report](#ds4-dataset-quality-report) | Data and datasets | Desktop or CLI app | Small | None | `idrak data dedupe`, `idrak data stats` |
| DS5 | [Annotation format converter](#ds5-annotation-format-converter) | Data and datasets | Single-file tool | Small | None | API only |
| DS6 | [Teacher-labelled dataset generator](#ds6-teacher-labelled-dataset-generator) | Data and datasets | Desktop or CLI app | Medium | Medium to Large | `idrak distill` |
| SV1 | [OpenAI-compatible local model server](#sv1-openai-compatible-local-model-server) | Serving and APIs | Service or API | Small | Small to Large | `idrak api`, `idrak serve` |
| SV2 | [Team model gateway](#sv2-team-model-gateway) | Serving and APIs | Service or API | Medium | Small to Large | `idrak serve`, `idrak server keys add` |
| SV3 | [Browser chat page](#sv3-browser-chat-page) | Serving and APIs | Service or API | Small | Small to Medium | `idrak ui` |
| SV4 | [Embedding API](#sv4-embedding-api) | Serving and APIs | Service or API | Small | Tiny to Small | `idrak embed` |
| SV5 | [Custom ASP.NET Core app with the engine](#sv5-custom-aspnet-core-app-with-the-engine) | Serving and APIs | Service or API | Medium | Tiny to Medium | `idrak new` |
| SV6 | [ONNX model serving](#sv6-onnx-model-serving) | Serving and APIs | Service or API | Medium | Tiny to Small | `idrak onnx check` |
| SV7 | [Schema-constrained JSON API](#sv7-schema-constrained-json-api) | Serving and APIs | Service or API | Large | Small to Medium | needs a capability not built yet; `idrak run` |
| CL1 | [Cluster planner and simulator](#cl1-cluster-planner-and-simulator) | Cluster and distributed | Multi-machine platform | Medium | Tiny to Medium | `idrak cluster init`, `idrak cluster inspect`, `idrak cluster sim` |
| CL2 | [Multi-machine data-parallel training](#cl2-multi-machine-data-parallel-training) | Cluster and distributed | Multi-machine platform | Large | Small to Medium | `idrak cluster start`, `idrak tune` |
| CL3 | [Pipeline-parallel pre-training](#cl3-pipeline-parallel-pre-training) | Cluster and distributed | Multi-machine platform | Large | Medium to Large | `idrak pretrain` |
| CL4 | [Fault-tolerance testbed](#cl4-fault-tolerance-testbed) | Cluster and distributed | Multi-machine platform | Medium | Tiny to Small | `idrak cluster replay`, `idrak cluster sim`, `idrak cluster ui` |
| CL5 | [Link benchmark and calibration](#cl5-link-benchmark-and-calibration) | Cluster and distributed | Multi-machine platform | Small | None | `idrak cluster bench`, `idrak cluster calibrate` |
| CL6 | [Multi-host serving tier](#cl6-multi-host-serving-tier) | Cluster and distributed | Multi-machine platform | Large | Large | needs a capability not built yet |
| MB1 | [On-device chat app](#mb1-on-device-chat-app) | Mobile and desktop apps | Mobile app | Medium | Small to Medium | API only |
| MB2 | [Offline voice notes](#mb2-offline-voice-notes) | Mobile and desktop apps | Mobile app | Medium | Tiny to Small | API only |
| MB3 | [Phone document scanner](#mb3-phone-document-scanner) | Mobile and desktop apps | Mobile app | Medium | Small to Medium | API only |
| MB4 | [Read-aloud app](#mb4-read-aloud-app) | Mobile and desktop apps | Mobile app | Medium | Tiny | API only |
| MB5 | [Field audio recorder with live cleanup](#mb5-field-audio-recorder-with-live-cleanup) | Mobile and desktop apps | Mobile app | Medium | None to Tiny | API only |
| MB6 | [Desktop AI workbench](#mb6-desktop-ai-workbench) | Mobile and desktop apps | Desktop or CLI app | Medium | Tiny to Medium | API only |
| PF1 | [Device health checker](#pf1-device-health-checker) | Devices, benchmarking and profiling | Desktop or CLI app | Small | None or Small | `idrak check`, `idrak devices`, `idrak doctor` |
| PF2 | [Model benchmark suite](#pf2-model-benchmark-suite) | Devices, benchmarking and profiling | Desktop or CLI app | Small | Small to Large | `idrak bench documents`, `idrak bench` |
| PF3 | [Inference and training profiler](#pf3-inference-and-training-profiler) | Devices, benchmarking and profiling | Desktop or CLI app | Small | Small to Medium | `idrak profile`, `idrak trace` |
| PF4 | [Model memory planner](#pf4-model-memory-planner) | Devices, benchmarking and profiling | Single-file tool | Small | Small to Large | `idrak memory` |
| PF5 | [Custom kernel development kit](#pf5-custom-kernel-development-kit) | Devices, benchmarking and profiling | Desktop or CLI app | Large | None | `idrak kernels dump`, `idrak kernels` |
| PF6 | [Telemetry exporter](#pf6-telemetry-exporter) | Devices, benchmarking and profiling | Service or API | Medium | None | `idrak serve` |
| PF7 | [Android device bring-up](#pf7-android-device-bring-up) | Devices, benchmarking and profiling | Desktop or CLI app | Small | None | `idrak report`, `idrak setup android` |
| IX1 | [ONNX converter with verification](#ix1-onnx-converter-with-verification) | Interchange and packaging | Desktop or CLI app | Small | Tiny to Small | `idrak onnx check`, `idrak onnx export`, `idrak onnx import` |
| IX2 | [Model format converter](#ix2-model-format-converter) | Interchange and packaging | Single-file tool | Small | Small to Large | `idrak convert`, `idrak merge` |
| IX3 | [Model cache manager](#ix3-model-cache-manager) | Interchange and packaging | Desktop or CLI app | Small | None | `idrak alias set`, `idrak pull`, `idrak search` |
| IX4 | [Deployment packager](#ix4-deployment-packager) | Interchange and packaging | Single-file tool | Small | Tiny to Small | `idrak package` |
| IX5 | [Checkpoint diff tool](#ix5-checkpoint-diff-tool) | Interchange and packaging | Single-file tool | Small | Small to Medium | `idrak diff` |
| EX1 | [New model family plug-in](#ex1-new-model-family-plug-in) | Library extension and conformance | Desktop or CLI app | Large | Small to Large | `idrak new` |
| EX2 | [Conformance suite for an implementation](#ex2-conformance-suite-for-an-implementation) | Library extension and conformance | Desktop or CLI app | Medium | None | API only |
| EX3 | [Audio processor or image transform plug-in](#ex3-audio-processor-or-image-transform-plug-in) | Library extension and conformance | Desktop or CLI app | Small | None | `idrak audio processors` |
| EX4 | [New device backend](#ex4-new-device-backend) | Library extension and conformance | Desktop or CLI app | Large | None | `idrak kernels` |
| EX5 | [Dataset source or format plug-in](#ex5-dataset-source-or-format-plug-in) | Library extension and conformance | Desktop or CLI app | Small | None | API only |
| PL1 | [Text-to-image generator](#pl1-text-to-image-generator) | Planned capabilities | Desktop or CLI app | Large | Small to Medium | needs a capability not built yet |
| PL2 | [Audio and music generation by diffusion](#pl2-audio-and-music-generation-by-diffusion) | Planned capabilities | Desktop or CLI app | Large | Small to Medium | needs a capability not built yet |
| PL3 | [Video captioning and frame analysis](#pl3-video-captioning-and-frame-analysis) | Planned capabilities | Desktop or CLI app | Large | Medium | needs a capability not built yet |
| PL4 | [Office document reader and converter](#pl4-office-document-reader-and-converter) | Planned capabilities | Desktop or CLI app | Large | None | needs a capability not built yet |
| PL5 | [iPhone and Mac app on Apple hardware](#pl5-iphone-and-mac-app-on-apple-hardware) | Planned capabilities | Mobile app | Large | Small to Medium | needs a capability not built yet |
| PL6 | [Typesetting QA against HarfBuzz](#pl6-typesetting-qa-against-harfbuzz) | Planned capabilities | Desktop or CLI app | Medium | None | needs a capability not built yet; `idrak data fonts` |
| PL7 | [Shared application starter kit](#pl7-shared-application-starter-kit) | Planned capabilities | Desktop or CLI app | Medium | None | needs a capability not built yet |

### What each application runs on and uses

| ID | Devices | Packages |
|---|---|---|
| TX1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins`, `Idrak`, `Idrak.Data`, `Idrak.Gpu`, `Idrak.Abstraction` |
| TX2 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins`, `Idrak`, `Idrak.Gpu` |
| TX3 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Text.Plugins`, `Idrak.Text`, `Idrak.AspNetCore` |
| TX4 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Text.Plugins`, `Idrak.Abstraction` |
| TX5 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins`, `Idrak` |
| TX6 | CPU, CUDA, Vulkan, HIP | `Idrak`, `Idrak.Text.Plugins`, `Idrak.Gpu` |
| TX7 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins`, `Idrak.Data` |
| TX8 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins` |
| TX9 | CPU, CUDA, Vulkan, HIP | `Idrak`, `Idrak.Abstraction`, `Idrak.Text.Plugins` |
| RS1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins`, `Idrak.Abstraction` |
| RS2 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Abstraction`, `Idrak.Text.Plugins`, `Idrak.AspNetCore` |
| RS3 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak`, `Idrak.Text.Plugins`, `Idrak.Data` |
| RS4 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak`, `Idrak.Text.Plugins` |
| RS5 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Abstraction.Testing` |
| RS6 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Data`, `Idrak.Text`, `Idrak.Text.Plugins` |
| AG1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Abstraction`, `Idrak.Text`, `Idrak.Text.Plugins` |
| AG2 | CPU (Windows, Linux, macOS, Android) | `Idrak.Mcp`, `Idrak.Abstraction` |
| AG3 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Mcp`, `Idrak.Text`, `Idrak.Text.Plugins` |
| AG4 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak.Abstraction`, `Idrak.Text` |
| AG5 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Text`, `Idrak.Text.Plugins` |
| AG6 | CPU, CUDA, Vulkan, HIP | `Idrak.Mcp`, `Idrak`, `Idrak.Text` |
| CD1 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Text.Plugins` |
| CD2 | CPU, CUDA, Vulkan, HIP | `Idrak.Reinforcement.Plugins`, `Idrak.Text`, `Idrak.Text.Plugins` |
| CD3 | CPU, CUDA, Vulkan, HIP | `Idrak.Abstraction`, `Idrak.Text.Plugins`, `Idrak`, `Idrak.AspNetCore` |
| CD4 | CPU, CUDA, Vulkan, HIP | `Idrak.Reinforcement.Plugins`, `Idrak.Text`, `Idrak.Data` |
| CD5 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Text.Plugins`, `Idrak.Reinforcement.Plugins` |
| CD6 | CPU (Windows, Linux, macOS, Android) | `Idrak.Text`, `Idrak`, `Idrak.Abstraction` |
| TR1 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Data`, `Idrak`, `Idrak.Text.Plugins` |
| TR2 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Data` |
| TR3 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Text.Plugins` |
| TR4 | CPU, CUDA, Vulkan, HIP | `Idrak`, `Idrak.Text`, `Idrak.Text.Plugins` |
| TR5 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Vision.Plugins`, `Idrak.Imaging` |
| TR6 | CPU (Windows, Linux, macOS, Android) | `Idrak`, `Idrak.Abstraction` |
| ML1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Data` |
| ML2 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak` |
| ML3 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Gpu` |
| ML4 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Abstraction` |
| ML5 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Abstraction` |
| ML6 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Text.Plugins`, `Idrak.Text` |
| RL1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Reinforcement`, `Idrak.Reinforcement.Plugins` |
| RL2 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Reinforcement`, `Idrak.Text.Plugins` |
| RL3 | CPU, CUDA, Vulkan, HIP | `Idrak.Reinforcement.Plugins`, `Idrak.Text`, `Idrak.Reinforcement` |
| RL4 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Reinforcement` |
| RL5 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Abstraction`, `Idrak.Reinforcement`, `Idrak.Abstraction.Testing` |
| RL6 | CPU, CUDA, Vulkan, HIP | `Idrak.Abstraction`, `Idrak.Reinforcement`, `Idrak.Text` |
| RL7 | CPU (Windows, Linux, macOS, Android) | `Idrak.Reinforcement.Plugins`, `Idrak.Reinforcement` |
| DC1 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Abstraction` |
| DC2 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Abstraction` |
| DC3 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data` |
| DC4 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Abstraction`, `Idrak.Imaging` |
| DC5 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Abstraction` |
| DC6 | CPU, CUDA, Vulkan, HIP | `Idrak.Data`, `Idrak.Vision`, `Idrak.Vision.Plugins`, `Idrak.Text` |
| DC7 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Imaging` |
| DC8 | CPU (Windows, Linux, macOS, Android) | `Idrak.Imaging`, `Idrak.Data` |
| DC9 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data` |
| IM1 | CPU (Windows, Linux, macOS, Android) | `Idrak.Text`, `Idrak.Imaging`, `Idrak.Data` |
| IM2 | CPU (Windows, Linux, macOS, Android) | `Idrak.Imaging`, `Idrak.Imaging.Plugins` |
| IM3 | CPU (Windows, Linux, macOS, Android) | `Idrak.Imaging`, `Idrak.Abstraction`, `Idrak.Abstraction.Testing` |
| IM4 | CPU (Windows, Linux, macOS, Android) | `Idrak.Imaging`, `Idrak.Abstraction` |
| IM5 | CPU (Windows, Linux, macOS, Android) | `Idrak.Imaging` |
| IM6 | CPU (Windows, Linux, macOS, Android) | `Idrak.Text` |
| VS1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Imaging`, `Idrak.Vision` |
| VS2 | CPU, CUDA, Vulkan, HIP | `Idrak.Vision`, `Idrak.Data`, `Idrak` |
| VS3 | CPU, CUDA, Vulkan, HIP | `Idrak.Vision`, `Idrak` |
| VS4 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Vision`, `Idrak.Vision.Plugins`, `Idrak.Abstraction`, `Idrak.Text` |
| VS5 | CPU, CUDA, Vulkan, HIP | `Idrak.Text`, `Idrak.Vision.Plugins`, `Idrak.Imaging` |
| VS6 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak.Text`, `Idrak.Vision.Plugins` |
| VS7 | CPU, CUDA, Vulkan, HIP | `Idrak.Vision.Plugins`, `Idrak.Text`, `Idrak`, `Idrak.Vision` |
| VS8 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Vision`, `Idrak` |
| AU1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU2 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU3 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU4 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU5 | CPU, CUDA, Vulkan, HIP | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU6 | CPU, CUDA, Vulkan, HIP | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU7 | CPU (Windows, Linux, macOS, Android) | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU8 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU9 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins` |
| AU10 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Audio`, `Idrak.Audio.Plugins`, `Idrak.Text`, `Idrak.Text.Plugins` |
| AU11 | CPU, CUDA, Vulkan, HIP | `Idrak.Audio`, `Idrak.Audio.Plugins`, `Idrak.Text` |
| DS1 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data` |
| DS2 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data` |
| DS3 | CPU (Windows, Linux, macOS, Android) | `Idrak` |
| DS4 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak` |
| DS5 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak.Abstraction.Testing` |
| DS6 | CPU, CUDA, Vulkan, HIP | `Idrak.Text` |
| SV1 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak`, `Idrak.Text`, `Idrak.Text.Plugins` |
| SV2 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak`, `Idrak.Abstraction` |
| SV3 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak.Cli` |
| SV4 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak.Text`, `Idrak.Abstraction` |
| SV5 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak`, `Idrak.Text` |
| SV6 | CPU (Windows, Linux, macOS, Android); Idrak's import on CUDA, Vulkan, HIP | `Idrak.Onnx.Runtime`, `Idrak`, `Idrak.AspNetCore` |
| SV7 | CPU, CUDA, Vulkan, HIP | `Idrak.AspNetCore`, `Idrak.Text` |
| CL1 | CPU, CUDA, Vulkan, HIP | `Idrak.Cluster`, `Idrak.Network`, `Idrak.Abstraction` |
| CL2 | CPU, CUDA, Vulkan, HIP | `Idrak.Network`, `Idrak.Cluster`, `Idrak`, `Idrak.Text` |
| CL3 | CPU, CUDA, Vulkan, HIP | `Idrak`, `Idrak.Network`, `Idrak.Abstraction`, `Idrak.Text` |
| CL4 | CPU, CUDA, Vulkan, HIP | `Idrak.Cluster` |
| CL5 | CPU, CUDA, Vulkan, HIP | `Idrak.Network`, `Idrak.Cluster` |
| CL6 | CPU, CUDA, Vulkan, HIP | `Idrak`, `Idrak.Network`, `Idrak.AspNetCore` |
| MB1 | Android (CPU, Vulkan) | `Idrak.Maui`, `Idrak.Text`, `Idrak.Text.Plugins`, `Idrak.Gpu` |
| MB2 | Android (CPU, Vulkan) | `Idrak.Maui`, `Idrak.Audio`, `Idrak.Audio.Plugins` |
| MB3 | Android (CPU, Vulkan) | `Idrak.Maui`, `Idrak.Text`, `Idrak.Vision.Plugins` |
| MB4 | Android (CPU, Vulkan) | `Idrak.Maui`, `Idrak.Audio`, `Idrak.Audio.Plugins` |
| MB5 | Android (CPU, Vulkan) | `Idrak.Maui`, `Idrak.Audio`, `Idrak.Audio.Plugins` |
| MB6 | CPU, CUDA, Vulkan, HIP (Windows) | `Idrak.Maui`, `Idrak.Cli.Commands`, `Idrak.Gpu` |
| PF1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Abstraction`, `Idrak.Gpu`, `Idrak` |
| PF2 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Abstraction` |
| PF3 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Abstraction`, `Idrak` |
| PF4 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Abstraction` |
| PF5 | CPU, CUDA, Vulkan, HIP | `Idrak.Gpu`, `Idrak.Abstraction` |
| PF6 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Abstraction`, `Idrak.AspNetCore` |
| PF7 | Android (CPU, Vulkan) | `Idrak.Cli.Commands` |
| IX1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Onnx.Runtime` |
| IX2 | CPU, CUDA, Vulkan, HIP, Android | `Idrak` |
| IX3 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data`, `Idrak` |
| IX4 | CPU (Windows, Linux, macOS, Android) | `Idrak` |
| IX5 | CPU (Windows, Linux, macOS, Android) | `Idrak` |
| EX1 | CPU, CUDA, Vulkan, HIP, Android | `Idrak`, `Idrak.Abstraction`, `Idrak.Abstraction.Testing` |
| EX2 | CPU (Windows, Linux, macOS, Android) | `Idrak.Abstraction.Testing` |
| EX3 | CPU (Windows, Linux, macOS, Android) | `Idrak.Audio`, `Idrak.Abstraction`, `Idrak.Abstraction.Testing` |
| EX4 | the new device, with the CPU as fallback | `Idrak.Abstraction` |
| EX5 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data` |
| PL1 | CPU, CUDA, Vulkan, HIP | `Idrak.Diffusion`, `Idrak.Diffusion.Plugins` |
| PL2 | CPU, CUDA, Vulkan, HIP | `Idrak.Diffusion`, `Idrak.Audio` |
| PL3 | CPU, CUDA, Vulkan, HIP | `Idrak.Video`, `Idrak.Video.Plugins`, `Idrak.Vision.Plugins` |
| PL4 | CPU (Windows, Linux, macOS, Android) | `Idrak.Data.Plugins`, `Idrak.Data` |
| PL5 | CPU only today (macOS); iOS not targeted | `Idrak.CoreML`, `Idrak.Maui` |
| PL6 | CPU (Windows, Linux, macOS, Android) | `Idrak.HarfBuzz`, `Idrak.Imaging` |
| PL7 | CPU, CUDA, Vulkan, HIP, Android | `Idrak.Extensions`, `Idrak.Maui` |

## Text and chat

Generation, chat and classification with the language families of Idrak.Text.Plugins, on the user's own devices.

### TX1. Local chat assistant

A private assistant that chats with a model on the user's own machine, streamed, with a saved history.

- **Features:** streamed answers with tokens per second; the model's own chat template and reasoning switch (`--think`, `--no-think`); conversation history kept in a file and reloaded; files and images added to a message; slash commands to change sampling mid-chat.
- **Scope:** Desktop or CLI app. **Size:** Small: the `chat` command already is this application; a custom front end only wraps `Conversation`.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `PretrainedModelExtensions.CreateChat`, `ChatGenerator`, `Conversation`, `JinjaChatTemplate.Reader`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
  - `Idrak`: `PretrainedModel.Load`, `ModelSource`
  - `Idrak.Data`: `HuggingFaceModels.Source` (model ids)
  - `Idrak.Gpu`: `BuiltInDevices.All`
  - `Idrak.Abstraction`: `GenerationOptions`, `KeyValueLayouts`
- **Starting point:**
  - [`idrak chat`](cli.md#idrak-chat): `idrak c qwen -d vulkan:0 -s "Answer briefly." --history talk.json`

### TX2. Batch content generator

Writes many texts at once (product descriptions, newsletter drafts, replies) from a file of prompts, resumable.

- **Features:** prompts from JSON Lines (plain prompts or chat messages); answers appended as each group finishes, so a stopped run resumes; batched decoding on the device; per-answer token counts and speed.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak batch` reads the prompts and writes the answers; the application adds its prompt templates.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `ChatGenerator.StreamBatch`, `ChatBatch`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
  - `Idrak`: `TextGenerator.GenerateBatch`
  - `Idrak.Gpu`: devices
- **Starting point:**
  - [`idrak batch`](cli.md#idrak-batch): `idrak batch qwen -i prompts.jsonl -o answers.jsonl --batch-size 16 --temperature 0`

### TX3. Summarizer and rewriter with an encoder-decoder

Summarizes or rewrites text with a T5 or mT5 model and beam search.

- **Features:** beam search with length penalty and early stopping; a text-in, text-out API (`/v1/completions`) for other programs; batch use over files.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak run` already decodes encoder-decoders with `--beams`; serving it is one `serve` command.
- **Model size:** Small; T5, mT5 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `PretrainedSeq2SeqModel`, `Seq2SeqGenerator`, `BeamSearch`
  - `Idrak.Text.Plugins`: the `T5` family
  - `Idrak.Text`: `GenerativeModels.Seq2SeqModel` (engine kind `seq2seq`)
  - `Idrak.AspNetCore`: `MapCompletionsApi` with `TextDefaults`
- **Starting point:**
  - [`idrak run`](cli.md#idrak-run): `idrak run ./encoder-decoder "translate English to German: The house is wonderful." --beams 4`

### TX4. Text continuation and writing aid

Continues a draft as written (no chat template), for story starts, email openings or boilerplate.

- **Features:** raw continuation of a prompt or of piped text; seeded sampling for repeatable drafts; token counts and speed.
- **Scope:** Single-file tool. **Size:** Small: `idrak complete` is the whole loop; an editor integration only streams its output.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `TextGenerator.Stream`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
  - `Idrak.Abstraction`: `GenerationOptions`, `TokenSampler`
- **Starting point:**
  - [`idrak complete`](cli.md#idrak-complete): `idrak complete ./model.gguf "Once upon a time" --max-tokens 100 --seed 1`

### TX5. Model comparison workbench

Answers the same prompt with two models or two settings side by side, to pick a model for a product.

- **Features:** one model in memory at a time; the same seed and sampling for both; separate key/value cache formats for each side; speed shown beside each answer.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak compare` does it for one prompt; a workbench loops it over a prompt set and stores the results.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `ChatGenerator`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
  - `Idrak`: `PretrainedModel.Load`
- **Starting point:**
  - [`idrak compare`](cli.md#idrak-compare): `idrak compare Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B "Explain recursion in one paragraph"`

### TX6. Large-model chat on a modest machine

Runs a model larger than device memory by splitting layers between the device and the CPU and keeping cold mixture-of-experts experts in host memory.

- **Features:** weight placement `split`, `stream` or `auto` by measured memory; expert placement `offload` for Mixtral and Qwen MoE models; quantized GGUF weights kept in their stored type; a memory estimate before loading.
- **Scope:** Desktop or CLI app. **Size:** Medium: the placements exist; the application chooses them per machine and keeps the user informed of memory.
- **Model size:** Medium to Large; Mixtral, Qwen2-MoE, Qwen3-MoE, large Llama and Gemma checkpoints (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak`: `PretrainedOptions.WeightPlacement`, `DeviceLayers`, `ExpertPlacement`, `BuiltInTypes`, `ModelMemory`
  - `Idrak.Text.Plugins`: `Mistral` (Mixtral), `Qwen` (Qwen2-MoE, Qwen3-MoE)
  - `Idrak.Gpu`: offloading on CUDA and HIP
- **Starting point:**
  - [`idrak memory`](cli.md#idrak-memory): `idrak memory Qwen/Qwen3-8B --context 32768 -d vulkan:0`
  - [`idrak run`](cli.md#idrak-run): `idrak run MODEL "Summarize this report." -i report.txt --device-layers 20 --moe-experts offload`
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve MODEL --device-layers 20 --moe-experts offload`
- **Note:** Host offloading is on CUDA and HIP; on Vulkan the split placement is the route.

### TX7. Zero-shot text classifier

Sorts support tickets, reviews or emails into a fixed set of labels by scoring each label as the model's answer, with nothing generated.

- **Features:** labels given as a list or read from the data; accuracy and recall per label on held-out rows; one forward pass per label, no sampling.
- **Scope:** Desktop or CLI app. **Size:** Small: the scorer exists and `tune evaluate --choices` reports it; the application maps rows to prompts.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `AnswerScorer.Choose`, `ChatEvaluation`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
  - `Idrak.Data`: `DatasetRows` for the input rows
- **Starting point:**
  - [`idrak tune`](cli.md#idrak-tune): `idrak tune evaluate MODEL tickets.jsonl --choices auto`

### TX8. Email-to-JSON extractor

Pulls structured fields (names, dates, amounts, contact details) out of emails or notes as JSON checked against a schema.

- **Features:** the schema given to the model as an instruction; the answer checked against the schema; a failed check exits with 1; lenient JSON repair for almost-valid answers; batch mode over a folder.
- **Scope:** Single-file tool. **Size:** Small: `idrak run --schema` asks for and checks the JSON; batching is a loop.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `ChatGenerator`, `JsonRepairs` (`lenient`)
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
- **Starting point:**
  - [`idrak run`](cli.md#idrak-run): `idrak run qwen "Extract the name and age: Sara is 31." --schema person.json`
- **Note:** The answer is checked after generation; decoding is not constrained to the schema (generation hooks for structured output are not built yet).

### TX9. Faster chat with a draft model

Speeds up a large model's answers with speculative decoding: a small model of the same vocabulary drafts tokens that the large one verifies.

- **Features:** a draft model and a number of draft tokens per step; the vocabulary compatibility check before use; the same answers as the large model alone.
- **Scope:** Desktop or CLI app. **Size:** Medium: the decoding exists in the API but no command exposes it, so the application wires both models itself.
- **Model size:** Small to Large; two sizes of one family, such as Qwen3 0.6B drafting for Qwen3 8B (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak`: `TextGenerator.StartDraft`
  - `Idrak.Abstraction`: `IDraftModel`, `IDraftSession`, `SpeculativeDecoding`, `GenerationOptions.Draft`, `DraftTokens`
  - `Idrak.Text.Plugins`: two sizes of one family
- **Starting point:** API only (no command does part of it yet).

## Retrieval and search

Keyword, vector and hybrid search, reranking and question answering with citations (Idrak.Text's retrieval).

### RS1. Document Q&A over a folder

Answers questions from a team's notes, manuals or wiki pages, citing the passages it used.

- **Features:** keyword (BM25) or hybrid index of a folder of text files; passages numbered and shown to the chat model; citations `[n]` listed after the answer; JSON output for other tools.
- **Scope:** Desktop or CLI app. **Size:** Small: `rag index` and `rag ask` are the whole pipeline; a front end shows the citations.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `Chunker`, `RetrievalIndex`, `Bm25Index`, `TextEncoder`, `Rag`, `RagPipeline`
  - `Idrak.Text.Plugins`: the chat model's family
  - `Idrak.Abstraction`: `VectorIndex`
- **Starting point:**
  - [`idrak rag index`](cli.md#idrak-rag-index): `idrak rag index ./docs -o docs.idx -m org/model --chunk 120 --overlap 20`
  - [`idrak rag ask`](cli.md#idrak-rag-ask): `idrak rag ask "How do I reset?" --index docs.idx -m org/model --no-think`

### RS2. Hybrid search service

A search API over a company's articles that fuses keyword and vector results.

- **Features:** BM25 and embedding search fused by reciprocal rank; metadata filters in the vector store; the index saved and loaded (`idrak-retrieval/1`); an HTTP endpoint for the search box.
- **Scope:** Service or API. **Size:** Medium: the index exists; the service adds ingestion, an endpoint and index refreshes.
- **Model size:** Tiny to Small; BERT, T5 encoders (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `RetrievalIndexBuilder` (`Bm25`, `Embeddings`, `Fusion`), `TextEncoder`
  - `Idrak.Abstraction`: `IVectorStore`, `InMemoryVectorStore`
  - `Idrak.Text.Plugins`: `Bert` or `T5` encoders
  - `Idrak.AspNetCore`: an endpoint of the app's own, or `MapCompletionsApi` embeddings
- **Starting point:**
  - [`idrak rag search`](cli.md#idrak-rag-search): `idrak rag search "install on Android" --index docs.idx --top 10 -j`

### RS3. Custom embedding model trainer

Trains a sentence encoder on a company's own question and passage pairs so search finds its vocabulary.

- **Features:** contrastive training with in-batch negatives; mean, first or max pooling; the trained encoder used by the index and the embeddings API.
- **Scope:** Desktop or CLI app. **Size:** Medium: training is one call; the work is building good pairs and evaluating the search.
- **Model size:** Tiny to Small; BERT (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `TextEncoder.Train`
  - `Idrak`: `PretrainedEncoderModel`, `Trainer` pieces
  - `Idrak.Text.Plugins`: `Bert`
  - `Idrak.Data`: `DatasetRows` for the pairs
- **Starting point:**
  - [`idrak rag eval`](cli.md#idrak-rag-eval): `idrak rag eval --index docs.idx --questions questions.jsonl --top 10 -j`

### RS4. Reranking search pipeline

Reorders the first search results with a cross-encoder that reads the query and each passage together.

- **Features:** a first stage from BM25 or vectors; a cross-encoder score per passage; the reranker plugged into `Rag`.
- **Scope:** Service or API. **Size:** Medium: `CrossEncoder` wraps any module; the application loads a BERT classifier as that module.
- **Model size:** Tiny to Small; BERT (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `CrossEncoder`, `IReranker`, `RagBuilder.Rerank`
  - `Idrak`: `PretrainedEncoderModel` with the `sequence-classification` head
  - `Idrak.Text.Plugins`: `Bert`
- **Starting point:** API only (no command does part of it yet).
- **Note:** There is no loader for pretrained rerankers by name; a BERT sequence-classification checkpoint is wrapped by hand.

### RS5. Retrieval quality harness

Measures how often search finds the right passage for a list of known questions, before and after a change.

- **Features:** questions with their expected document or passage; hit rates at several depths; JSON reports to compare runs.
- **Scope:** Desktop or CLI app. **Size:** Small: `rag eval` computes it; the harness keeps the history.
- **Model size:** None to Small; BERT, T5 encoders or a decoder's hidden states.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `RetrievalIndex`
  - `Idrak.Abstraction.Testing`: `Conformance.CheckKeywordIndex` for an index of one's own
- **Starting point:**
  - [`idrak rag eval`](cli.md#idrak-rag-eval): `idrak rag eval --index docs.idx --questions questions.jsonl`

### RS6. PDF knowledge base

Indexes a library of PDF reports and manuals and answers questions with page citations.

- **Features:** text read from PDFs in reading order; chunks keep their file and page; answers cite the page; encrypted files opened with their password.
- **Scope:** Service or API. **Size:** Medium: reading and retrieval exist; the application joins them and keeps page numbers in each chunk.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Data`: `DocumentFiles.Open`, `IDocument.ReadPage`
  - `Idrak.Text`: `Chunker`, `RetrievalIndex`, `Rag`
  - `Idrak.Text.Plugins`: the chat and encoder families
- **Starting point:**
  - [`idrak rag index`](cli.md#idrak-rag-index): `idrak rag index ./docs -o docs.idx`
- **Note:** `rag index` reads text files; PDF pages are read with the API (document chunking for retrieval is not built yet).

## Agents and tools

Models that call functions: C# tools, MCP servers and server-side tool rounds.

### AG1. Tool-using assistant with C# tools

An assistant that calls the business's own functions (look up an order, check stock, book a room) written as C# methods.

- **Features:** tools declared with `[Tool]` methods in an assembly; arguments validated against each tool's schema; allow rules, approvals and timeouts; every call tested once before use.
- **Scope:** Desktop or CLI app. **Size:** Small: `chat --tools` and `tools test` already load a tools assembly.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Abstraction`: `Tool`, `[Tool]`, `ToolRegistry`, `IToolProvider`, `ToolProviders.FromMethods`
  - `Idrak.Text`: `Conversation` (tools run automatically)
  - `Idrak.Text.Plugins`: tool-call formats per family
- **Starting point:**
  - [`idrak tools test`](cli.md#idrak-tools-test): `idrak tools test ./MyTools.dll`
  - [`idrak chat`](cli.md#idrak-chat): `idrak chat qwen --tools ./MyTools.dll`

### AG2. MCP tool server for in-house tools

Serves a team's C# tools to any MCP client (desktop assistants, IDEs) over stdio or HTTP.

- **Features:** stdio for one client, HTTP with a bearer token for many; sessions with idle limits; cancellation passed to the tool; telemetry and a profile of requests.
- **Scope:** Service or API. **Size:** Small: `idrak mcp serve TOOLS.dll` is the server.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Mcp`: `McpHost.StartAsync`, `McpTools.ServerTools`, `McpHostOptions`
  - `Idrak.Abstraction`: `ToolRegistry`, `IToolProvider`
- **Starting point:**
  - [`idrak mcp serve`](cli.md#idrak-mcp-serve): `idrak mcp serve ./MyTools.dll --list --json`

### AG3. MCP-connected local assistant

A local chat model that uses the tools of existing MCP servers (file systems, calendars, issue trackers).

- **Features:** several MCP servers at once, by URL or by the command that starts them; bearer tokens for HTTP servers; tools listed and called inside the conversation.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak chat --mcp` connects the servers; a front end only shows the calls.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Mcp`: `McpTools.ConnectStdioAsync`, `ConnectHttpAsync`, `McpToolSource`
  - `Idrak.Text`: `Conversation`
  - `Idrak.Text.Plugins`: tool-call formats
- **Starting point:**
  - [`idrak chat`](cli.md#idrak-chat): `idrak chat MODEL --mcp http://127.0.0.1:PORT/mcp --mcp-token TOKEN`

### AG4. Server-side agent API

An HTTP chat endpoint where the server runs the tool calls itself, for web apps that cannot run tools in the browser.

- **Features:** `ToolExecution.Server` with a round limit; the same API with client-run tools on another route; streaming answers; API keys.
- **Scope:** Service or API. **Size:** Medium: the endpoint exists; the service adds its tools, keys and hosting.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `AddIdrak`, `MapChatApi` with `Tools(ToolExecution.Server, maxRounds, registry)`
  - `Idrak.Abstraction`: `ChatTools.WithTools`, `ToolRegistry`
  - `Idrak.Text`: `GenerativeModels.ChatModel`
- **Starting point:**
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve qwen --tools ./MyTools.dll`

### AG5. Web research helper

Fetches pages the user allows, keeps the useful parts and answers with sources.

- **Features:** the `web_fetch` tool limited to allowed hosts and a character budget; fetched pages indexed for follow-up questions; answers with links.
- **Scope:** Desktop or CLI app. **Size:** Medium: the tools exist; the application decides what to fetch and how to keep it.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Text`: `WebTools.Fetch`, `RetrievalIndex`, `RetrievalTools.Search`, `Conversation`
  - `Idrak.Text.Plugins`: tool-call formats
- **Starting point:** API only (no command does part of it yet).

### AG6. Local models as tools for other assistants

Exposes local models to MCP clients as the tools `generate`, `chat` and `embed`, so another assistant can call a private model.

- **Features:** one server for several models; stdio or HTTP; the engine's keep-alive and batching behind each tool.
- **Scope:** Service or API. **Size:** Small: `idrak serve MODEL --mcp` does it.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Mcp`: `McpTools.ModelTools`, `McpTools.ServerTools(IModelCatalog)`
  - `Idrak`: `InferenceEngine`
  - `Idrak.Text`: `GenerativeModels`
- **Starting point:**
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve qwen --mcp --transport http`

## Code tools

Coding agents, code datasets, completion and benchmarks over real repositories.

### CD1. Repository coding agent

An agent that reads, searches, edits and tests a code base on request, inside one folder.

- **Features:** list, read, search, edit and write files, never outside the workspace or in `.git`; build and test runners started without a shell; asks before each command and write unless told otherwise; C#, TypeScript, Angular and Python projects recognized.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak agent` is the agent; an IDE integration streams its turns.
- **Model size:** Medium to Large; Qwen2 and Qwen3 coder checkpoints and other chat families (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `CodingAgent`, `CodingTools`, `CodingToolOptions`, `WritePolicies`, `ProcessCommandSandbox`
  - `Idrak.Text.Plugins`: the coding languages, the Qwen and other families
- **Starting point:**
  - [`idrak agent`](cli.md#idrak-agent): `idrak agent Qwen/Qwen3-8B "Add a unit test for Parse" --workspace ./src`

### CD2. Sandboxed build fixer

Runs an agent on a failing build inside a container, so its commands cannot touch the host, and keeps the fix only if the tests pass.

- **Features:** the `container` sandbox (Docker or Podman), network off by default; time, memory, process and CPU limits; the task's tests as the judge.
- **Scope:** Service or API. **Size:** Medium: the sandbox and verifier exist; the service adds a queue and the container image.
- **Model size:** Medium to Large; Qwen coder checkpoints (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Reinforcement.Plugins`: `ContainerSandbox`, `CodingVerifier`
  - `Idrak.Text`: `CodingAgent`
  - `Idrak.Text.Plugins`: the `csharp` language
- **Starting point:**
  - [`idrak agent`](cli.md#idrak-agent): `idrak agent qwen "Make the build pass" --sandbox container -y`

### CD3. Code completion server

Fills in code between a prefix and a suffix for an editor, with a fill-in-the-middle model.

- **Features:** the family's fill-in-the-middle tokens detected from the tokenizer; prefix-suffix-middle or suffix-prefix-middle layouts; stop at the family's end tokens.
- **Scope:** Service or API. **Size:** Medium: the formats exist in the API only; the server builds prompts and streams completions.
- **Model size:** Small to Medium; Qwen2.5-Coder, Qwen3-Coder, CodeGemma, Codestral, DeepSeek-Coder formats (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Abstraction`: `FillInMiddleFormats.Detect`, `FillInMiddlePrompt`
  - `Idrak.Text.Plugins`: fill-in-the-middle formats `qwen`, `deepseek`, `gemma`, `mistral`
  - `Idrak`: `TextGenerator`
  - `Idrak.AspNetCore`: an endpoint of the app's own
- **Starting point:** API only (no command does part of it yet).

### CD4. Coding benchmark runner

Scores a model on a suite of coding tasks with hidden tests, to choose or track a coding model.

- **Features:** tasks as folders (workspace, verify, solution); each task's check proven to fail before and pass after; pass rates and outcomes per task.
- **Scope:** Desktop or CLI app. **Size:** Medium: the task layer exists; the runner loops the agent over the suite and reports.
- **Model size:** Medium to Large; coder checkpoints (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Reinforcement.Plugins`: `CodingSuite`, `CodingTask`, `CodingVerifier`, `CodingOutcome`
  - `Idrak.Text`: `CodingAgent`
  - `Idrak.Data`: `CodeExtractor` to make tasks
- **Starting point:**
  - [`idrak data code`](cli.md#idrak-data-code): `idrak data code ../my-app -o test-output/my-app-data --families file-text,method-body`

### CD5. Code dataset builder

Turns repositories into pretraining text and proven coding tasks for training or evaluating code models.

- **Features:** one walk over a repository; task families `file-text`, `method-body`, `test-subject`; tasks kept only when the verifier proves them; JSON Lines rows and a manifest.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak data code` does it.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `CodeExtractor`, `CodeExtractorOptions`, `ITaskFamily`, `ITaskVerifier`
  - `Idrak.Text.Plugins`: `CSharpTaskFamilies`
  - `Idrak.Reinforcement.Plugins`: `CodingTaskVerifier`
- **Starting point:**
  - [`idrak data code`](cli.md#idrak-data-code): `idrak data code . -o test-output/code-data --max-tasks 50`

### CD6. Prompt and tokenizer inspector

Shows how a model's template renders a conversation and how its tokenizer splits text, for prompt engineers.

- **Features:** the template's source, stop sequences and reasoning tags; a sample conversation with a tool call rendered; tokens with offsets, special tokens and pairs.
- **Scope:** Single-file tool. **Size:** Small: `idrak template` and `idrak tokenize` read only the tokenizer files.
- **Model size:** None; any family's tokenizer.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Text`: `JinjaChatTemplate`
  - `Idrak`: `PretrainedTokenizers`, `BpeTokenizer`
  - `Idrak.Abstraction`: `ITokenizer`
- **Starting point:**
  - [`idrak template`](cli.md#idrak-template): `idrak template Qwen/Qwen3-0.6B`
  - [`idrak tokenize`](cli.md#idrak-tokenize): `idrak tokenize qwen "Hello, world"`

## Training and fine-tuning

Adapting and training language and vision-language models: LoRA and DoRA, preferences, distillation, pre-training.

### TR1. LoRA fine-tuning studio

Teaches a chat model a company's tone, products or task from example conversations, then evaluates and exports it.

- **Features:** chat data in any common layout, mapped from columns with templates; LoRA or DoRA adapters saved in the PEFT format; batches fitted to the device's free memory and an activation ladder on out-of-memory; held-out scores (exact, contains, f1, cer, wer); chat with the live adapter, then merge it into a Hugging Face checkpoint.
- **Scope:** Desktop or CLI app. **Size:** Medium: `idrak tune` covers the loop; a studio adds data review, run history and a comparison of adapters.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `FineTuner`, `FineTuningSession`, `FineTuningOptions`, `ConversationTuning`, `ChatEvaluation`, `TuningManifest`
  - `Idrak.Data`: `ChatRows`, `DatasetRecipe`
  - `Idrak`: `PretrainedModel.AddAdapters`, `SaveAdapter`, `SaveHuggingFace`, `HostOptimizer`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
- **Starting point:**
  - [`idrak tune`](cli.md#idrak-tune): `idrak tune train Qwen/Qwen3-0.6B chats.jsonl -o adapters/chat --epochs 2`
  - [`idrak tune`](cli.md#idrak-tune): `idrak tune evaluate adapters/chat held-out.jsonl --adapter adapters/chat`

### TR2. Preference tuning pipeline

Aligns a model to preferred answers from rows of a prompt with a chosen and a rejected answer.

- **Features:** the losses DPO, ORPO and SimPO with their beta and margin; preference rows validated before training; the same evaluation and export as supervised tuning.
- **Scope:** Desktop or CLI app. **Size:** Medium: the losses exist; the work is collecting good preference pairs.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `FineTuningLosses.Dpo`, `Orpo`, `SimPo`, `FineTuner.Train` with `PreferencePair`s
  - `Idrak.Data`: `ChatRows.Preference`
- **Starting point:**
  - [`idrak tune`](cli.md#idrak-tune): `idrak tune train -b qwen prefs.jsonl --loss dpo -o adapters/dpo -d cuda:0`
  - [`idrak data validate`](cli.md#idrak-data-validate): `idrak data validate prefs.jsonl --as preference`

### TR3. Knowledge distillation workshop

Trains a small, fast model to imitate a large one on a company's prompts, for cheaper serving.

- **Features:** a live teacher, or the teacher's top-k distributions stored once and reused; teacher-written answers for students with another vocabulary; on-policy distillation on the student's own samples; forward, reverse or JSD divergence.
- **Scope:** Desktop or CLI app. **Size:** Medium: `idrak distill` runs all four ways; the application manages the teacher's cost and the comparison.
- **Model size:** Small to Large; a large teacher and a small student of the families in Idrak.Text.Plugins (for example Qwen3 8B to Qwen3 0.6B).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `DistillationTeachers.FromModel`, `FromFile`, `TeacherLogitsWriter`, `TeacherData.Generate`, `OnPolicyDistiller`, `TeacherDivergences`
  - `Idrak.Text.Plugins`: teacher and student families
- **Starting point:**
  - [`idrak distill`](cli.md#idrak-distill): `idrak distill --teacher Qwen/Qwen3-8B --student Qwen/Qwen3-0.6B --data chats.jsonl --precompute t.topk`
  - [`idrak distill`](cli.md#idrak-distill): `idrak distill --teacher t.topk --student Qwen/Qwen3-0.6B --data chats.jsonl -o adapters/d`

### TR4. Small language model from scratch

Pre-trains a compact language model on a company's own corpus (manuals, tickets, code) with its own tokenizer.

- **Features:** a BPE, Unigram or WordPiece tokenizer trained on the corpus; token files memory-mapped for data larger than memory; a decoder created from a spec (Llama, Qwen2, Qwen3, Mistral or Gemma layout); checkpoints that resume bit for bit; distillation from a teacher during pre-training.
- **Scope:** Desktop or CLI app. **Size:** Large: every step exists, but data preparation and long training runs make it a project.
- **Model size:** Tiny to Small; Llama, Qwen2, Qwen3, Mistral, Gemma layouts (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak`: `TokenizerTrainers`, `TokenFileWriter`, `TokenFileSource`, `PretrainedModel.Create`, `DecoderSpec`
  - `Idrak.Text`: `Pretrainer`, `PretrainingOptions`, `PretrainingStage`
  - `Idrak.Text.Plugins`: the families that write `config.json`
- **Starting point:**
  - [`idrak data tokenizer`](cli.md#idrak-data-tokenizer): `idrak data tokenizer corpus.txt --vocab 32000 -o tokenizer.json`
  - [`idrak data tokens`](cli.md#idrak-data-tokens): `idrak data tokens corpus.txt --tokenizer tokenizer.json -o tokens.bin`
  - [`idrak create`](cli.md#idrak-create): `idrak create spec.json -o my-model --tokenizer tokenizer.json --architecture Qwen3ForCausalLM`
  - [`idrak pretrain`](cli.md#idrak-pretrain): `idrak pretrain my-model --tokens tokens.bin --steps 2000 --lr 6e-4 -o run -d cuda:0`

### TR5. Vision-language fine-tuning for documents

Teaches a vision-language model to read a business's own page layouts (receipts, labels, statements) and answer in a fixed shape.

- **Features:** conversations with images (messages or ShareGPT, images from a folder or a zip read in place); the projector or the vision tower trained beside the adapters; the frozen tower's output cached in memory or on disk between epochs; image transforms saved with the adapter.
- **Scope:** Desktop or CLI app. **Size:** Medium: tuning on images is built in; the work is labelling pages.
- **Model size:** Medium; Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA (Idrak.Vision.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `ConversationTuning`, `TuningVision`, `TuningImages`, `TuningDataFormats`, `TextFeatureCaches`
  - `Idrak.Vision.Plugins`: `Qwen`, `Gemma`, `Llava`, `IdrakVision`
  - `Idrak.Imaging`: `ImagePreprocessor`
- **Starting point:**
  - [`idrak tune`](cli.md#idrak-tune): `idrak tune -b owner/vlm --data train.json --eval val.json --images images.zip`
  - [`idrak tune init`](cli.md#idrak-tune-init): `idrak tune init -b owner/vlm -o ocr.json`

### TR6. Training run tracker

Lists, compares and reports training runs, with their losses, settings and the settings the library suggested while they ran.

- **Features:** runs listed with their status; two runs compared step by step; a machine report with devices and benches; the network drawn as text, Mermaid or SVG.
- **Scope:** Desktop or CLI app. **Size:** Small: `runs list`, `runs compare`, `report` and `viz` read the run folders.
- **Model size:** None to Medium; any trained model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak`: `Trainer` run folders, `TrainingHistory`
  - `Idrak.Abstraction`: `SettingAdvisors`, `Telemetry`
- **Starting point:**
  - [`idrak runs compare`](cli.md#idrak-runs-compare): `idrak runs compare 20261003-101500-houses 20261003-103000-houses`
  - [`idrak viz`](cli.md#idrak-viz): `idrak viz network.json --as svg > network.svg`

## Model building and classic ML

Networks built from scratch with the network builder and trained with `Trainer`: tables, series, images, text.

### ML1. Tabular predictor builder

Builds a regression or classification model from a spreadsheet (prices, demand, churn) and packages it for use.

- **Features:** a network designed for the CSV with the reasons given; scalers fitted and saved with the model; early stopping and checkpoints; predictions from a CSV into a CSV.
- **Scope:** Desktop or CLI app. **Size:** Small: `suggest`, `train` and `predict` cover it.
- **Model size:** Tiny; a network built from scratch.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `NetworkBuilder`, `Architectures.Mlp`, `Trainer`, `Dataset.LoadCsv`, `StandardScaler`, `ModelPackage`, `Predictor`
  - `Idrak.Data`: `TableSamples`
- **Starting point:**
  - [`idrak suggest`](cli.md#idrak-suggest): `idrak suggest houses.csv -t SalePrice -e`
  - [`idrak train`](cli.md#idrak-train): `idrak train network.json --data houses.csv -t price -o houses.ikm`
  - [`idrak predict`](cli.md#idrak-predict): `idrak predict houses.ikm -i new-houses.csv`

### ML2. Prediction microservice

Serves a packaged model over HTTP for other systems (a pricing or scoring endpoint).

- **Features:** one item or a batch per request; the engine's micro-batching, queue limit and timeout; a status route with the device's memory; a project template to start from.
- **Scope:** Service or API. **Size:** Small: `idrak new webapi` writes the project.
- **Model size:** Tiny; a model package (`.ikm`).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `AddIdrak().AddPredictor`, `MapPredictor`, `MapIdrakStatus`
  - `Idrak`: `InferenceEngine`, `Predictor`, `ModelPackage`
- **Starting point:**
  - [`idrak new`](cli.md#idrak-new): `idrak new webapi PriceApi -o ./services/price`

### ML3. Time-series forecaster

Forecasts sales, sensor or traffic series with recurrent or attention networks.

- **Features:** LSTM or GRU layers (stacked, bidirectional) or a transformer encoder; windows of a series as samples; scalers saved with the model; ONNX export for other runtimes.
- **Scope:** Desktop or CLI app. **Size:** Medium: the layers exist; the application builds the windows and the evaluation.
- **Model size:** Tiny; a network built from scratch.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `NetworkBuilder.LSTM`, `GRU`, `TransformerEncoderLayer`, `LastStep`, `Trainer`, `NpySource`, `ModelPackage`
  - `Idrak.Gpu`: fused recurrent kernels on CUDA and HIP
- **Starting point:**
  - [`idrak train`](cli.md#idrak-train): `idrak train network.json --data series.csv -t value -o forecast.ikm`

### ML4. Neural network teaching lab

A classroom tool that trains small networks live (XOR, spirals, shapes, a character GPT) and shows their structure.

- **Features:** four built-in demos that train in seconds; parameters, FLOPs and memory of a network explained; the network drawn as a diagram; the same demos on the CPU or any device.
- **Scope:** Desktop or CLI app. **Size:** Small: `demo`, `explain` and `viz` are the lab.
- **Model size:** Tiny; networks built from scratch.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `Architectures.Mlp`, `Cnn`, `Gpt`, `Trainer`
  - `Idrak.Abstraction`: `CharTokenizer`
- **Starting point:**
  - [`idrak demo`](cli.md#idrak-demo): `idrak demo shapes -d vulkan:0`
  - [`idrak explain`](cli.md#idrak-explain): `idrak explain network.json -d vulkan:0 -j`

### ML5. Network design advisor

Suggests a network and training settings for a dataset, tries variants on the device and keeps the best.

- **Features:** designs for CSVs, image folders, text classification, chat and preference data; several variants tried and compared; LoRA settings sized to the device.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak suggest` is the advisor.
- **Model size:** Tiny to Small; networks built from scratch, or a base model for LoRA.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `NetworkBuilder`, `ModelMemory`
  - `Idrak.Abstraction`: `SettingAdvisors`
- **Starting point:**
  - [`idrak suggest`](cli.md#idrak-suggest): `idrak suggest ./shapes -n 6 -d vulkan:0`

### ML6. Text classifier on a BERT encoder

Classifies reviews, tickets or articles with a fine-tuned BERT encoder and its sequence-classification head.

- **Features:** a pretrained encoder with a classification head; pooled vectors for similarity; a small, fast model for high volumes.
- **Scope:** Service or API. **Size:** Medium: the encoder and its head load; the application writes the training loop around `Trainer`.
- **Model size:** Tiny to Small; BERT (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `PretrainedEncoderModel`, `EncoderHeads` (`sequence-classification`), `Trainer`
  - `Idrak.Text.Plugins`: `Bert`
  - `Idrak.Text`: `TextEncoder`
- **Starting point:** API only (no command does part of it yet).

## Reinforcement learning

Agents trained by reward: classic control, language models with verifiable rewards, coding environments.

### RL1. Classic-control RL lab

Trains agents on cart-pole, pendulum, mountain car and bandits, for teaching and for checking algorithms.

- **Features:** PPO, REINFORCE or GRPO on module policies, DQN for discrete actions; environments matched to Gymnasium's equations; checkpoints that resume bit for bit; a JSON line per iteration.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak reinforce --env cartpole` trains it.
- **Model size:** Tiny; small policy networks.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Reinforcement`: `ReinforcementTrainer`, `ModulePolicy`, `PolicyNetworks`, `OffPolicyTrainer`, `ReplayBuffer`
  - `Idrak.Reinforcement.Plugins`: `ClassicControlPlugin` (`cartpole`, `pendulum`, `mountain-car`, `bandit`)
- **Starting point:**
  - [`idrak reinforce`](cli.md#idrak-reinforce): `idrak reinforce --env cartpole --algorithm ppo --iterations 50 -o runs/cartpole`
  - [`idrak reinforce`](cli.md#idrak-reinforce): `idrak reinforce --env cartpole --algorithm dqn --steps 50000 -o runs/cartpole-dqn`

### RL2. Reasoning tuner with verifiable rewards

Improves a model on tasks with checkable answers (arithmetic, unit conversion, data lookups) with GRPO.

- **Features:** groups of sampled answers per prompt; rewards from metrics, regular expressions, JSON checks, length or a judge model; a KL penalty to the starting model; rollouts spread over cluster ranks.
- **Scope:** Desktop or CLI app. **Size:** Large: the pieces exist; reward design and long runs take the effort.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `LanguageModelPolicy`, `PromptsEnvironmentKind` (`prompts`), `TextRewards`
  - `Idrak.Reinforcement`: `group` estimator, `grpo` loss, `ReinforcementTrainer`
  - `Idrak.Text.Plugins`: the policy's family
- **Starting point:**
  - [`idrak reinforce`](cli.md#idrak-reinforce): `idrak reinforce Qwen/Qwen3-0.6B --env prompts --data math.jsonl --reward exact --algorithm grpo --group 8 -o runs/math`

### RL3. Coding-agent RL trainer

Trains a coding model to pass hidden tests in real repositories, the agent's tools running in a sandbox.

- **Features:** episodes are coding tasks with hidden tests; rewards for tests passed, build success, rounds and tool errors; the container sandbox; a teacher's guidance mixed in.
- **Scope:** Desktop or CLI app. **Size:** Large: every part exists; task suites, sandboxes and long runs make it a project.
- **Model size:** Small to Medium; Qwen coder checkpoints (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Reinforcement.Plugins`: `CodingEnvironmentKind`, `CSharpEnvironmentVariant`, `CodingRewards`, `CSharpRewards`, `ContainerSandbox`
  - `Idrak.Text`: `LanguageModelPolicy`, `CodingTools`
  - `Idrak.Reinforcement`: `ReinforcementTrainer`
- **Starting point:**
  - [`idrak reinforce`](cli.md#idrak-reinforce): `idrak reinforce Qwen/Qwen3-0.6B --env coding --suite tasks --sandbox container -o runs/rl --resume`

### RL4. Judge-model reward pipeline

Scores answers with a second model's yes or no judgement, for tasks with no exact answer (helpfulness, tone).

- **Features:** the probability of yes over no as the reward; judge rewards combined with other rewards by weight; the judge on its own device.
- **Scope:** Desktop or CLI app. **Size:** Medium: the reward exists; the judge prompt and its calibration are the application's.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `JudgeReward`, `TextRewards.ScoreAsync`
  - `Idrak.Reinforcement`: `ReinforcementTrainer`
- **Starting point:** API only (no command does part of it yet).
- **Note:** The judge model is handed to `JudgeReward` in code; `idrak reinforce` has no option for a judge model.

### RL5. Custom simulation environment platform

Trains agents in an organisation's own simulation (a warehouse, a queue, a game) written as an environment kind.

- **Features:** discrete, box, text or conversation spaces; seeded episodes that replay exactly; parallel environments stepped where it measures faster; conformance checks for the environment.
- **Scope:** Desktop or CLI app. **Size:** Large: the environment itself is the application's own component.
- **Model size:** Tiny; small policy networks.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Abstraction`: `IEnvironment`, `IEnvironmentKind`, `Space`
  - `Idrak.Reinforcement`: `ReinforcementTrainer`, `RolloutCollector`, `ModulePolicy`
  - `Idrak.Abstraction.Testing`: `Conformance.CheckEnvironmentKind`
- **Starting point:** API only (no command does part of it yet).

### RL6. Feedback-driven assistant tuning

Turns users' verdicts on answers (accepted, edited, rejected, undone) into preference pairs and tunes the assistant on them.

- **Features:** verdict pairs from logged episodes; DPO against the previous or the base policy; the same adapters as supervised tuning.
- **Scope:** Service or API. **Size:** Medium: pairing and the loss exist; the service records the verdicts.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Abstraction`: `PreferencePairSources` (`verdict`, `group`), `PreferenceInfoKeys`
  - `Idrak.Reinforcement`: `ReinforcementOptions.Pairs`, `PreferenceLoss`
  - `Idrak.Text`: `LanguageModelPolicy`
- **Starting point:**
  - [`idrak reinforce`](cli.md#idrak-reinforce): `idrak reinforce MODEL --env prompts --data chats.jsonl --pairs group --loss dpo -o runs/pref`

### RL7. Bandit testing simulator

Simulates multi-armed bandit strategies for A/B and offer-selection experiments before trying them live.

- **Features:** arms with chosen means and spreads, or Sutton and Barto's testbed; pulls per episode; policies compared on the same seeds.
- **Scope:** Single-file tool. **Size:** Small: the environment and trainer exist.
- **Model size:** Tiny; small policy networks.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Reinforcement.Plugins`: `BanditEnvironment` (`bandit`)
  - `Idrak.Reinforcement`: `ReinforcementTrainer`, `ModulePolicy`
- **Starting point:**
  - [`idrak reinforce`](cli.md#idrak-reinforce): `idrak reinforce --env bandit -o runs/bandit`

## Documents and PDF

Reading, writing, editing, signing, redacting and drawing PDFs with Idrak.Data, with no outside library.

### DC1. PDF content extractor

Pulls text in reading order, images, attachments, form values and bookmarks out of PDFs for indexing or archiving.

- **Features:** text with fonts, glyph boxes and reading order (bidirectional scripts too); images decoded with their masks; embedded files, fields, outlines and labels; problems reported per page, never a crash on a damaged file.
- **Scope:** Desktop or CLI app. **Size:** Small: one call opens the file and each page is read in parallel.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `DocumentFiles.Open`, `PdfFormat`
  - `Idrak.Abstraction`: `IDocument`, `DocumentPage`, `DocumentParts`, `DocumentIssue`
- **Starting point:**
  - [`idrak bench documents`](cli.md#idrak-bench-documents): `idrak bench documents --cases open,text-lines`

### DC2. PDF redaction tool

Removes text, drawings and image pixels under chosen areas for real before a document is shared.

- **Features:** areas from a search for text, a JSON list of boxes, or the file's own redaction marks; glyphs, path parts and pixels removed, not covered; a clean rewrite with no earlier revision left; a report per page.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak data redact` is the tool.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `IDocumentEditor.Redact`, `PdfWriter.Edit`
  - `Idrak.Abstraction`: `DocumentRedactions.Find`, `Marked`
- **Starting point:**
  - [`idrak data redact`](cli.md#idrak-data-redact): `idrak data redact report.pdf --text "Project Falcon" -o report-shared.pdf`

### DC3. PDF page organizer

Merges, splits, reorders, rotates and stamps PDFs (page numbers, watermarks, headers).

- **Features:** pages copied between files with clashing resources renamed; pages removed, moved and rotated; overlays for stamps and numbering; incremental saves or clean rewrites.
- **Scope:** Desktop or CLI app. **Size:** Small: the editor has every operation; the tool is its command line.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `PdfWriter`, `IDocumentBuilder.CopyPage`, `IDocumentEditor` (`InsertPages`, `RemovePages`, `MovePage`, `RotatePage`, `Overlay`)
- **Starting point:** API only (no command does part of it yet).

### DC4. PDF form filler

Fills, adds and flattens form fields from data rows (applications, order forms, surveys), for every script.

- **Features:** text, check box, radio, list, combo and signature fields; appearances generated with fallback fonts for any script; forms flattened into page content; XFA data read as fields.
- **Scope:** Service or API. **Size:** Medium: the editor fills fields; the service maps data to fields and keeps templates.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `IDocumentEditor.SetField`, `SetRichText`, `AddField`, `Flatten`
  - `Idrak.Abstraction`: `DocumentField`, `DocumentFormOptions`
  - `Idrak.Imaging`: `ShapedTextSetter`
- **Starting point:** API only (no command does part of it yet).
- **Note:** XFA layout is read as data only; XFA forms are not drawn.

### DC5. PDF signing and verification service

Signs documents with PAdES signatures and checks signed files' certificates, timestamps and later changes.

- **Features:** baseline B, T and LT signatures with visible appearances; RSA and ECDSA keys, SHA-256 to SHA-512; chain checks with CRLs and OCSP and timestamps; a report of each check step.
- **Scope:** Service or API. **Size:** Medium: signing and checking exist; the service holds keys and timestamp settings.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `IDocumentEditor.Sign`, `DocumentSignature.Check`, `SigningOptions`, `SignatureCheckOptions`
  - `Idrak.Abstraction`: `ISignatureService`
- **Starting point:**
  - [`idrak bench documents`](cli.md#idrak-bench-documents): `idrak bench documents --cases sign,check`
- **Note:** Long-term archive timestamps (B-LTA) are not written.

### DC6. Searchable PDF maker for scans

Turns scanned pages into searchable PDFs: each page image with an invisible text layer from OCR.

- **Features:** pages drawn to images or photos taken; text read by a CRNN line reader or a vision-language model; the scan and a hidden text layer in one deterministic PDF.
- **Scope:** Desktop or CLI app. **Size:** Medium: each step exists; the application places recognized lines on the page.
- **Model size:** Tiny or Medium; CRNN (Idrak.Vision.Plugins) or Qwen2.5-VL, Gemma 3 (Idrak.Vision.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Data`: `PdfWriter` (image plus `DocumentTextMode.Hidden` glyphs)
  - `Idrak.Vision`: `TextLineSegmenters` (`projection`), `ModelLineReader`
  - `Idrak.Vision.Plugins`: `Crnn`, or a vision-language family
  - `Idrak.Text`: `ImageReader`
- **Starting point:**
  - [`idrak predict`](cli.md#idrak-predict): `idrak predict lines.ikm ./line-images -o lines.csv`
- **Note:** `idrak predict` reads line images; cutting pages into lines (the `projection` segmenter) and writing the PDF are done with the API.

### DC7. PDF thumbnailer and renderer

Draws PDF pages to PNG or JPEG at any resolution for previews, thumbnails or image pipelines.

- **Features:** any page drawn at a chosen DPI, grey or colour; missing fonts substituted and fitted; pages drawn in parallel bands over the CPU cores.
- **Scope:** Single-file tool. **Size:** Small: one call per page.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `IDocument.DrawPage`, `DocumentDrawOptions`
  - `Idrak.Imaging`: `CoverageDocumentDrawer`, `ImageFileFormats.Save`
- **Starting point:**
  - [`idrak bench documents`](cli.md#idrak-bench-documents): `idrak bench documents --cases draw --dpi 150`

### DC8. Report and letter generator

Writes PDF reports, letters and newsletters from data with laid-out text in any script, vector shapes and images.

- **Features:** text shaped and laid out with wrapping, justification and fallback fonts; fonts embedded as subsets; vector lines, boxes and simple charts as paths; deterministic output for archiving.
- **Scope:** Service or API. **Size:** Medium: layout and writing exist; the application has its own templates.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Imaging`: `TextLayout`, `DocumentShapes`, `FontFiles`, `TrueTypeWriter`
  - `Idrak.Data`: `PdfWriter`, `IDocumentPageBuilder`
- **Starting point:** API only (no command does part of it yet).

### DC9. PDF protection tool

Encrypts PDFs with passwords and permissions, or removes encryption with the owner password.

- **Features:** AES-256 encryption with user and owner passwords; permissions for printing, copying, editing and form filling; decryption of RC4 and AES files.
- **Scope:** Single-file tool. **Size:** Small: one editor call.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `IDocumentEditor.Encrypt`, `DocumentEncryption`, `DocumentPermissions`
- **Starting point:** API only (no command does part of it yet).

## Imaging, fonts and synthetic data

Image processing, font tools, text rendering and synthetic training pages with Idrak.Imaging.

### IM1. Synthetic OCR training-set generator

Draws text records as realistic scanned or software-made pages, with the text as the answer, to train or test OCR models.

- **Features:** letter, plain and shapes layouts with header, subject and footer parts; about sixty seeded scan and paper effects in 15 profiles; pages as images, scanned PDFs or vector PDFs with hidden text; records written back in ShareGPT, messages or text form; random text in English or Arabic, or from word pools.
- **Scope:** Desktop or CLI app. **Size:** Small: `data synth` and `data text` produce the set.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Text`: `SyntheticPages`, `SyntheticPageOptions`, `RandomText`, `PooledTextSource`
  - `Idrak.Imaging`: `LetterLayout`, `LibraryScans`, `LibraryShapes`, `TextLayout`
  - `Idrak.Data`: `PdfWriter`
- **Starting point:**
  - [`idrak data synth`](cli.md#idrak-data-synth): `idrak data synth letters.txt -o scans/pages.jsonl --fonts fonts --format pdf --scan office`
  - [`idrak data text`](cli.md#idrak-data-text): `idrak data text -n 500 --unit pages -o pages.txt`

### IM2. Font checker and subsetter

Checks fonts for the characters and layout features a product needs, and writes subset fonts (TrueType or WOFF) for apps and web pages.

- **Features:** missing characters of a sample found per font; layout features listed per script, joining forms for Arabic; shaping compared with HarfBuzz output; subsets that keep glyph ids, packed as WOFF 1.0.
- **Scope:** Desktop or CLI app. **Size:** Small: `data fonts` checks; subsetting is one `FontFiles.Save` call.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Imaging`: `FontFiles.Read`, `FontFiles.Save`, `OpenTypeFeatures`, `TextLayout.Shaper`, `TrueTypeWriter`
  - `Idrak.Imaging.Plugins`: `WoffFormat`, `WoffWriter`
- **Starting point:**
  - [`idrak data fonts`](cli.md#idrak-data-fonts): `idrak data fonts fonts --lines my-lines.txt`
- **Note:** WOFF 2.0 is not written or read.

### IM3. Handwriting font maker

Builds a font from scanned handwriting samples, so documents and synthetic pages can be written in a person's hand.

- **Features:** glyph outlines traced from images; a face built from labelled glyphs; the result written as TrueType; used directly by synthetic pages.
- **Scope:** Desktop or CLI app. **Size:** Medium: tracing and writing exist; the application supplies the labelled glyph images.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Imaging`: `LibraryFontMakers` (`traced`), `LibraryOutlineTracers` (`contour`), `MadeFontFaceBuilder`, `TrueTypeWriter`
  - `Idrak.Abstraction`: `IGlyphSource`, `IFontMaker`
  - `Idrak.Abstraction.Testing`: `CheckGlyphSource`, `CheckFontMaker`
- **Starting point:** API only (no command does part of it yet).
- **Note:** No glyph source is built in: the application cuts and labels the glyph images.

### IM4. Image batch processor

Resizes, enhances, binarizes or recompresses folders of images with Pillow-exact results, for photo pipelines and OCR preparation.

- **Features:** 19 named transforms as a text pipeline (`grayscale,max_width=1024,contrast=1.5`); the same pixels as Pillow; PNG, JPEG, BMP and Netpbm in and out; scan effects for robustness tests.
- **Scope:** Single-file tool. **Size:** Small: the pipeline parses from text and runs per file.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Imaging`: `ImageFileFormats`, `PillowImageOps`, `LibraryImageTransforms`, `LibraryScans`
  - `Idrak.Abstraction`: `ImageTransformPipeline`
- **Starting point:** API only (no command does part of it yet).

### IM5. Multilingual text renderer

Renders text in any script (bidirectional, joined, with marks) to images for social cards, signage or labels.

- **Features:** OpenType shaping with every GSUB and GPOS lookup; Unicode bidi; wrapping, alignment and justification with fallback fonts; exact-coverage rasterizing.
- **Scope:** Service or API. **Size:** Medium: layout and rendering exist; the service adds templates and caching.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Imaging`: `TextLayout.Layout`, `TextRenderer`, `CoverageRasterizer`, `Bidi`, `FontFiles`
- **Starting point:** API only (no command does part of it yet).

### IM6. Text corpus generator

Writes random documents, lines or words for tokenizer training, typing tests or layout tests.

- **Features:** pages, lines or words; English and Arabic built in, any language from a pools file or a word list; seeded output.
- **Scope:** Single-file tool. **Size:** Small: `data text` writes it.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Text`: `RandomText`, `RandomTextOptions`, `PooledTextSource`
- **Starting point:**
  - [`idrak data text`](cli.md#idrak-data-text): `idrak data text -n 5000 --unit lines --line-words 4..10 -o lines.txt`

## Vision and OCR

Classification, detection, segmentation, line OCR and vision-language reading.

### VS1. Image classifier trainer

Trains a classifier from folders of labelled images (product photos, part types, document kinds) and predicts new ones.

- **Features:** class folders read as a dataset; augmentations (flip, rotation, crops, colour jitter, mixup); an evaluation folder; top-k predictions to CSV.
- **Scope:** Desktop or CLI app. **Size:** Small: `train` and `predict` cover it.
- **Model size:** Tiny; a CNN built from scratch, or an imported ONNX backbone.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `Architectures.Cnn`, `Trainer`, `ModelPackage`, `Predictor`
  - `Idrak.Imaging`: `ImageFolderSource`
  - `Idrak.Vision`: `LibraryVisionAugmentations`, `AugmentedImageLoader`
- **Starting point:**
  - [`idrak train`](cli.md#idrak-train): `idrak train cnn.json --data ./shapes --augment "flip, rotation(degrees=10)" --eval ./shapes-test`
  - [`idrak predict`](cli.md#idrak-predict): `idrak predict shapes.ikm -i ./unlabelled -o predictions.csv --top 3`

### VS2. Object detection pipeline

Fine-tunes and runs an object detector on COCO, YOLO or VOC data (stock on shelves, defects, vehicles).

- **Features:** annotations read and written in COCO, YOLO and VOC; IoU-family and focal losses, Hungarian or threshold matching; augmentations that move the boxes; COCO and VOC mean average precision.
- **Scope:** Desktop or CLI app. **Size:** Large: training needs a detection head and decoder of the application's own.
- **Model size:** Tiny to Small; a detector imported from ONNX or built with the network builder.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Vision`: `ModelDetector`, `DetectionObjective`, `BoxMatchers`, `VisionLosses`, `VisionMetrics`, `NonMaxSuppression`
  - `Idrak.Data`: `AnnotationFormats`
  - `Idrak`: `Trainer`
- **Starting point:**
  - [`idrak train`](cli.md#idrak-train): `idrak train ./detector --data ./coco/train.json --eval ./coco/val.json --metric coco -o tuned.ikw`
- **Note:** The built-in `boxes-scores` decoder has no training head; a trainable detector brings its own decoder as a plug-in.

### VS3. Semantic segmentation tool

Trains and runs a segmenter that labels every pixel (background removal, road or field mapping, scan cleanup).

- **Features:** mask folders as training data; the dice loss and pixel cross-entropy; mean IoU and per-class scores; masks written as PNGs.
- **Scope:** Desktop or CLI app. **Size:** Medium: training and prediction commands exist; the application designs the network.
- **Model size:** Tiny; a U-Net-style network built from scratch.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Vision`: `ModelSegmenter`, `SegmentationMask`, `SegmentationMetrics`, `SegmentationLosses`
  - `Idrak`: `NetworkBuilder` (convolutions, transposed convolutions, upsampling), `Trainer`
- **Starting point:**
  - [`idrak train`](cli.md#idrak-train): `idrak train unet.json --data ./scans --data-format masks --loss dice -o scans.ikm`
  - [`idrak predict`](cli.md#idrak-predict): `idrak predict ./segmenter ./scans -o ./masks --format md`

### VS4. Text-line OCR engine

Reads printed text lines with a small CRNN model, left to right or right to left, for fast offline OCR.

- **Features:** pages cut into lines by projection (with deskew); a CRNN trained on real or synthetic lines; greedy or beam CTC decoding; a model of a few million parameters.
- **Scope:** Desktop or CLI app. **Size:** Medium: training and prediction exist; line data and evaluation take the effort.
- **Model size:** Tiny; CRNN (Idrak.Vision.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Vision`: `TextLineSegmenters` (`projection`), `ModelLineReader`, `ImageModels`
  - `Idrak.Vision.Plugins`: `CrnnFamily`, `CrnnRecognizer`, `CrnnSettings`
  - `Idrak.Abstraction`: `CtcDecoders`
  - `Idrak.Text`: `SyntheticPages` for training lines
- **Starting point:**
  - [`idrak train`](cli.md#idrak-train): `idrak train crnn.json --task line-recognition --data ./lines --eval ./lines-test --direction rtl -o lines.ikm`
  - [`idrak predict`](cli.md#idrak-predict): `idrak predict lines.ikm ./line-images -o lines.csv`

### VS5. Page reader with a vision-language model

Reads photos or scans of documents and answers with their text or with fields as JSON.

- **Features:** EXIF orientation fixed, Pillow-exact preprocessing; image transforms before the model (grayscale, contrast); pan and scan crops for tall pages (Gemma 3); batched page reading.
- **Scope:** Desktop or CLI app. **Size:** Small: `chat --image` and `run --image` read pages; the application adds its prompt.
- **Model size:** Medium; Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA (Idrak.Vision.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `ImageReader`, `ChatGenerator` with `ChatImages`
  - `Idrak.Vision.Plugins`: `BuiltInVisionFamilies.All`
  - `Idrak.Imaging`: `ImagePreprocessor`, `ChatImageDecoder`
- **Starting point:**
  - [`idrak chat`](cli.md#idrak-chat): `idrak chat google/gemma-3-4b-it --image scan.jpg`
  - [`idrak run`](cli.md#idrak-run): `idrak run MODEL "Extract the text." --image page.jpg`

### VS6. Visual question-answering API

An OpenAI-style endpoint that takes images with questions, for apps that describe photos or read screenshots.

- **Features:** `image_url` data URLs and multipart uploads; limits on images per request and on URL fetches; image transforms and family options per request; streaming answers.
- **Scope:** Service or API. **Size:** Medium: `serve` hosts it; production adds keys, limits and monitoring.
- **Model size:** Medium; Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA (Idrak.Vision.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `MapCompletionsApi` (`/v1/chat/completions`, `/v1/chat/upload`), `ImageInputOptions`
  - `Idrak.Text`: `GenerativeModelBuilder.Images`
  - `Idrak.Vision.Plugins`: `BuiltInVisionFamilies.All`
- **Starting point:**
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve MODEL --max-images 4 --api-key KEY`

### VS7. From-scratch vision-language model

Builds and trains a new vision-language model of chosen size (the IdrakVision family) on a decoder of one's own.

- **Features:** every size a setting (tower, projector, decoder); a decoder created and pre-trained first, or an existing one; the tower and projector trained on image records; checked against reference outputs.
- **Scope:** Desktop or CLI app. **Size:** Large: research-scale data and training.
- **Model size:** Small to Medium; IdrakVision (Idrak.Vision.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Vision.Plugins`: `IdrakVisionFamily`, `IdrakVisionConfig`
  - `Idrak.Text`: `Pretrainer` (`tower`, `projector` stages)
  - `Idrak`: `PretrainedModel.Create`
  - `Idrak.Vision`: `VisionTransformerEncoder`
- **Starting point:**
  - [`idrak create init`](cli.md#idrak-create-init): `idrak create init --vision -o vision-spec.json`
  - [`idrak create`](cli.md#idrak-create): `idrak create vision-spec.json -o my-vlm --decoder my-model`
  - [`idrak pretrain`](cli.md#idrak-pretrain): `idrak pretrain my-vlm --data pages.jsonl --images pages.zip --trained tower,projector`

### VS8. Mark and region reader

Finds and classifies marks in fixed regions of scanned sheets (check boxes, filled bubbles, stamps) in batches.

- **Features:** connected components and Otsu foreground; regions framed the same way at training and at use; batched classification on the device.
- **Scope:** Desktop or CLI app. **Size:** Medium: the parts exist; the application defines its sheet layout.
- **Model size:** Tiny; a small CNN built from scratch.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Vision`: `ConnectedComponents`, `Foreground`, `ContentFrame`, `RegionClassifier`, `RegionClassifierBuilder`
  - `Idrak`: `Architectures.Cnn`, `Trainer`
- **Starting point:**
  - [`idrak train`](cli.md#idrak-train): `idrak train cnn.json --data ./marks --epochs 40 -d vulkan:0`

## Audio and speech

Recognition, synthesis, voices, audio processing and speech training with Idrak.Audio and its plug-ins.

### AU1. Meeting and lecture transcriber

Transcribes recordings into text and subtitles, or translates them to English.

- **Features:** WAV, FLAC and MP3 of any rate; timestamps and SRT or VTT subtitles; beam search, prompts for names and spellings, temperature fallback; folders transcribed in one run; translation with Whisper's translate task.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak transcribe` is the tool.
- **Model size:** Tiny to Medium; Whisper (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `SpeechModels.Load`, `ISpeechRecognizer`, `TranscriptionOptions`, `Subtitles`, `AudioCodecs`
  - `Idrak.Audio.Plugins`: `WhisperFamily`
- **Starting point:**
  - [`idrak transcribe`](cli.md#idrak-transcribe): `idrak transcribe ./whisper-small recordings/ -o texts/ --format vtt -d cuda`
  - [`idrak transcribe`](cli.md#idrak-transcribe): `idrak transcribe ./whisper-small talk.wav --task translate`

### AU2. Live captioning

Shows captions while someone speaks, from the microphone or a stream, with settled and uncertain words apart.

- **Features:** microphone capture on Windows, Linux and Android, or sound piped in; a live line of words, segments printed with times; cleanup steps that run live (high-pass, de-hum, AGC); the whole transcript written at the end.
- **Scope:** Desktop or CLI app. **Size:** Small: `transcribe --live` does it; a caption window shows its lines.
- **Model size:** Tiny to Small; Whisper (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `LiveTranscriber`, `LiveTranscriptionOptions`, `AudioCaptures`, `PcmStreamInput`, `AudioPipeline`
  - `Idrak.Audio.Plugins`: `WhisperFamily`
- **Starting point:**
  - [`idrak transcribe`](cli.md#idrak-transcribe): `idrak transcribe ./whisper-small --live -o live.srt`
- **Note:** Capture has no macOS or iOS backend; sound can be piped in there.

### AU3. Article read-aloud

Turns articles, notices or lessons into spoken audio files with VITS voices.

- **Features:** single- and multi-speaker voices; WAV or MP3 output; long texts split into sentences; cleanup and loudness on the output.
- **Scope:** Desktop or CLI app. **Size:** Small: `idrak speak` is the tool.
- **Model size:** Tiny; VITS (MMS-TTS voices; Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `SpeechSynthesisModels.Load`, `ISpeechSynthesizer`, `AudioEncoders`, `AudioPipeline`
  - `Idrak.Audio.Plugins`: `VitsSpeechFamily`, `EspeakNgPlugin` (phonemes), `UromanArabicRomanizer`
- **Starting point:**
  - [`idrak speak`](cli.md#idrak-speak): `idrak speak facebook/mms-tts-eng "Hello, world." -o hello.wav`
- **Note:** Voices that need phonemes run espeak-ng, an outside program.

### AU4. Consented voice cloning

Lets a person add their own voice from a few clips, with a consent record, and speak any text in it.

- **Features:** clips cleaned, trimmed and checked for agreement; a consent record required for every voice; voices exported, imported and pulled as folders; conversion of a base voice into the installed voice.
- **Scope:** Desktop or CLI app. **Size:** Medium: the commands exist; a product adds the consent flow and storage.
- **Model size:** Tiny to Small; OpenVoice with VITS voices (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `FolderVoiceStore`, `VoiceConsent`, `VoicedSynthesizer`, `VoiceConverters`
  - `Idrak.Audio.Plugins`: `OpenVoiceFamily`, `VitsSpeechFamily`
- **Starting point:**
  - [`idrak voice add`](cli.md#idrak-voice-add): `idrak voice add sara --from a.wav --from b.flac --converter ./openvoice-v2 --consent-file sara-consent.txt -d cuda`
  - [`idrak speak`](cli.md#idrak-speak): `idrak speak ./mms-tts-eng "Hi" --voice sara -o sara.wav`

### AU5. Custom voice fine-tuning

Fine-tunes a VITS voice on minutes of one speaker's recordings with adversarial training.

- **Features:** HiFi-GAN discriminators with mel, KL and feature-matching losses; parts of the model frozen; checkpoints resumed; held-out scoring.
- **Scope:** Desktop or CLI app. **Size:** Medium: `voice train` runs it; recording and checking the data takes the effort.
- **Model size:** Tiny; VITS (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Audio`: `AdversarialSynthesisTrainer`, `AdversarialSynthesisOptions`, `HifiGanDiscriminators`
  - `Idrak.Audio.Plugins`: `VitsSynthesizer`
- **Starting point:**
  - [`idrak voice train`](cli.md#idrak-voice-train): `idrak voice train sara --from clips/ --base ./mms-tts-eng --consent-file sara.txt -o runs/sara`
- **Note:** Only single-speaker checkpoints fine-tune.

### AU6. Speech recognition fine-tuning

Adapts Whisper to an accent, a vocabulary (product names, technical terms) or a language.

- **Features:** transcribed clips as JSON Lines or audio folders; the loss and gradients matching the reference implementation; WER or CER on held-out clips; the result saved in the transformers layout.
- **Scope:** Desktop or CLI app. **Size:** Medium: `idrak pretrain` trains speech models; data collection is the work.
- **Model size:** Tiny to Small; Whisper (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Audio`: `SpeechTrainer`, `SpeechTrainingOptions`, `SpeechSources`
  - `Idrak.Audio.Plugins`: `WhisperRecognizer`
- **Starting point:**
  - [`idrak pretrain`](cli.md#idrak-pretrain): `idrak pretrain ./whisper-small --data train.jsonl --audio clips --eval dev.jsonl --language en --steps 500 --lr 1e-5`

### AU7. Podcast and voice cleanup studio

Cleans recordings: removes hum and noise, levels loudness, fixes clicks and clipping, for podcasts and voice-overs.

- **Features:** 30 processors chained as a pipeline; BS.1770 loudness targets; learned noise suppression (RNNoise); 24-bit output.
- **Scope:** Desktop or CLI app. **Size:** Small: `audio process` runs a pipeline.
- **Model size:** None to Tiny; RNNoise (Idrak.Audio.Plugins) or no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Audio`: `AudioPipeline`, `AudioProcessors`, `AudioCodecs`, `AudioEncoders`
  - `Idrak.Audio.Plugins`: `RnNoisePlugin`
- **Starting point:**
  - [`idrak audio process`](cli.md#idrak-audio-process): `idrak audio process phone.mp3 -o clear.wav --pipeline "highpass=80, dehum=50, presence=3, agc"`
  - [`idrak audio processors`](cli.md#idrak-audio-processors): `idrak audio processors denoise agc`

### AU8. Speech dataset preparation tool

Turns raw recordings into training clips: resampled, split by silence, matched to transcripts and aligned.

- **Features:** resampling, mono, bit depth, WAV or MP3; splitting by silence or length; transcripts matched to clips; alignments from a CTC model; log-mel features cached for training.
- **Scope:** Desktop or CLI app. **Size:** Small: `data audio` and `data mel` do it.
- **Model size:** None to Tiny; IdrakAudio CTC models for alignment (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `AudioSplitters`, `Resampler`, `SpeechAlignments`, `LogMelFeatures`
  - `Idrak.Audio.Plugins`: `IdrakAudioFamily` (CTC alignment)
- **Starting point:**
  - [`idrak data audio`](cli.md#idrak-data-audio): `idrak data audio rec/ -o voice-clips --rate 22050 --mono --split silence --min-seconds 3`
  - [`idrak data mel`](cli.md#idrak-data-mel): `idrak data mel clips/ -o mels --mels 128 --pad-seconds 0 -d cuda`

### AU9. Small on-device speech recognizer

Trains a compact CTC or seq2seq recognizer from scratch for a fixed vocabulary (commands, digits, product names).

- **Features:** every size a setting, a Conformer option; CTC or seq2seq objectives; distillation from a larger recognizer; small enough for a phone's CPU.
- **Scope:** Desktop or CLI app. **Size:** Large: the data and training are the application's.
- **Model size:** Tiny; IdrakAudio (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `SpeechTrainer`, `SpeechTrainingObjectives` (`ctc`, `seq2seq`)
  - `Idrak.Audio.Plugins`: `IdrakAudioFamily`, `IdrakAudioConfig`
- **Starting point:**
  - [`idrak create init`](cli.md#idrak-create-init): `idrak create init --audio ctc -o asr-spec.json`
  - [`idrak pretrain`](cli.md#idrak-pretrain): `idrak pretrain my-ctc --data train.jsonl --audio clips --eval dev.jsonl --batch-seconds 120`

### AU10. Voice assistant

Listens, answers and speaks: live transcription into a chat model whose answers are read aloud.

- **Features:** live transcription with settled words; a chat model with tools; synthesis played as each sentence is ready; everything on the user's machine.
- **Scope:** Desktop or CLI app. **Size:** Medium: each part exists; the application joins them and handles turn-taking.
- **Model size:** Tiny to Medium; Whisper, VITS and a chat family.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Audio`: `LiveTranscriber`, `AudioCaptures`, `AudioPlaybacks`, `ISpeechSynthesizer.SpeakStream`
  - `Idrak.Audio.Plugins`: `WhisperFamily`, `VitsSpeechFamily`
  - `Idrak.Text`: `Conversation`
  - `Idrak.Text.Plugins`: the chat family
- **Starting point:** API only (no command does part of it yet).

### AU11. Audio-language chat

Chats about sounds: questions on a recording, summaries of a voice memo, from an audio-language model.

- **Features:** sounds as parts of a chat message; an audio encoder and projector beside the decoder; the encoder and projector trained on records with sounds.
- **Scope:** Desktop or CLI app. **Size:** Large: the audio-language family is from scratch, so the model is trained by the application.
- **Model size:** Small to Medium; IdrakAudio audio-language (Idrak.Audio.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Audio`: `ChatAudio`, `AudioLanguage`, `PretrainedAudio`
  - `Idrak.Audio.Plugins`: `IdrakAudioLanguageFamily`
  - `Idrak.Text`: `ChatGenerator`, `Pretrainer`
- **Starting point:**
  - [`idrak create init`](cli.md#idrak-create-init): `idrak create init --audio audio-language -o audio-spec.json`
  - [`idrak pretrain`](cli.md#idrak-pretrain): `idrak pretrain my-audio-lm --data talks.jsonl --audio clips.zip --trained audio-encoder,audio-projector`
  - [`idrak chat`](cli.md#idrak-chat): `idrak chat my-audio-lm --audio memo.wav`

## Data and datasets

Assembling, converting, checking and labelling training data with Idrak.Data and the dataset tools.

### DS1. Dataset assembly pipeline

Builds training sets from several sources (Hugging Face, GitHub, Kaggle, Zenodo, URLs, local files) by recipe.

- **Features:** sources with options (configs, splits, files, column templates); weighted mixing and stopping rules; length filters, deduplication, shuffling; train and evaluation files in one step; resumed downloads in a shared cache.
- **Scope:** Desktop or CLI app. **Size:** Small: `data build` and `data mix` read the recipe.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `DatasetSpec`, `DatasetSources`, `DatasetRows`, `DatasetRecipe`, `Downloader`
- **Starting point:**
  - [`idrak data mix`](cli.md#idrak-data-mix): `idrak data mix recipe.json -o train.jsonl --eval-fraction 0.05 --seed 2`
  - [`idrak data`](cli.md#idrak-data): `idrak data build "data.csv?user={question}&assistant={answer}" -o chats.jsonl --eval-fraction 0.02`

### DS2. Chat-data converter and validator

Converts conversation data between layouts (Alpaca, ShareGPT, messages, preference rows) and checks it before training.

- **Features:** layouts recognized automatically; a system prompt added where missing; checks for chat, preference and table data; row counts and problems listed.
- **Scope:** Single-file tool. **Size:** Small: `data convert` and `data validate` do it.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `ChatRows`, `DataFiles`
- **Starting point:**
  - [`idrak data convert`](cli.md#idrak-data-convert): `idrak data convert alpaca.json chats.jsonl --as chat -s "Answer briefly."`
  - [`idrak data validate`](cli.md#idrak-data-validate): `idrak data validate chats.jsonl --as chat`

### DS3. Tokenizer and token-file builder

Trains a tokenizer on a corpus and writes memory-mapped token files for pre-training.

- **Features:** BPE, Unigram or WordPiece; files cut into documents; 16- or 32-bit token ids; all processors used.
- **Scope:** Desktop or CLI app. **Size:** Small: `data tokenizer` and `data tokens` do it.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak`: `TokenizerTrainers`, `TokenFileWriter`, `TokenDocuments`
- **Starting point:**
  - [`idrak data tokenizer`](cli.md#idrak-data-tokenizer): `idrak data tokenizer corpus.txt --vocab 32000 -o tokenizer.json`
  - [`idrak data tokens`](cli.md#idrak-data-tokens): `idrak data tokens books --documents files --tokenizer tokenizer.json --type u32 -o books.bin`

### DS4. Dataset quality report

Profiles a dataset before training: columns, token lengths under a model's tokenizer, duplicates and near-duplicates, class balance.

- **Features:** column types and samples; rows longer than a context length; exact and near duplicates; stratified splits and samples.
- **Scope:** Desktop or CLI app. **Size:** Small: `data stats`, `data dedupe`, `data split` and `data sample` cover it.
- **Model size:** None; a model's tokenizer only.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `DatasetRows`
  - `Idrak`: `Dataset.DeduplicateWithReport`, `PretrainedTokenizers`
- **Starting point:**
  - [`idrak data stats`](cli.md#idrak-data-stats): `idrak data stats chats.jsonl -m qwen`
  - [`idrak data dedupe`](cli.md#idrak-data-dedupe): `idrak data dedupe chats.jsonl -o chats.unique.jsonl --near`

### DS5. Annotation format converter

Converts object-detection and segmentation labels between COCO, YOLO and VOC.

- **Features:** boxes, polygons and RLE masks; classes kept across formats; round trips checked.
- **Scope:** Single-file tool. **Size:** Small: each format reads and writes.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `AnnotationFormats`, `CocoFormat`, `YoloFormat`, `VocFormat`
  - `Idrak.Abstraction.Testing`: `AnnotationFormatSuite`
- **Starting point:** API only (no command does part of it yet).

### DS6. Teacher-labelled dataset generator

Has a large model write answers to a set of prompts, to build training data for a smaller model.

- **Features:** answers generated by the teacher; stored top-k distributions for later distillation; the student trained on the result.
- **Scope:** Desktop or CLI app. **Size:** Medium: `distill --generate` and `--precompute` produce the data.
- **Model size:** Medium to Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Text`: `TeacherData.Generate`, `TeacherLogitsWriter`
- **Starting point:**
  - [`idrak distill`](cli.md#idrak-distill): `idrak distill --teacher big-model --student small-model --data prompts.jsonl --generate -o adapters/s`

## Serving and APIs

Models behind HTTP: OpenAI-style APIs, gateways, predictors and embeddings.

### SV1. OpenAI-compatible local model server

Serves local models to any OpenAI client library or chat front end on the user's machine or network.

- **Features:** `/v1/models`, `/v1/chat/completions` (streaming, tools, images), `/v1/completions`, `/v1/embeddings`; a chat API with `/api/chat` and `/api/tags`; models loaded on first use and unloaded after a keep-alive; unsupported request fields refused by name.
- **Scope:** Service or API. **Size:** Small: `idrak serve` is the server.
- **Model size:** Small to Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `AddIdrak`, `MapCompletionsApi`, `MapChatApi`, `MapIdrakStatus`
  - `Idrak`: `InferenceEngine`
  - `Idrak.Text`: `GenerativeModels`
  - `Idrak.Text.Plugins`: `BuiltInFamilies.All`
- **Starting point:**
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve Qwen/Qwen3-0.6B`
  - [`idrak api`](cli.md#idrak-api): `idrak api /v1/chat/completions '{"model":"qwen","messages":[{"role":"user","content":"Hi"}]}'`

### SV2. Team model gateway

One endpoint for a team: several models on one port, API keys per client, request logs and metrics for monitoring.

- **Features:** several models, each loaded on demand; keys made, listed and removed; only their hashes stored; a `/metrics` route for monitoring tools; a JSON line per request; limits on concurrency, body size and images.
- **Scope:** Service or API. **Size:** Medium: `serve` has the pieces; a gateway adds deployment and key management.
- **Model size:** Small to Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `MapCompletionsApi`, `MapChatApi`
  - `Idrak`: `InferenceEngine` (`EngineHosting`, `Stats`)
  - `Idrak.Abstraction`: `Telemetry`, `MetricsRecorder`
- **Starting point:**
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve qwen other=./other-model -p 8080 --api-key KEY --metrics --log-requests requests.jsonl`
  - [`idrak server keys add`](cli.md#idrak-server-keys-add): `idrak server keys add laptop`

### SV3. Browser chat page

A small web chat page over the local server for people who prefer a browser.

- **Features:** streamed answers from the OpenAI-style API; the same models and options as `serve`; opens the browser or prints the address.
- **Scope:** Service or API. **Size:** Small: `idrak ui` is the page.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `MapCompletionsApi`
  - `Idrak.Cli`: the `ui` page
- **Starting point:**
  - [`idrak ui`](cli.md#idrak-ui): `idrak ui qwen -p 8080 --no-browser`

### SV4. Embedding API

Turns texts into vectors over HTTP for search, clustering and recommendations in other systems.

- **Features:** `/v1/embeddings` for models that embed; unit-length vectors, so a dot product is the cosine; batched requests.
- **Scope:** Service or API. **Size:** Small: the route exists; `idrak embed` shows the same vectors on the command line.
- **Model size:** Tiny to Small; BERT, T5 encoders or a decoder's hidden states.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `CompletionsApiOptions.Embeddings`
  - `Idrak.Text`: `TextEncoder`
  - `Idrak.Abstraction`: `IEmbedder`
- **Starting point:**
  - [`idrak embed`](cli.md#idrak-embed): `idrak embed qwen -i sentences.txt -o vectors.npy`

### SV5. Custom ASP.NET Core app with the engine

Any web application that hosts models in its own process (generation, predictions, chat) beside its own endpoints.

- **Features:** the engine in dependency injection as a hosted service; predictors, text, chat and seq2seq models side by side; server-sent events for streaming; status with devices and memory.
- **Scope:** Service or API. **Size:** Medium: the endpoints are one call each; the rest is the application's own.
- **Model size:** Tiny to Medium; model packages and the families in Idrak.Text.Plugins.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `AddIdrak`, `MapPredictor`, `MapGenerate`, `MapChatApi`, `MapIdrakStatus`
  - `Idrak`: `InferenceEngineBuilder`
  - `Idrak.Text`: `GenerativeModels`
- **Starting point:**
  - [`idrak new`](cli.md#idrak-new): `idrak new webapi PriceApi -o ./services/price`

### SV6. ONNX model serving

Serves models exported from other frameworks as ONNX, through ONNX Runtime or Idrak's own import.

- **Features:** `OnnxModule` in predictors and the engine; the same endpoints as Idrak's own models; Idrak's import compared with ONNX Runtime.
- **Scope:** Service or API. **Size:** Medium: loading is one call; the service adds input mapping.
- **Model size:** Tiny to Small; any single-input ONNX model.
- **Devices:** CPU (Windows, Linux, macOS, Android); Idrak's import on CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Onnx.Runtime`: `OnnxModule`, `OnnxRuntimeLoader`
  - `Idrak`: `OnnxImport`, `Predictor`, `InferenceEngine`
  - `Idrak.AspNetCore`: `MapPredictor`
- **Starting point:**
  - [`idrak onnx check`](cli.md#idrak-onnx-check): `idrak onnx check model.onnx -P ./Idrak.Onnx.Runtime.dll`
- **Note:** ONNX Runtime models take one input and one output; ONNX Runtime runs its CPU provider unless configured.

### SV7. Schema-constrained JSON API

An API that guarantees JSON matching a schema in every answer, for systems that parse the output.

- **Features:** `response_format` with a JSON schema; decoding limited to valid continuations.
- **Scope:** Service or API. **Size:** Large: needs generation hooks the library does not have yet.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.AspNetCore`: `MapCompletionsApi`
  - `Idrak.Text`: `ChatGenerator`
- **Starting point:**
  - [`idrak run`](cli.md#idrak-run): `idrak run qwen "Extract the name and age: Sara is 31." --schema person.json`
- **Needs a capability not built yet:** Constrained decoding (structured output, logits processors) is not built; `/v1` refuses `json_schema` by name, and `run --schema` checks answers after generation.

## Cluster and distributed

Training across devices and machines, and simulating clusters before building them.

### CL1. Cluster planner and simulator

Plans a training cluster before buying it: describes machines and links, predicts network time, and runs real training on simulated ranks.

- **Features:** a topology built by answering questions; all-reduce time predicted per algorithm; every rank a thread on a device carved with a memory cap; network time on a virtual clock beside the wall time; settings suggested from warm steps.
- **Scope:** Multi-machine platform. **Size:** Medium: the commands exist; planning work is choosing what to simulate.
- **Model size:** Tiny to Medium; any model a training command trains.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Cluster`: `TopologyBuilder`, `TopologyInspection`, `InProcessCluster`, `SimulatedDevices`, `VirtualClock`
  - `Idrak.Network`: collectives, gradient syncs
  - `Idrak.Abstraction`: `ClusterTopology`, `ClusterOptions`
- **Starting point:**
  - [`idrak cluster init`](cli.md#idrak-cluster-init): `idrak cluster init -y --nodes 3 --names desk,mini,old --devices "cuda:0,cuda:0;cuda:0;cuda:0" --memory "8GB,8GB;8GB;6GB"`
  - [`idrak cluster inspect`](cli.md#idrak-cluster-inspect): `idrak cluster inspect topology.json --bytes 1GB --unit GB`
  - [`idrak cluster sim`](cli.md#idrak-cluster-sim): `idrak cluster sim --topology two.json -- pretrain my-model --tokens tokens.bin --steps 100 -o run`

### CL2. Multi-machine data-parallel training

Trains one model on several machines at once over TCP, shared memory or direct cables.

- **Features:** keyed, authenticated connections; ring or hierarchical all-reduce, overlapped with the backward pass; ZeRO-style sharding of optimizer state, gradients or parameters; top-k gradient compression; stop, resume and late joiners.
- **Scope:** Multi-machine platform. **Size:** Large: machines, keys and long runs make it a deployment.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Network`: `tcp`, `shared-memory`, `direct-link` transports, `AllReduceSyncProvider`, `GradientCompressions`
  - `Idrak.Cluster`: `LocalhostCluster`
  - `Idrak`: `Trainer.Cluster`, `DataLoader.Shard`
  - `Idrak.Text`: `FineTuningOptions.Cluster`, `PretrainingOptions.Cluster`
- **Starting point:**
  - [`idrak cluster start`](cli.md#idrak-cluster-start): `idrak cluster start --topology lan.json -- idrak pretrain my-model --tokens tokens.bin --steps 1000 -o run`
  - [`idrak tune`](cli.md#idrak-tune): `idrak tune train MODEL chats.jsonl -o adapters/chat --cluster lan.json`
- **Note:** Frames are not encrypted after the authenticated hello; run it on a trusted network.

### CL3. Pipeline-parallel pre-training

Pre-trains a model too large for one device by placing its layers across devices and machines.

- **Features:** GPipe micro-batches; stages balanced by each rank's measured memory; each rank reads only its stage's tensors; stage layers set by hand when wanted.
- **Scope:** Multi-machine platform. **Size:** Large: cluster training at the edge of device memory.
- **Model size:** Medium to Large; Llama, Qwen2, Qwen3, Mistral, Gemma layouts (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak`: `PipelineStage`, `PipelineBoundary`, `PretrainedOptions.Deferred`
  - `Idrak.Network`: the `gpipe` schedule
  - `Idrak.Abstraction`: `PipelinePlan`, `PipelineBalance`
  - `Idrak.Text`: `Pretrainer`
- **Starting point:**
  - [`idrak pretrain`](cli.md#idrak-pretrain): `idrak pretrain my-model --tokens tokens.bin -o run --cluster lan.json --placement pipeline`
- **Note:** Only the GPipe schedule exists (no 1F1B); fine-tuning refuses pipeline placement.

### CL4. Fault-tolerance testbed

Tests how a training job behaves with slow workers, lost links, partitions and late joiners, and replays any failure exactly.

- **Features:** failure models drawn from the seed and step; a binary event log of faults, clocks and transfers; a bit-for-bit replay through any step; a dashboard to pause, resume, stop and inject faults.
- **Scope:** Multi-machine platform. **Size:** Medium: the simulator does it; the testbed adds the scenarios.
- **Model size:** Tiny to Small; any model a training command trains.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Cluster`: `BuiltInFailures`, `FailureSettings`, `EventLog`, `ClusterReplay`, `ClusterRunControl`
- **Starting point:**
  - [`idrak cluster sim`](cli.md#idrak-cluster-sim): `idrak cluster sim --topology two.json --failures mixed --dashboard -- pretrain my-model --tokens tokens.bin -o run`
  - [`idrak cluster replay`](cli.md#idrak-cluster-replay): `idrak cluster replay --topology two.json --seed 7 --step 12`
  - [`idrak cluster ui`](cli.md#idrak-cluster-ui): `idrak cluster ui --follow run --topology lan.json`

### CL5. Link benchmark and calibration

Measures the bandwidth and latency between every pair of machines and calibrates the simulator's link profiles.

- **Features:** cold and warm rounds apart; pairs measured at once to find shared adapters; profiles fitted from benches or run logs.
- **Scope:** Multi-machine platform. **Size:** Small: `cluster bench` and `cluster calibrate` do it.
- **Model size:** None; no model.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Network`: `LinkBench`, `LinkBenchOptions`
  - `Idrak.Cluster`: `LinkCalibration`
- **Starting point:**
  - [`idrak cluster bench`](cli.md#idrak-cluster-bench): `idrak cluster bench --topology lan.json --concurrent -j > bench.json`
  - [`idrak cluster calibrate`](cli.md#idrak-cluster-calibrate): `idrak cluster calibrate --from bench.json`

### CL6. Multi-host serving tier

Serves one large model across several machines behind a single endpoint, with load spread over hosts.

- **Features:** generation across pipeline stages on several ranks; one HTTP endpoint in front.
- **Scope:** Multi-machine platform. **Size:** Large: a serving tier over several hosts is planned, not built.
- **Model size:** Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak`: `PipelineStage.Serve`
  - `Idrak.Network`: transports
  - `Idrak.AspNetCore`: the endpoints
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** Generation across pipeline stages exists (`PipelineStage.Serve`), but there is no serving tier over several hosts behind the endpoints yet.

## Mobile and desktop apps

Applications on Idrak.Maui: Android phones and Windows desktops.

### MB1. On-device chat app

A private chat app on an Android phone: models pulled once, then answers with no network.

- **Features:** models pulled from Hugging Face with resumed downloads and a free-space check; a fit check before loading; Markdown answers, a thinking switch, dictation; conversations kept on the phone; memory released when the system asks.
- **Scope:** Mobile app. **Size:** Medium: the labs are built; the app chooses its families, models and look.
- **Model size:** Small to Medium; Qwen3 and Gemma 3 small checkpoints (Idrak.Text.Plugins).
- **Devices:** Android (CPU, Vulkan).
- **Packages and types:**
  - `Idrak.Maui`: `UseIdrak`, `ChatFeature`, `ChatModelService`, `ModelStore`, `FileConversationStore`, `ModelService`
  - `Idrak.Text`: `CreateChat`
  - `Idrak.Text.Plugins`: the families, handed over in `IdrakMauiOptions.ModelFamilies`
  - `Idrak.Gpu`: Vulkan on the phone
- **Starting point:** API only (no command does part of it yet).

### MB2. Offline voice notes

Records voice notes on the phone and transcribes them on the device, live or after recording.

- **Features:** microphone capture through AAudio; live or whole-file transcription; an optional cleanup pipeline; text shared to other apps.
- **Scope:** Mobile app. **Size:** Medium: the Transcribe lab exists; a product adds note storage.
- **Model size:** Tiny to Small; Whisper (Idrak.Audio.Plugins).
- **Devices:** Android (CPU, Vulkan).
- **Packages and types:**
  - `Idrak.Maui`: `TranscribeFeature`, `TranscribeViewModel`, `IShareService`
  - `Idrak.Audio`: `LiveTranscriber`, `AudioCaptures` (`aaudio`)
  - `Idrak.Audio.Plugins`: `WhisperFamily`, handed over in `SpeechFamilies`
- **Starting point:** API only (no command does part of it yet).

### MB3. Phone document scanner

Photographs a page, cleans it up and reads its text on the phone.

- **Features:** camera photos turned upright; transforms before reading (grayscale, contrast); a vision-language model reading the page; text copied or shared.
- **Scope:** Mobile app. **Size:** Medium: the Read text lab exists; the app picks a model small enough for the phone.
- **Model size:** Small to Medium; Qwen2-VL, Qwen2.5-VL, Gemma 3 (Idrak.Vision.Plugins).
- **Devices:** Android (CPU, Vulkan).
- **Packages and types:**
  - `Idrak.Maui`: `OcrFeature`, `OcrViewModel`, `Photos`, `VisionReaderService`
  - `Idrak.Text`: `ImageReader`
  - `Idrak.Vision.Plugins`: the vision families (the app references them)
- **Starting point:** API only (no command does part of it yet).
- **Note:** HEIC, HEIF and AVIF photos are not decoded; the camera's JPEG output is.

### MB4. Read-aloud app

Reads text aloud on the phone with installed voices and saves the audio.

- **Features:** synthesis played as it is made; voices from the voice store; WAV or MP3 saved.
- **Scope:** Mobile app. **Size:** Medium: the Speak lab exists.
- **Model size:** Tiny; VITS (Idrak.Audio.Plugins).
- **Devices:** Android (CPU, Vulkan).
- **Packages and types:**
  - `Idrak.Maui`: `SpeakFeature`, `SpeakViewModel`, `SoundPlayer`
  - `Idrak.Audio`: `VoicedSynthesizer`, `AudioEncoders`
  - `Idrak.Audio.Plugins`: `VitsSpeechFamily`, handed over in `SynthesisFamilies`
- **Starting point:** API only (no command does part of it yet).
- **Note:** Voices that need espeak-ng are listed but cannot run on a phone.

### MB5. Field audio recorder with live cleanup

Records interviews or site notes and cleans the sound live (gate, AGC, de-hum), with A/B listening.

- **Features:** live processors on the microphone; A/B comparison on the speaker; level meters and waveforms.
- **Scope:** Mobile app. **Size:** Medium: the Studio lab exists.
- **Model size:** None to Tiny; RNNoise (Idrak.Audio.Plugins) or no model.
- **Devices:** Android (CPU, Vulkan).
- **Packages and types:**
  - `Idrak.Maui`: `AudioProcessFeature`, `AudioProcessViewModel`, `LiveLevels`, `WaveformView`
  - `Idrak.Audio`: `AudioPipeline`, live processors
  - `Idrak.Audio.Plugins`: `RnNoisePlugin`
- **Starting point:** API only (no command does part of it yet).

### MB6. Desktop AI workbench

A Windows desktop app with every lab (chat, speech, OCR, images, synthetic pages) and a terminal that runs `idrak` commands in the app.

- **Features:** the adaptive shell with a navigation rail; every lab and its settings; a terminal over `ICommandRunner`, run in-process through `Idrak.Cli.Commands`; window placement remembered.
- **Scope:** Desktop or CLI app. **Size:** Medium: the labs exist; the app writes the command runner and chooses the families.
- **Model size:** Tiny to Medium; the families the app hands over.
- **Devices:** CPU, CUDA, Vulkan, HIP (Windows).
- **Packages and types:**
  - `Idrak.Maui`: `AppHostPage`, `MobileFeatures`, `TerminalFeature`, `ICommandRunner`
  - `Idrak.Cli.Commands`: `IdrakCommands.Run`, `IdrakCommands.Commands`, `CommandHost`
  - `Idrak.Gpu`: CUDA, Vulkan and HIP devices
- **Starting point:** API only (no command does part of it yet).

## Devices, benchmarking and profiling

Checking, measuring and extending the CPU, CUDA, Vulkan and HIP devices.

### PF1. Device health checker

Checks what works on a machine (runtime, backends, devices, caches, disk) and proves each device against the CPU.

- **Features:** missing drivers and fixes explained; each device proven on seeded cases; a model checked against reference logits; a report to share.
- **Scope:** Desktop or CLI app. **Size:** Small: `doctor`, `devices --prove`, `check` and `report` do it.
- **Model size:** None or Small; no model, or the model being checked.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Abstraction`: `DeviceProof`, `ComputeResources`
  - `Idrak.Gpu`: `BuiltInDevices`
  - `Idrak`: device listings
- **Starting point:**
  - [`idrak doctor`](cli.md#idrak-doctor): `idrak doctor`
  - [`idrak devices`](cli.md#idrak-devices): `idrak devices --prove -d cuda:0`
  - [`idrak check`](cli.md#idrak-check): `idrak check org/model --reference reference.json`

### PF2. Model benchmark suite

Measures prompt and generation speed and device memory of models on each machine, saved and compared over time.

- **Features:** tokens per second and memory per model; kernel benches with cold and warm calls apart; results saved under a name and compared; the documents stack benched too.
- **Scope:** Desktop or CLI app. **Size:** Small: `bench` and `bench documents` do it.
- **Model size:** Small to Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `TextGenerator`, `ModelMemory`
  - `Idrak.Abstraction`: `Profiler`
- **Starting point:**
  - [`idrak bench`](cli.md#idrak-bench): `idrak bench --kernels matmul -d cuda:0 -j`
  - [`idrak bench documents`](cli.md#idrak-bench-documents): `idrak bench documents --save laptop`

### PF3. Inference and training profiler

Shows where a model's time and memory go, layer by layer, and records the library's telemetry while any command runs.

- **Features:** each layer timed with its memory; 13 profiler probes (kernels, fallbacks, graphs, memory, tuning and others); telemetry as JSON Lines; managed stacks of hot spots.
- **Scope:** Desktop or CLI app. **Size:** Small: `profile` and `trace` do it.
- **Model size:** Small to Medium; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Abstraction`: `Profiler`, `ProfileProbes`, `Telemetry`, `JsonLinesLogger`
  - `Idrak`: the kernel profiler (CUDA and HIP)
- **Starting point:**
  - [`idrak profile`](cli.md#idrak-profile): `idrak profile mymodel --prompt-tokens 1000 -j`
  - [`idrak trace`](cli.md#idrak-trace): `idrak trace -o train.jsonl --levels training,batches -- train network.json --data houses.csv`

### PF4. Model memory planner

Answers "will this model fit?" before downloading: weights, key/value cache and activations for a context length on a device.

- **Features:** the estimate per part; the context length and cache format taken into account; the device's free memory compared.
- **Scope:** Single-file tool. **Size:** Small: `idrak memory` does it.
- **Model size:** Small to Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `ModelMemory`
  - `Idrak.Abstraction`: `KeyValueLayouts`
- **Starting point:**
  - [`idrak memory`](cli.md#idrak-memory): `idrak memory Qwen/Qwen3-8B --context 32768 -d vulkan:0`

### PF5. Custom kernel development kit

Writes and runs one's own kernels on CUDA (PTX), Vulkan (SPIR-V) or HIP (GCN) inside a .NET program, with no SDK.

- **Features:** kernels launched with arguments checked against their declarations; GCN assembled by Idrak's own assembler; the library's generated kernels dumped as references; which kernel each operation runs listed per device.
- **Scope:** Desktop or CLI app. **Size:** Large: kernel work is expert work.
- **Model size:** None; no model.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Gpu`: `CudaKernel`, `VulkanKernel`, `GcnKernel`, `KernelArgument`, `GcnTargets`
  - `Idrak.Abstraction`: `Kernels.Chain`, `Backend`
- **Starting point:**
  - [`idrak kernels dump`](cli.md#idrak-kernels-dump): `idrak kernels dump spirv -o /tmp/spv`
  - [`idrak kernels`](cli.md#idrak-kernels): `idrak kernels -d vulkan:0 --source host`

### PF6. Telemetry exporter

Feeds training and serving events into a team's monitoring (logs, dashboards, alerts).

- **Features:** 30 event kinds over 13 levels; console, JSON Lines and channel hooks; server metrics in the plain-text format monitoring tools scrape.
- **Scope:** Service or API. **Size:** Medium: the hooks exist; the exporter maps events to the monitoring system.
- **Model size:** None; no model.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Abstraction`: `Telemetry`, `TelemetryBuilder`, `ChannelTelemetry`, `MetricsRecorder`
  - `Idrak.AspNetCore`: the server's `/metrics`
- **Starting point:**
  - [`idrak serve`](cli.md#idrak-serve): `idrak serve qwen --metrics`

### PF7. Android device bring-up

Sets up a phone to run the `idrak` tool (and its Vulkan driver where possible) and checks what works.

- **Features:** the safe setup steps automated; phone-specific checks; a zipped report with tests and benches.
- **Scope:** Desktop or CLI app. **Size:** Small: the commands exist.
- **Model size:** None; no model.
- **Devices:** Android (CPU, Vulkan).
- **Packages and types:**
  - `Idrak.Cli.Commands`: `setup android`, `doctor --android`, `report`
- **Starting point:**
  - [`idrak setup android`](cli.md#idrak-setup-android): `idrak setup android -y`
  - [`idrak report`](cli.md#idrak-report): `idrak report --tests --bench --zip -o phone-report.zip`

## Interchange and packaging

Moving models between formats and frameworks, and packaging them for deployment.

### IX1. ONNX converter with verification

Moves models between Idrak and other frameworks through ONNX, and proves the outputs agree.

- **Features:** export of every built-in layer at opset 17; import of about fifty operators into layers or a graph; round trip and ONNX Runtime compared with a tolerance.
- **Scope:** Desktop or CLI app. **Size:** Small: `onnx import`, `export` and `check` do it.
- **Model size:** Tiny to Small; any single-input network.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `OnnxExport`, `OnnxImport`, `ImportedNetwork.SavePackage`
  - `Idrak.Onnx.Runtime`: `OnnxRuntimeLoader`
- **Starting point:**
  - [`idrak onnx import`](cli.md#idrak-onnx-import): `idrak onnx import resnet.onnx --shape 3,224,224 -o resnet.ikm -d vulkan:0`
  - [`idrak onnx export`](cli.md#idrak-onnx-export): `idrak onnx export houses.ikm`
  - [`idrak onnx check`](cli.md#idrak-onnx-check): `idrak onnx check model.onnx -d vulkan:0 --tolerance 1e-3`

### IX2. Model format converter

Converts GGUF files to Hugging Face folders, merges adapters, and re-encodes weights to quantized types.

- **Features:** GGUF to safetensors folders; LoRA or DoRA adapters merged into the weights; weights re-encoded to any type (Q4_K, Q8_0 and others) at load.
- **Scope:** Single-file tool. **Size:** Small: `convert` and `merge` do it.
- **Model size:** Small to Large; Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins).
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `GgufModel.Prepare`, `PretrainedModel.SaveHuggingFace`, `PretrainedOptions.Weights`, `BuiltInTypes`
- **Starting point:**
  - [`idrak convert`](cli.md#idrak-convert): `idrak convert ./qwen3-0.6b-q8_0.gguf ./qwen3-0.6b`
  - [`idrak merge`](cli.md#idrak-merge): `idrak merge Qwen/Qwen3-0.6B ./run/adapter -o ./qwen-tuned`

### IX3. Model cache manager

Finds, downloads, lists, checks and removes models in the local cache, with short aliases.

- **Features:** hub search; pulls of whole models or one GGUF file; files verified; tensors inspected; aliases with their own settings.
- **Scope:** Desktop or CLI app. **Size:** Small: `pull`, `list`, `show`, `rm`, `search`, `verify`, `inspect` and `alias` do it.
- **Model size:** None; any.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `HuggingFaceModels`, `Downloader`
  - `Idrak`: `ModelSource`, `GgufFile`, `SafeTensorsReader`
- **Starting point:**
  - [`idrak pull`](cli.md#idrak-pull): `idrak pull Qwen/Qwen3-0.6B-GGUF:Q8_0`
  - [`idrak search`](cli.md#idrak-search): `idrak search llama --kind gguf --limit 5 --json`
  - [`idrak alias set`](cli.md#idrak-alias-set): `idrak alias set qwen Qwen/Qwen3-0.6B`

### IX4. Deployment packager

Bundles a trained model with its architecture, weights, scaler and tokenizer into one `.ikm` file for deployment.

- **Features:** one file per model; a run's best or last checkpoint; read by predictors, the engine and the endpoints.
- **Scope:** Single-file tool. **Size:** Small: `idrak package` does it.
- **Model size:** Tiny to Small; models built with the library.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak`: `ModelPackage`, `ModelPackageWriter`, `ModelPackageReader`
- **Starting point:**
  - [`idrak package`](cli.md#idrak-package): `idrak package --model ./my-model -o my-model.ikm`

### IX5. Checkpoint diff tool

Compares two checkpoints tensor by tensor, to check a conversion or see what a fine-tune changed.

- **Features:** folders, GGUF and safetensors files compared; a tolerance for converted weights; a filter by tensor name.
- **Scope:** Single-file tool. **Size:** Small: `idrak diff` does it.
- **Model size:** Small to Medium; any.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak`: `SafeTensorsReader`, `GgufFile`, `ITensorStore`
- **Starting point:**
  - [`idrak diff`](cli.md#idrak-diff): `idrak diff ./model.gguf ./model-hf --tolerance 1e-3 --json`

## Library extension and conformance

Plug-ins on the public API: model families, devices, processors, data sources, and their conformance checks.

### EX1. New model family plug-in

Adds a model architecture the library does not have (for example another decoder family) as a plug-in on the public API.

- **Features:** an architecture, its tensor names and its tokenizer and template handling; handed over through an `IFamilyProvider`; loaded with `-P` by the tool; conformance checks for its parts.
- **Scope:** Desktop or CLI app. **Size:** Large: a family is a new component matched against a reference implementation.
- **Model size:** Small to Large; the new family.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak`: `PretrainedArchitecture`, `IFamilyProvider`, `PretrainedFamilies`, `DecoderSpec`
  - `Idrak.Abstraction`: `IIdrakPlugin`
  - `Idrak.Abstraction.Testing`: `Conformance` suites
- **Starting point:**
  - [`idrak new`](cli.md#idrak-new): `idrak new plugin MyFormat`

### EX2. Conformance suite for an implementation

Proves a third-party implementation of a contract (a tokenizer, codec, transport, collective, environment) against the library's own.

- **Features:** fixed and seeded random cases; stress on several threads with a memory check; failing cases saved and replayed; a suite of one's own on `ContractSuite<T>`.
- **Scope:** Desktop or CLI app. **Size:** Medium: the suites exist; wiring them into a test project is the work.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Abstraction.Testing`: `Conformance`, `Stress`, `Regression`, `ContractSuite<T>`
- **Starting point:** API only (no command does part of it yet).
- **Note:** There is no suite for a device backend yet.

### EX3. Audio processor or image transform plug-in

Adds a processing step (an audio effect, an image filter) that pipelines name like the built-in ones.

- **Features:** named parameters parsed from the pipeline text; live and whole-recording forms for audio; shown in the tool's listings.
- **Scope:** Desktop or CLI app. **Size:** Small: one class per step.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Audio`: `IAudioProcessor`, `ILiveAudioProcessor`
  - `Idrak.Abstraction`: `IImageTransform`
  - `Idrak.Abstraction.Testing`: suites for codecs and transforms
- **Starting point:**
  - [`idrak audio processors`](cli.md#idrak-audio-processors): `idrak audio processors -j`

### EX4. New device backend

Adds another accelerator as a device on the public `Backend` API, with the CPU as fallback for what it lacks.

- **Features:** a kernel per operation as it lands; capability interfaces for graphs, offloading and profiling; proven against the CPU by the device proof.
- **Scope:** Desktop or CLI app. **Size:** Large: a device is the largest kind of plug-in.
- **Model size:** None; no model.
- **Devices:** the new device, with the CPU as fallback.
- **Packages and types:**
  - `Idrak.Abstraction`: `Backend`, `IDeviceKind`, `IFoundDevice`, `DeviceProof`, `Kernels.Chain`
- **Starting point:**
  - [`idrak kernels`](cli.md#idrak-kernels): `idrak kernels -d DEVICE`
- **Note:** There is no conformance suite for a device backend in the testing kit; the device proof covers 20 cases.

### EX5. Dataset source or format plug-in

Adds a data source (an internal storage service) or a file format so every data command reads it.

- **Features:** a source name with `?options`; rows streamed, never loaded whole; the format chosen by extension or by name.
- **Scope:** Desktop or CLI app. **Size:** Small: one class per source or format.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data`: `IDatasetSource`, `IDataFileFormat`, `DatasetSources.For`, `DataFiles.FormatNamed`
- **Starting point:** API only (no command does part of it yet).

## Planned capabilities

Applications that need a package that is reserved but not built yet. Each is marked with what is missing.

### PL1. Text-to-image generator

Generates images from text prompts with a diffusion model.

- **Features:** denoisers, schedules and samplers; a latent codec; text conditioning.
- **Scope:** Desktop or CLI app. **Size:** Large: the diffusion packages hold no types yet.
- **Model size:** Small to Medium; none yet.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Diffusion`: reserved
  - `Idrak.Diffusion.Plugins`: reserved
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** `Idrak.Diffusion` and `Idrak.Diffusion.Plugins` are reserved names with no types.

### PL2. Audio and music generation by diffusion

Generates sound effects or music from descriptions.

- **Features:** audio diffusion with a latent codec; the library's audio codecs for output.
- **Scope:** Desktop or CLI app. **Size:** Large: the diffusion packages hold no types yet.
- **Model size:** Small to Medium; none yet.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Diffusion`: reserved
  - `Idrak.Audio`: `AudioEncoders`
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** `Idrak.Diffusion` is reserved; nothing is built.

### PL3. Video captioning and frame analysis

Describes or searches video by sampling frames and reading them with a vision-language model.

- **Features:** frame decoding and sampling; frames read by a vision-language model; results with times.
- **Scope:** Desktop or CLI app. **Size:** Large: video in and out is not built; frames would have to come from another tool.
- **Model size:** Medium; Qwen2-VL, Qwen2.5-VL, Gemma 3 for the frames.
- **Devices:** CPU, CUDA, Vulkan, HIP.
- **Packages and types:**
  - `Idrak.Video`: reserved
  - `Idrak.Video.Plugins`: reserved
  - `Idrak.Vision.Plugins`: the vision families
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** `Idrak.Video` and `Idrak.Video.Plugins` are reserved names with no types.

### PL4. Office document reader and converter

Reads Word, Excel and PowerPoint files into the document model for search, conversion to PDF or redaction.

- **Features:** Office formats on the documents contract; the same reading, drawing and writing as PDF.
- **Scope:** Desktop or CLI app. **Size:** Large: the Office plug-ins are planned.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.Data.Plugins`: reserved
  - `Idrak.Data`: the documents contract
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** `Idrak.Data.Plugins` is reserved; no Office format is built.

### PL5. iPhone and Mac app on Apple hardware

Runs models in an iOS or macOS app on Apple's Neural Engine or graphics.

- **Features:** Core ML for exported models; a Metal device; an iOS target for the app layer.
- **Scope:** Mobile app. **Size:** Large: Core ML, Metal and the iOS target are all missing.
- **Model size:** Small to Medium; any.
- **Devices:** CPU only today (macOS); iOS not targeted.
- **Packages and types:**
  - `Idrak.CoreML`: reserved
  - `Idrak.Maui`: no iOS or Mac Catalyst target
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** `Idrak.CoreML` is reserved, there is no Metal device, and `Idrak.Maui` has no iOS or Mac Catalyst target; audio capture has no Apple backend.

### PL6. Typesetting QA against HarfBuzz

Checks the library's shaping against HarfBuzz at run time for every font and string a product uses.

- **Features:** a second shaper behind the same contract; differences reported per string.
- **Scope:** Desktop or CLI app. **Size:** Medium: today `data fonts --harfbuzz` compares with HarfBuzz output prepared beforehand.
- **Model size:** None; no model.
- **Devices:** CPU (Windows, Linux, macOS, Android).
- **Packages and types:**
  - `Idrak.HarfBuzz`: reserved
  - `Idrak.Imaging`: `ITextShaper`
- **Starting point:**
  - [`idrak data fonts`](cli.md#idrak-data-fonts): `idrak data fonts fonts --harfbuzz shaped.json`
- **Needs a capability not built yet:** `Idrak.HarfBuzz` is reserved; HarfBuzz is not available as a shaper at run time.

### PL7. Shared application starter kit

One set of helpers (settings, model hosting, downloads, progress) shared by console, web and desktop apps alike.

- **Features:** the services Idrak.Maui has for MAUI apps, for every kind of app; the same settings names everywhere.
- **Scope:** Desktop or CLI app. **Size:** Medium: the package is reserved with no plan written yet.
- **Model size:** None; no model.
- **Devices:** CPU, CUDA, Vulkan, HIP, Android.
- **Packages and types:**
  - `Idrak.Extensions`: reserved
  - `Idrak.Maui`: the services it would generalize: `ModelService`, `ModelStore`, `ProgressCenter`, `IdrakMauiSettings`
- **Starting point:** API only (no command does part of it yet).
- **Needs a capability not built yet:** `Idrak.Extensions` is reserved with no types; today each app (or Idrak.Maui) holds its own helpers.

---

# Views of the catalogue

The same applications, ordered three other ways. Each line links to the application's entry.

## By size

### Small (60)

| ID | Application | Category | Scope | Model size |
|---|---|---|---|---|
| TX1 | [Local chat assistant](#tx1-local-chat-assistant) | Text and chat | Desktop or CLI app | Small to Medium |
| TX2 | [Batch content generator](#tx2-batch-content-generator) | Text and chat | Desktop or CLI app | Small to Medium |
| TX3 | [Summarizer and rewriter with an encoder-decoder](#tx3-summarizer-and-rewriter-with-an-encoder-decoder) | Text and chat | Desktop or CLI app | Small |
| TX4 | [Text continuation and writing aid](#tx4-text-continuation-and-writing-aid) | Text and chat | Single-file tool | Small to Medium |
| TX5 | [Model comparison workbench](#tx5-model-comparison-workbench) | Text and chat | Desktop or CLI app | Small to Medium |
| TX7 | [Zero-shot text classifier](#tx7-zero-shot-text-classifier) | Text and chat | Desktop or CLI app | Small to Medium |
| TX8 | [Email-to-JSON extractor](#tx8-email-to-json-extractor) | Text and chat | Single-file tool | Small to Medium |
| RS1 | [Document Q&A over a folder](#rs1-document-qa-over-a-folder) | Retrieval and search | Desktop or CLI app | Small to Medium |
| RS5 | [Retrieval quality harness](#rs5-retrieval-quality-harness) | Retrieval and search | Desktop or CLI app | None to Small |
| AG1 | [Tool-using assistant with C# tools](#ag1-tool-using-assistant-with-c-tools) | Agents and tools | Desktop or CLI app | Small to Medium |
| AG2 | [MCP tool server for in-house tools](#ag2-mcp-tool-server-for-in-house-tools) | Agents and tools | Service or API | None |
| AG3 | [MCP-connected local assistant](#ag3-mcp-connected-local-assistant) | Agents and tools | Desktop or CLI app | Small to Medium |
| AG6 | [Local models as tools for other assistants](#ag6-local-models-as-tools-for-other-assistants) | Agents and tools | Service or API | Small to Medium |
| CD1 | [Repository coding agent](#cd1-repository-coding-agent) | Code tools | Desktop or CLI app | Medium to Large |
| CD5 | [Code dataset builder](#cd5-code-dataset-builder) | Code tools | Desktop or CLI app | None |
| CD6 | [Prompt and tokenizer inspector](#cd6-prompt-and-tokenizer-inspector) | Code tools | Single-file tool | None |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | Training and fine-tuning | Desktop or CLI app | None to Medium |
| ML1 | [Tabular predictor builder](#ml1-tabular-predictor-builder) | Model building and classic ML | Desktop or CLI app | Tiny |
| ML2 | [Prediction microservice](#ml2-prediction-microservice) | Model building and classic ML | Service or API | Tiny |
| ML4 | [Neural network teaching lab](#ml4-neural-network-teaching-lab) | Model building and classic ML | Desktop or CLI app | Tiny |
| ML5 | [Network design advisor](#ml5-network-design-advisor) | Model building and classic ML | Desktop or CLI app | Tiny to Small |
| RL1 | [Classic-control RL lab](#rl1-classic-control-rl-lab) | Reinforcement learning | Desktop or CLI app | Tiny |
| RL7 | [Bandit testing simulator](#rl7-bandit-testing-simulator) | Reinforcement learning | Single-file tool | Tiny |
| DC1 | [PDF content extractor](#dc1-pdf-content-extractor) | Documents and PDF | Desktop or CLI app | None |
| DC2 | [PDF redaction tool](#dc2-pdf-redaction-tool) | Documents and PDF | Desktop or CLI app | None |
| DC3 | [PDF page organizer](#dc3-pdf-page-organizer) | Documents and PDF | Desktop or CLI app | None |
| DC7 | [PDF thumbnailer and renderer](#dc7-pdf-thumbnailer-and-renderer) | Documents and PDF | Single-file tool | None |
| DC9 | [PDF protection tool](#dc9-pdf-protection-tool) | Documents and PDF | Single-file tool | None |
| IM1 | [Synthetic OCR training-set generator](#im1-synthetic-ocr-training-set-generator) | Imaging, fonts and synthetic data | Desktop or CLI app | None |
| IM2 | [Font checker and subsetter](#im2-font-checker-and-subsetter) | Imaging, fonts and synthetic data | Desktop or CLI app | None |
| IM4 | [Image batch processor](#im4-image-batch-processor) | Imaging, fonts and synthetic data | Single-file tool | None |
| IM6 | [Text corpus generator](#im6-text-corpus-generator) | Imaging, fonts and synthetic data | Single-file tool | None |
| VS1 | [Image classifier trainer](#vs1-image-classifier-trainer) | Vision and OCR | Desktop or CLI app | Tiny |
| VS5 | [Page reader with a vision-language model](#vs5-page-reader-with-a-vision-language-model) | Vision and OCR | Desktop or CLI app | Medium |
| AU1 | [Meeting and lecture transcriber](#au1-meeting-and-lecture-transcriber) | Audio and speech | Desktop or CLI app | Tiny to Medium |
| AU2 | [Live captioning](#au2-live-captioning) | Audio and speech | Desktop or CLI app | Tiny to Small |
| AU3 | [Article read-aloud](#au3-article-read-aloud) | Audio and speech | Desktop or CLI app | Tiny |
| AU7 | [Podcast and voice cleanup studio](#au7-podcast-and-voice-cleanup-studio) | Audio and speech | Desktop or CLI app | None to Tiny |
| AU8 | [Speech dataset preparation tool](#au8-speech-dataset-preparation-tool) | Audio and speech | Desktop or CLI app | None to Tiny |
| DS1 | [Dataset assembly pipeline](#ds1-dataset-assembly-pipeline) | Data and datasets | Desktop or CLI app | None |
| DS2 | [Chat-data converter and validator](#ds2-chat-data-converter-and-validator) | Data and datasets | Single-file tool | None |
| DS3 | [Tokenizer and token-file builder](#ds3-tokenizer-and-token-file-builder) | Data and datasets | Desktop or CLI app | None |
| DS4 | [Dataset quality report](#ds4-dataset-quality-report) | Data and datasets | Desktop or CLI app | None |
| DS5 | [Annotation format converter](#ds5-annotation-format-converter) | Data and datasets | Single-file tool | None |
| SV1 | [OpenAI-compatible local model server](#sv1-openai-compatible-local-model-server) | Serving and APIs | Service or API | Small to Large |
| SV3 | [Browser chat page](#sv3-browser-chat-page) | Serving and APIs | Service or API | Small to Medium |
| SV4 | [Embedding API](#sv4-embedding-api) | Serving and APIs | Service or API | Tiny to Small |
| CL5 | [Link benchmark and calibration](#cl5-link-benchmark-and-calibration) | Cluster and distributed | Multi-machine platform | None |
| PF1 | [Device health checker](#pf1-device-health-checker) | Devices, benchmarking and profiling | Desktop or CLI app | None or Small |
| PF2 | [Model benchmark suite](#pf2-model-benchmark-suite) | Devices, benchmarking and profiling | Desktop or CLI app | Small to Large |
| PF3 | [Inference and training profiler](#pf3-inference-and-training-profiler) | Devices, benchmarking and profiling | Desktop or CLI app | Small to Medium |
| PF4 | [Model memory planner](#pf4-model-memory-planner) | Devices, benchmarking and profiling | Single-file tool | Small to Large |
| PF7 | [Android device bring-up](#pf7-android-device-bring-up) | Devices, benchmarking and profiling | Desktop or CLI app | None |
| IX1 | [ONNX converter with verification](#ix1-onnx-converter-with-verification) | Interchange and packaging | Desktop or CLI app | Tiny to Small |
| IX2 | [Model format converter](#ix2-model-format-converter) | Interchange and packaging | Single-file tool | Small to Large |
| IX3 | [Model cache manager](#ix3-model-cache-manager) | Interchange and packaging | Desktop or CLI app | None |
| IX4 | [Deployment packager](#ix4-deployment-packager) | Interchange and packaging | Single-file tool | Tiny to Small |
| IX5 | [Checkpoint diff tool](#ix5-checkpoint-diff-tool) | Interchange and packaging | Single-file tool | Small to Medium |
| EX3 | [Audio processor or image transform plug-in](#ex3-audio-processor-or-image-transform-plug-in) | Library extension and conformance | Desktop or CLI app | None |
| EX5 | [Dataset source or format plug-in](#ex5-dataset-source-or-format-plug-in) | Library extension and conformance | Desktop or CLI app | None |

### Medium (49)

| ID | Application | Category | Scope | Model size |
|---|---|---|---|---|
| TX6 | [Large-model chat on a modest machine](#tx6-large-model-chat-on-a-modest-machine) | Text and chat | Desktop or CLI app | Medium to Large |
| TX9 | [Faster chat with a draft model](#tx9-faster-chat-with-a-draft-model) | Text and chat | Desktop or CLI app | Small to Large |
| RS2 | [Hybrid search service](#rs2-hybrid-search-service) | Retrieval and search | Service or API | Tiny to Small |
| RS3 | [Custom embedding model trainer](#rs3-custom-embedding-model-trainer) | Retrieval and search | Desktop or CLI app | Tiny to Small |
| RS4 | [Reranking search pipeline](#rs4-reranking-search-pipeline) | Retrieval and search | Service or API | Tiny to Small |
| RS6 | [PDF knowledge base](#rs6-pdf-knowledge-base) | Retrieval and search | Service or API | Small to Medium |
| AG4 | [Server-side agent API](#ag4-server-side-agent-api) | Agents and tools | Service or API | Small to Medium |
| AG5 | [Web research helper](#ag5-web-research-helper) | Agents and tools | Desktop or CLI app | Small to Medium |
| CD2 | [Sandboxed build fixer](#cd2-sandboxed-build-fixer) | Code tools | Service or API | Medium to Large |
| CD3 | [Code completion server](#cd3-code-completion-server) | Code tools | Service or API | Small to Medium |
| CD4 | [Coding benchmark runner](#cd4-coding-benchmark-runner) | Code tools | Desktop or CLI app | Medium to Large |
| TR1 | [LoRA fine-tuning studio](#tr1-lora-fine-tuning-studio) | Training and fine-tuning | Desktop or CLI app | Small to Medium |
| TR2 | [Preference tuning pipeline](#tr2-preference-tuning-pipeline) | Training and fine-tuning | Desktop or CLI app | Small to Medium |
| TR3 | [Knowledge distillation workshop](#tr3-knowledge-distillation-workshop) | Training and fine-tuning | Desktop or CLI app | Small to Large |
| TR5 | [Vision-language fine-tuning for documents](#tr5-vision-language-fine-tuning-for-documents) | Training and fine-tuning | Desktop or CLI app | Medium |
| ML3 | [Time-series forecaster](#ml3-time-series-forecaster) | Model building and classic ML | Desktop or CLI app | Tiny |
| ML6 | [Text classifier on a BERT encoder](#ml6-text-classifier-on-a-bert-encoder) | Model building and classic ML | Service or API | Tiny to Small |
| RL4 | [Judge-model reward pipeline](#rl4-judge-model-reward-pipeline) | Reinforcement learning | Desktop or CLI app | Small to Medium |
| RL6 | [Feedback-driven assistant tuning](#rl6-feedback-driven-assistant-tuning) | Reinforcement learning | Service or API | Small to Medium |
| DC4 | [PDF form filler](#dc4-pdf-form-filler) | Documents and PDF | Service or API | None |
| DC5 | [PDF signing and verification service](#dc5-pdf-signing-and-verification-service) | Documents and PDF | Service or API | None |
| DC6 | [Searchable PDF maker for scans](#dc6-searchable-pdf-maker-for-scans) | Documents and PDF | Desktop or CLI app | Tiny or Medium |
| DC8 | [Report and letter generator](#dc8-report-and-letter-generator) | Documents and PDF | Service or API | None |
| IM3 | [Handwriting font maker](#im3-handwriting-font-maker) | Imaging, fonts and synthetic data | Desktop or CLI app | None |
| IM5 | [Multilingual text renderer](#im5-multilingual-text-renderer) | Imaging, fonts and synthetic data | Service or API | None |
| VS3 | [Semantic segmentation tool](#vs3-semantic-segmentation-tool) | Vision and OCR | Desktop or CLI app | Tiny |
| VS4 | [Text-line OCR engine](#vs4-text-line-ocr-engine) | Vision and OCR | Desktop or CLI app | Tiny |
| VS6 | [Visual question-answering API](#vs6-visual-question-answering-api) | Vision and OCR | Service or API | Medium |
| VS8 | [Mark and region reader](#vs8-mark-and-region-reader) | Vision and OCR | Desktop or CLI app | Tiny |
| AU4 | [Consented voice cloning](#au4-consented-voice-cloning) | Audio and speech | Desktop or CLI app | Tiny to Small |
| AU5 | [Custom voice fine-tuning](#au5-custom-voice-fine-tuning) | Audio and speech | Desktop or CLI app | Tiny |
| AU6 | [Speech recognition fine-tuning](#au6-speech-recognition-fine-tuning) | Audio and speech | Desktop or CLI app | Tiny to Small |
| AU10 | [Voice assistant](#au10-voice-assistant) | Audio and speech | Desktop or CLI app | Tiny to Medium |
| DS6 | [Teacher-labelled dataset generator](#ds6-teacher-labelled-dataset-generator) | Data and datasets | Desktop or CLI app | Medium to Large |
| SV2 | [Team model gateway](#sv2-team-model-gateway) | Serving and APIs | Service or API | Small to Large |
| SV5 | [Custom ASP.NET Core app with the engine](#sv5-custom-aspnet-core-app-with-the-engine) | Serving and APIs | Service or API | Tiny to Medium |
| SV6 | [ONNX model serving](#sv6-onnx-model-serving) | Serving and APIs | Service or API | Tiny to Small |
| CL1 | [Cluster planner and simulator](#cl1-cluster-planner-and-simulator) | Cluster and distributed | Multi-machine platform | Tiny to Medium |
| CL4 | [Fault-tolerance testbed](#cl4-fault-tolerance-testbed) | Cluster and distributed | Multi-machine platform | Tiny to Small |
| MB1 | [On-device chat app](#mb1-on-device-chat-app) | Mobile and desktop apps | Mobile app | Small to Medium |
| MB2 | [Offline voice notes](#mb2-offline-voice-notes) | Mobile and desktop apps | Mobile app | Tiny to Small |
| MB3 | [Phone document scanner](#mb3-phone-document-scanner) | Mobile and desktop apps | Mobile app | Small to Medium |
| MB4 | [Read-aloud app](#mb4-read-aloud-app) | Mobile and desktop apps | Mobile app | Tiny |
| MB5 | [Field audio recorder with live cleanup](#mb5-field-audio-recorder-with-live-cleanup) | Mobile and desktop apps | Mobile app | None to Tiny |
| MB6 | [Desktop AI workbench](#mb6-desktop-ai-workbench) | Mobile and desktop apps | Desktop or CLI app | Tiny to Medium |
| PF6 | [Telemetry exporter](#pf6-telemetry-exporter) | Devices, benchmarking and profiling | Service or API | None |
| EX2 | [Conformance suite for an implementation](#ex2-conformance-suite-for-an-implementation) | Library extension and conformance | Desktop or CLI app | None |
| PL6 | [Typesetting QA against HarfBuzz](#pl6-typesetting-qa-against-harfbuzz) | Planned capabilities | Desktop or CLI app | None |
| PL7 | [Shared application starter kit](#pl7-shared-application-starter-kit) | Planned capabilities | Desktop or CLI app | None |

### Large (20)

| ID | Application | Category | Scope | Model size |
|---|---|---|---|---|
| TR4 | [Small language model from scratch](#tr4-small-language-model-from-scratch) | Training and fine-tuning | Desktop or CLI app | Tiny to Small |
| RL2 | [Reasoning tuner with verifiable rewards](#rl2-reasoning-tuner-with-verifiable-rewards) | Reinforcement learning | Desktop or CLI app | Small to Medium |
| RL3 | [Coding-agent RL trainer](#rl3-coding-agent-rl-trainer) | Reinforcement learning | Desktop or CLI app | Small to Medium |
| RL5 | [Custom simulation environment platform](#rl5-custom-simulation-environment-platform) | Reinforcement learning | Desktop or CLI app | Tiny |
| VS2 | [Object detection pipeline](#vs2-object-detection-pipeline) | Vision and OCR | Desktop or CLI app | Tiny to Small |
| VS7 | [From-scratch vision-language model](#vs7-from-scratch-vision-language-model) | Vision and OCR | Desktop or CLI app | Small to Medium |
| AU9 | [Small on-device speech recognizer](#au9-small-on-device-speech-recognizer) | Audio and speech | Desktop or CLI app | Tiny |
| AU11 | [Audio-language chat](#au11-audio-language-chat) | Audio and speech | Desktop or CLI app | Small to Medium |
| SV7 | [Schema-constrained JSON API](#sv7-schema-constrained-json-api) | Serving and APIs | Service or API | Small to Medium |
| CL2 | [Multi-machine data-parallel training](#cl2-multi-machine-data-parallel-training) | Cluster and distributed | Multi-machine platform | Small to Medium |
| CL3 | [Pipeline-parallel pre-training](#cl3-pipeline-parallel-pre-training) | Cluster and distributed | Multi-machine platform | Medium to Large |
| CL6 | [Multi-host serving tier](#cl6-multi-host-serving-tier) | Cluster and distributed | Multi-machine platform | Large |
| PF5 | [Custom kernel development kit](#pf5-custom-kernel-development-kit) | Devices, benchmarking and profiling | Desktop or CLI app | None |
| EX1 | [New model family plug-in](#ex1-new-model-family-plug-in) | Library extension and conformance | Desktop or CLI app | Small to Large |
| EX4 | [New device backend](#ex4-new-device-backend) | Library extension and conformance | Desktop or CLI app | None |
| PL1 | [Text-to-image generator](#pl1-text-to-image-generator) | Planned capabilities | Desktop or CLI app | Small to Medium |
| PL2 | [Audio and music generation by diffusion](#pl2-audio-and-music-generation-by-diffusion) | Planned capabilities | Desktop or CLI app | Small to Medium |
| PL3 | [Video captioning and frame analysis](#pl3-video-captioning-and-frame-analysis) | Planned capabilities | Desktop or CLI app | Medium |
| PL4 | [Office document reader and converter](#pl4-office-document-reader-and-converter) | Planned capabilities | Desktop or CLI app | None |
| PL5 | [iPhone and Mac app on Apple hardware](#pl5-iphone-and-mac-app-on-apple-hardware) | Planned capabilities | Mobile app | Small to Medium |

## By model size

An application that works with several classes is listed under each of them.

### None (40)

| ID | Application | Families or models | Size |
|---|---|---|---|
| RS5 | [Retrieval quality harness](#rs5-retrieval-quality-harness) | BERT, T5 encoders or a decoder's hidden states | Small |
| AG2 | [MCP tool server for in-house tools](#ag2-mcp-tool-server-for-in-house-tools) | no model | Small |
| CD5 | [Code dataset builder](#cd5-code-dataset-builder) | no model | Small |
| CD6 | [Prompt and tokenizer inspector](#cd6-prompt-and-tokenizer-inspector) | any family's tokenizer | Small |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | any trained model | Small |
| DC1 | [PDF content extractor](#dc1-pdf-content-extractor) | no model | Small |
| DC2 | [PDF redaction tool](#dc2-pdf-redaction-tool) | no model | Small |
| DC3 | [PDF page organizer](#dc3-pdf-page-organizer) | no model | Small |
| DC4 | [PDF form filler](#dc4-pdf-form-filler) | no model | Medium |
| DC5 | [PDF signing and verification service](#dc5-pdf-signing-and-verification-service) | no model | Medium |
| DC7 | [PDF thumbnailer and renderer](#dc7-pdf-thumbnailer-and-renderer) | no model | Small |
| DC8 | [Report and letter generator](#dc8-report-and-letter-generator) | no model | Medium |
| DC9 | [PDF protection tool](#dc9-pdf-protection-tool) | no model | Small |
| IM1 | [Synthetic OCR training-set generator](#im1-synthetic-ocr-training-set-generator) | no model | Small |
| IM2 | [Font checker and subsetter](#im2-font-checker-and-subsetter) | no model | Small |
| IM3 | [Handwriting font maker](#im3-handwriting-font-maker) | no model | Medium |
| IM4 | [Image batch processor](#im4-image-batch-processor) | no model | Small |
| IM5 | [Multilingual text renderer](#im5-multilingual-text-renderer) | no model | Medium |
| IM6 | [Text corpus generator](#im6-text-corpus-generator) | no model | Small |
| AU7 | [Podcast and voice cleanup studio](#au7-podcast-and-voice-cleanup-studio) | RNNoise (Idrak.Audio.Plugins) or no model | Small |
| AU8 | [Speech dataset preparation tool](#au8-speech-dataset-preparation-tool) | IdrakAudio CTC models for alignment (Idrak.Audio.Plugins) | Small |
| DS1 | [Dataset assembly pipeline](#ds1-dataset-assembly-pipeline) | no model | Small |
| DS2 | [Chat-data converter and validator](#ds2-chat-data-converter-and-validator) | no model | Small |
| DS3 | [Tokenizer and token-file builder](#ds3-tokenizer-and-token-file-builder) | no model | Small |
| DS4 | [Dataset quality report](#ds4-dataset-quality-report) | a model's tokenizer only | Small |
| DS5 | [Annotation format converter](#ds5-annotation-format-converter) | no model | Small |
| CL5 | [Link benchmark and calibration](#cl5-link-benchmark-and-calibration) | no model | Small |
| MB5 | [Field audio recorder with live cleanup](#mb5-field-audio-recorder-with-live-cleanup) | RNNoise (Idrak.Audio.Plugins) or no model | Medium |
| PF1 | [Device health checker](#pf1-device-health-checker) | no model, or the model being checked | Small |
| PF5 | [Custom kernel development kit](#pf5-custom-kernel-development-kit) | no model | Large |
| PF6 | [Telemetry exporter](#pf6-telemetry-exporter) | no model | Medium |
| PF7 | [Android device bring-up](#pf7-android-device-bring-up) | no model | Small |
| IX3 | [Model cache manager](#ix3-model-cache-manager) | any | Small |
| EX2 | [Conformance suite for an implementation](#ex2-conformance-suite-for-an-implementation) | no model | Medium |
| EX3 | [Audio processor or image transform plug-in](#ex3-audio-processor-or-image-transform-plug-in) | no model | Small |
| EX4 | [New device backend](#ex4-new-device-backend) | no model | Large |
| EX5 | [Dataset source or format plug-in](#ex5-dataset-source-or-format-plug-in) | no model | Small |
| PL4 | [Office document reader and converter](#pl4-office-document-reader-and-converter) | no model | Large |
| PL6 | [Typesetting QA against HarfBuzz](#pl6-typesetting-qa-against-harfbuzz) | no model | Medium |
| PL7 | [Shared application starter kit](#pl7-shared-application-starter-kit) | no model | Medium |

### Tiny (42)

| ID | Application | Families or models | Size |
|---|---|---|---|
| RS2 | [Hybrid search service](#rs2-hybrid-search-service) | BERT, T5 encoders (Idrak.Text.Plugins) | Medium |
| RS3 | [Custom embedding model trainer](#rs3-custom-embedding-model-trainer) | BERT (Idrak.Text.Plugins) | Medium |
| RS4 | [Reranking search pipeline](#rs4-reranking-search-pipeline) | BERT (Idrak.Text.Plugins) | Medium |
| RS5 | [Retrieval quality harness](#rs5-retrieval-quality-harness) | BERT, T5 encoders or a decoder's hidden states | Small |
| TR4 | [Small language model from scratch](#tr4-small-language-model-from-scratch) | Llama, Qwen2, Qwen3, Mistral, Gemma layouts (Idrak.Text.Plugins) | Large |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | any trained model | Small |
| ML1 | [Tabular predictor builder](#ml1-tabular-predictor-builder) | a network built from scratch | Small |
| ML2 | [Prediction microservice](#ml2-prediction-microservice) | a model package (`.ikm`) | Small |
| ML3 | [Time-series forecaster](#ml3-time-series-forecaster) | a network built from scratch | Medium |
| ML4 | [Neural network teaching lab](#ml4-neural-network-teaching-lab) | networks built from scratch | Small |
| ML5 | [Network design advisor](#ml5-network-design-advisor) | networks built from scratch, or a base model for LoRA | Small |
| ML6 | [Text classifier on a BERT encoder](#ml6-text-classifier-on-a-bert-encoder) | BERT (Idrak.Text.Plugins) | Medium |
| RL1 | [Classic-control RL lab](#rl1-classic-control-rl-lab) | small policy networks | Small |
| RL5 | [Custom simulation environment platform](#rl5-custom-simulation-environment-platform) | small policy networks | Large |
| RL7 | [Bandit testing simulator](#rl7-bandit-testing-simulator) | small policy networks | Small |
| DC6 | [Searchable PDF maker for scans](#dc6-searchable-pdf-maker-for-scans) | CRNN (Idrak.Vision.Plugins) or Qwen2.5-VL, Gemma 3 (Idrak.Vision.Plugins) | Medium |
| VS1 | [Image classifier trainer](#vs1-image-classifier-trainer) | a CNN built from scratch, or an imported ONNX backbone | Small |
| VS2 | [Object detection pipeline](#vs2-object-detection-pipeline) | a detector imported from ONNX or built with the network builder | Large |
| VS3 | [Semantic segmentation tool](#vs3-semantic-segmentation-tool) | a U-Net-style network built from scratch | Medium |
| VS4 | [Text-line OCR engine](#vs4-text-line-ocr-engine) | CRNN (Idrak.Vision.Plugins) | Medium |
| VS8 | [Mark and region reader](#vs8-mark-and-region-reader) | a small CNN built from scratch | Medium |
| AU1 | [Meeting and lecture transcriber](#au1-meeting-and-lecture-transcriber) | Whisper (Idrak.Audio.Plugins) | Small |
| AU2 | [Live captioning](#au2-live-captioning) | Whisper (Idrak.Audio.Plugins) | Small |
| AU3 | [Article read-aloud](#au3-article-read-aloud) | VITS (MMS-TTS voices; Idrak.Audio.Plugins) | Small |
| AU4 | [Consented voice cloning](#au4-consented-voice-cloning) | OpenVoice with VITS voices (Idrak.Audio.Plugins) | Medium |
| AU5 | [Custom voice fine-tuning](#au5-custom-voice-fine-tuning) | VITS (Idrak.Audio.Plugins) | Medium |
| AU6 | [Speech recognition fine-tuning](#au6-speech-recognition-fine-tuning) | Whisper (Idrak.Audio.Plugins) | Medium |
| AU7 | [Podcast and voice cleanup studio](#au7-podcast-and-voice-cleanup-studio) | RNNoise (Idrak.Audio.Plugins) or no model | Small |
| AU8 | [Speech dataset preparation tool](#au8-speech-dataset-preparation-tool) | IdrakAudio CTC models for alignment (Idrak.Audio.Plugins) | Small |
| AU9 | [Small on-device speech recognizer](#au9-small-on-device-speech-recognizer) | IdrakAudio (Idrak.Audio.Plugins) | Large |
| AU10 | [Voice assistant](#au10-voice-assistant) | Whisper, VITS and a chat family | Medium |
| SV4 | [Embedding API](#sv4-embedding-api) | BERT, T5 encoders or a decoder's hidden states | Small |
| SV5 | [Custom ASP.NET Core app with the engine](#sv5-custom-aspnet-core-app-with-the-engine) | model packages and the families in Idrak.Text.Plugins | Medium |
| SV6 | [ONNX model serving](#sv6-onnx-model-serving) | any single-input ONNX model | Medium |
| CL1 | [Cluster planner and simulator](#cl1-cluster-planner-and-simulator) | any model a training command trains | Medium |
| CL4 | [Fault-tolerance testbed](#cl4-fault-tolerance-testbed) | any model a training command trains | Medium |
| MB2 | [Offline voice notes](#mb2-offline-voice-notes) | Whisper (Idrak.Audio.Plugins) | Medium |
| MB4 | [Read-aloud app](#mb4-read-aloud-app) | VITS (Idrak.Audio.Plugins) | Medium |
| MB5 | [Field audio recorder with live cleanup](#mb5-field-audio-recorder-with-live-cleanup) | RNNoise (Idrak.Audio.Plugins) or no model | Medium |
| MB6 | [Desktop AI workbench](#mb6-desktop-ai-workbench) | the families the app hands over | Medium |
| IX1 | [ONNX converter with verification](#ix1-onnx-converter-with-verification) | any single-input network | Small |
| IX4 | [Deployment packager](#ix4-deployment-packager) | models built with the library | Small |

### Small (65)

| ID | Application | Families or models | Size |
|---|---|---|---|
| TX1 | [Local chat assistant](#tx1-local-chat-assistant) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX2 | [Batch content generator](#tx2-batch-content-generator) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX3 | [Summarizer and rewriter with an encoder-decoder](#tx3-summarizer-and-rewriter-with-an-encoder-decoder) | T5, mT5 (Idrak.Text.Plugins) | Small |
| TX4 | [Text continuation and writing aid](#tx4-text-continuation-and-writing-aid) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX5 | [Model comparison workbench](#tx5-model-comparison-workbench) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX7 | [Zero-shot text classifier](#tx7-zero-shot-text-classifier) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX8 | [Email-to-JSON extractor](#tx8-email-to-json-extractor) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX9 | [Faster chat with a draft model](#tx9-faster-chat-with-a-draft-model) | two sizes of one family, such as Qwen3 0.6B drafting for Qwen3 8B (Idrak.Text.Plugins) | Medium |
| RS1 | [Document Q&A over a folder](#rs1-document-qa-over-a-folder) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| RS2 | [Hybrid search service](#rs2-hybrid-search-service) | BERT, T5 encoders (Idrak.Text.Plugins) | Medium |
| RS3 | [Custom embedding model trainer](#rs3-custom-embedding-model-trainer) | BERT (Idrak.Text.Plugins) | Medium |
| RS4 | [Reranking search pipeline](#rs4-reranking-search-pipeline) | BERT (Idrak.Text.Plugins) | Medium |
| RS5 | [Retrieval quality harness](#rs5-retrieval-quality-harness) | BERT, T5 encoders or a decoder's hidden states | Small |
| RS6 | [PDF knowledge base](#rs6-pdf-knowledge-base) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| AG1 | [Tool-using assistant with C# tools](#ag1-tool-using-assistant-with-c-tools) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| AG3 | [MCP-connected local assistant](#ag3-mcp-connected-local-assistant) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| AG4 | [Server-side agent API](#ag4-server-side-agent-api) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| AG5 | [Web research helper](#ag5-web-research-helper) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| AG6 | [Local models as tools for other assistants](#ag6-local-models-as-tools-for-other-assistants) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| CD3 | [Code completion server](#cd3-code-completion-server) | Qwen2.5-Coder, Qwen3-Coder, CodeGemma, Codestral, DeepSeek-Coder formats (Idrak.Text.Plugins) | Medium |
| TR1 | [LoRA fine-tuning studio](#tr1-lora-fine-tuning-studio) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| TR2 | [Preference tuning pipeline](#tr2-preference-tuning-pipeline) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| TR3 | [Knowledge distillation workshop](#tr3-knowledge-distillation-workshop) | a large teacher and a small student of the families in Idrak.Text.Plugins (for example Qwen3 8B to Qwen3 0.6B) | Medium |
| TR4 | [Small language model from scratch](#tr4-small-language-model-from-scratch) | Llama, Qwen2, Qwen3, Mistral, Gemma layouts (Idrak.Text.Plugins) | Large |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | any trained model | Small |
| ML5 | [Network design advisor](#ml5-network-design-advisor) | networks built from scratch, or a base model for LoRA | Small |
| ML6 | [Text classifier on a BERT encoder](#ml6-text-classifier-on-a-bert-encoder) | BERT (Idrak.Text.Plugins) | Medium |
| RL2 | [Reasoning tuner with verifiable rewards](#rl2-reasoning-tuner-with-verifiable-rewards) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| RL3 | [Coding-agent RL trainer](#rl3-coding-agent-rl-trainer) | Qwen coder checkpoints (Idrak.Text.Plugins) | Large |
| RL4 | [Judge-model reward pipeline](#rl4-judge-model-reward-pipeline) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| RL6 | [Feedback-driven assistant tuning](#rl6-feedback-driven-assistant-tuning) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| VS2 | [Object detection pipeline](#vs2-object-detection-pipeline) | a detector imported from ONNX or built with the network builder | Large |
| VS7 | [From-scratch vision-language model](#vs7-from-scratch-vision-language-model) | IdrakVision (Idrak.Vision.Plugins) | Large |
| AU1 | [Meeting and lecture transcriber](#au1-meeting-and-lecture-transcriber) | Whisper (Idrak.Audio.Plugins) | Small |
| AU2 | [Live captioning](#au2-live-captioning) | Whisper (Idrak.Audio.Plugins) | Small |
| AU4 | [Consented voice cloning](#au4-consented-voice-cloning) | OpenVoice with VITS voices (Idrak.Audio.Plugins) | Medium |
| AU6 | [Speech recognition fine-tuning](#au6-speech-recognition-fine-tuning) | Whisper (Idrak.Audio.Plugins) | Medium |
| AU10 | [Voice assistant](#au10-voice-assistant) | Whisper, VITS and a chat family | Medium |
| AU11 | [Audio-language chat](#au11-audio-language-chat) | IdrakAudio audio-language (Idrak.Audio.Plugins) | Large |
| SV1 | [OpenAI-compatible local model server](#sv1-openai-compatible-local-model-server) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| SV2 | [Team model gateway](#sv2-team-model-gateway) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| SV3 | [Browser chat page](#sv3-browser-chat-page) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| SV4 | [Embedding API](#sv4-embedding-api) | BERT, T5 encoders or a decoder's hidden states | Small |
| SV5 | [Custom ASP.NET Core app with the engine](#sv5-custom-aspnet-core-app-with-the-engine) | model packages and the families in Idrak.Text.Plugins | Medium |
| SV6 | [ONNX model serving](#sv6-onnx-model-serving) | any single-input ONNX model | Medium |
| SV7 | [Schema-constrained JSON API](#sv7-schema-constrained-json-api) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| CL1 | [Cluster planner and simulator](#cl1-cluster-planner-and-simulator) | any model a training command trains | Medium |
| CL2 | [Multi-machine data-parallel training](#cl2-multi-machine-data-parallel-training) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| CL4 | [Fault-tolerance testbed](#cl4-fault-tolerance-testbed) | any model a training command trains | Medium |
| MB1 | [On-device chat app](#mb1-on-device-chat-app) | Qwen3 and Gemma 3 small checkpoints (Idrak.Text.Plugins) | Medium |
| MB2 | [Offline voice notes](#mb2-offline-voice-notes) | Whisper (Idrak.Audio.Plugins) | Medium |
| MB3 | [Phone document scanner](#mb3-phone-document-scanner) | Qwen2-VL, Qwen2.5-VL, Gemma 3 (Idrak.Vision.Plugins) | Medium |
| MB6 | [Desktop AI workbench](#mb6-desktop-ai-workbench) | the families the app hands over | Medium |
| PF1 | [Device health checker](#pf1-device-health-checker) | no model, or the model being checked | Small |
| PF2 | [Model benchmark suite](#pf2-model-benchmark-suite) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| PF3 | [Inference and training profiler](#pf3-inference-and-training-profiler) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| PF4 | [Model memory planner](#pf4-model-memory-planner) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| IX1 | [ONNX converter with verification](#ix1-onnx-converter-with-verification) | any single-input network | Small |
| IX2 | [Model format converter](#ix2-model-format-converter) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| IX4 | [Deployment packager](#ix4-deployment-packager) | models built with the library | Small |
| IX5 | [Checkpoint diff tool](#ix5-checkpoint-diff-tool) | any | Small |
| EX1 | [New model family plug-in](#ex1-new-model-family-plug-in) | the new family | Large |
| PL1 | [Text-to-image generator](#pl1-text-to-image-generator) | none yet | Large |
| PL2 | [Audio and music generation by diffusion](#pl2-audio-and-music-generation-by-diffusion) | none yet | Large |
| PL5 | [iPhone and Mac app on Apple hardware](#pl5-iphone-and-mac-app-on-apple-hardware) | any | Large |

### Medium (57)

| ID | Application | Families or models | Size |
|---|---|---|---|
| TX1 | [Local chat assistant](#tx1-local-chat-assistant) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX2 | [Batch content generator](#tx2-batch-content-generator) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX4 | [Text continuation and writing aid](#tx4-text-continuation-and-writing-aid) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX5 | [Model comparison workbench](#tx5-model-comparison-workbench) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX6 | [Large-model chat on a modest machine](#tx6-large-model-chat-on-a-modest-machine) | Mixtral, Qwen2-MoE, Qwen3-MoE, large Llama and Gemma checkpoints (Idrak.Text.Plugins) | Medium |
| TX7 | [Zero-shot text classifier](#tx7-zero-shot-text-classifier) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX8 | [Email-to-JSON extractor](#tx8-email-to-json-extractor) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| TX9 | [Faster chat with a draft model](#tx9-faster-chat-with-a-draft-model) | two sizes of one family, such as Qwen3 0.6B drafting for Qwen3 8B (Idrak.Text.Plugins) | Medium |
| RS1 | [Document Q&A over a folder](#rs1-document-qa-over-a-folder) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| RS6 | [PDF knowledge base](#rs6-pdf-knowledge-base) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| AG1 | [Tool-using assistant with C# tools](#ag1-tool-using-assistant-with-c-tools) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| AG3 | [MCP-connected local assistant](#ag3-mcp-connected-local-assistant) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| AG4 | [Server-side agent API](#ag4-server-side-agent-api) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| AG5 | [Web research helper](#ag5-web-research-helper) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| AG6 | [Local models as tools for other assistants](#ag6-local-models-as-tools-for-other-assistants) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| CD1 | [Repository coding agent](#cd1-repository-coding-agent) | Qwen2 and Qwen3 coder checkpoints and other chat families (Idrak.Text.Plugins) | Small |
| CD2 | [Sandboxed build fixer](#cd2-sandboxed-build-fixer) | Qwen coder checkpoints (Idrak.Text.Plugins) | Medium |
| CD3 | [Code completion server](#cd3-code-completion-server) | Qwen2.5-Coder, Qwen3-Coder, CodeGemma, Codestral, DeepSeek-Coder formats (Idrak.Text.Plugins) | Medium |
| CD4 | [Coding benchmark runner](#cd4-coding-benchmark-runner) | coder checkpoints (Idrak.Text.Plugins) | Medium |
| TR1 | [LoRA fine-tuning studio](#tr1-lora-fine-tuning-studio) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| TR2 | [Preference tuning pipeline](#tr2-preference-tuning-pipeline) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| TR3 | [Knowledge distillation workshop](#tr3-knowledge-distillation-workshop) | a large teacher and a small student of the families in Idrak.Text.Plugins (for example Qwen3 8B to Qwen3 0.6B) | Medium |
| TR5 | [Vision-language fine-tuning for documents](#tr5-vision-language-fine-tuning-for-documents) | Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA (Idrak.Vision.Plugins) | Medium |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | any trained model | Small |
| RL2 | [Reasoning tuner with verifiable rewards](#rl2-reasoning-tuner-with-verifiable-rewards) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| RL3 | [Coding-agent RL trainer](#rl3-coding-agent-rl-trainer) | Qwen coder checkpoints (Idrak.Text.Plugins) | Large |
| RL4 | [Judge-model reward pipeline](#rl4-judge-model-reward-pipeline) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| RL6 | [Feedback-driven assistant tuning](#rl6-feedback-driven-assistant-tuning) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| DC6 | [Searchable PDF maker for scans](#dc6-searchable-pdf-maker-for-scans) | CRNN (Idrak.Vision.Plugins) or Qwen2.5-VL, Gemma 3 (Idrak.Vision.Plugins) | Medium |
| VS5 | [Page reader with a vision-language model](#vs5-page-reader-with-a-vision-language-model) | Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA (Idrak.Vision.Plugins) | Small |
| VS6 | [Visual question-answering API](#vs6-visual-question-answering-api) | Qwen2-VL, Qwen2.5-VL, Gemma 3, LLaVA (Idrak.Vision.Plugins) | Medium |
| VS7 | [From-scratch vision-language model](#vs7-from-scratch-vision-language-model) | IdrakVision (Idrak.Vision.Plugins) | Large |
| AU1 | [Meeting and lecture transcriber](#au1-meeting-and-lecture-transcriber) | Whisper (Idrak.Audio.Plugins) | Small |
| AU10 | [Voice assistant](#au10-voice-assistant) | Whisper, VITS and a chat family | Medium |
| AU11 | [Audio-language chat](#au11-audio-language-chat) | IdrakAudio audio-language (Idrak.Audio.Plugins) | Large |
| DS6 | [Teacher-labelled dataset generator](#ds6-teacher-labelled-dataset-generator) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| SV1 | [OpenAI-compatible local model server](#sv1-openai-compatible-local-model-server) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| SV2 | [Team model gateway](#sv2-team-model-gateway) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| SV3 | [Browser chat page](#sv3-browser-chat-page) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| SV5 | [Custom ASP.NET Core app with the engine](#sv5-custom-aspnet-core-app-with-the-engine) | model packages and the families in Idrak.Text.Plugins | Medium |
| SV7 | [Schema-constrained JSON API](#sv7-schema-constrained-json-api) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| CL1 | [Cluster planner and simulator](#cl1-cluster-planner-and-simulator) | any model a training command trains | Medium |
| CL2 | [Multi-machine data-parallel training](#cl2-multi-machine-data-parallel-training) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| CL3 | [Pipeline-parallel pre-training](#cl3-pipeline-parallel-pre-training) | Llama, Qwen2, Qwen3, Mistral, Gemma layouts (Idrak.Text.Plugins) | Large |
| MB1 | [On-device chat app](#mb1-on-device-chat-app) | Qwen3 and Gemma 3 small checkpoints (Idrak.Text.Plugins) | Medium |
| MB3 | [Phone document scanner](#mb3-phone-document-scanner) | Qwen2-VL, Qwen2.5-VL, Gemma 3 (Idrak.Vision.Plugins) | Medium |
| MB6 | [Desktop AI workbench](#mb6-desktop-ai-workbench) | the families the app hands over | Medium |
| PF2 | [Model benchmark suite](#pf2-model-benchmark-suite) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| PF3 | [Inference and training profiler](#pf3-inference-and-training-profiler) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| PF4 | [Model memory planner](#pf4-model-memory-planner) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| IX2 | [Model format converter](#ix2-model-format-converter) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| IX5 | [Checkpoint diff tool](#ix5-checkpoint-diff-tool) | any | Small |
| EX1 | [New model family plug-in](#ex1-new-model-family-plug-in) | the new family | Large |
| PL1 | [Text-to-image generator](#pl1-text-to-image-generator) | none yet | Large |
| PL2 | [Audio and music generation by diffusion](#pl2-audio-and-music-generation-by-diffusion) | none yet | Large |
| PL3 | [Video captioning and frame analysis](#pl3-video-captioning-and-frame-analysis) | Qwen2-VL, Qwen2.5-VL, Gemma 3 for the frames | Large |
| PL5 | [iPhone and Mac app on Apple hardware](#pl5-iphone-and-mac-app-on-apple-hardware) | any | Large |

### Large (15)

| ID | Application | Families or models | Size |
|---|---|---|---|
| TX6 | [Large-model chat on a modest machine](#tx6-large-model-chat-on-a-modest-machine) | Mixtral, Qwen2-MoE, Qwen3-MoE, large Llama and Gemma checkpoints (Idrak.Text.Plugins) | Medium |
| TX9 | [Faster chat with a draft model](#tx9-faster-chat-with-a-draft-model) | two sizes of one family, such as Qwen3 0.6B drafting for Qwen3 8B (Idrak.Text.Plugins) | Medium |
| CD1 | [Repository coding agent](#cd1-repository-coding-agent) | Qwen2 and Qwen3 coder checkpoints and other chat families (Idrak.Text.Plugins) | Small |
| CD2 | [Sandboxed build fixer](#cd2-sandboxed-build-fixer) | Qwen coder checkpoints (Idrak.Text.Plugins) | Medium |
| CD4 | [Coding benchmark runner](#cd4-coding-benchmark-runner) | coder checkpoints (Idrak.Text.Plugins) | Medium |
| TR3 | [Knowledge distillation workshop](#tr3-knowledge-distillation-workshop) | a large teacher and a small student of the families in Idrak.Text.Plugins (for example Qwen3 8B to Qwen3 0.6B) | Medium |
| DS6 | [Teacher-labelled dataset generator](#ds6-teacher-labelled-dataset-generator) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| SV1 | [OpenAI-compatible local model server](#sv1-openai-compatible-local-model-server) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| SV2 | [Team model gateway](#sv2-team-model-gateway) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Medium |
| CL3 | [Pipeline-parallel pre-training](#cl3-pipeline-parallel-pre-training) | Llama, Qwen2, Qwen3, Mistral, Gemma layouts (Idrak.Text.Plugins) | Large |
| CL6 | [Multi-host serving tier](#cl6-multi-host-serving-tier) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Large |
| PF2 | [Model benchmark suite](#pf2-model-benchmark-suite) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| PF4 | [Model memory planner](#pf4-model-memory-planner) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| IX2 | [Model format converter](#ix2-model-format-converter) | Qwen2, Qwen3, Llama, Mistral, Gemma 1 to 3 (Idrak.Text.Plugins) | Small |
| EX1 | [New model family plug-in](#ex1-new-model-family-plug-in) | the new family | Large |

## By scope

### Single-file tool (14)

| ID | Application | Category | Size | Devices |
|---|---|---|---|---|
| TX4 | [Text continuation and writing aid](#tx4-text-continuation-and-writing-aid) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| TX8 | [Email-to-JSON extractor](#tx8-email-to-json-extractor) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| CD6 | [Prompt and tokenizer inspector](#cd6-prompt-and-tokenizer-inspector) | Code tools | Small | CPU (Windows, Linux, macOS, Android) |
| RL7 | [Bandit testing simulator](#rl7-bandit-testing-simulator) | Reinforcement learning | Small | CPU (Windows, Linux, macOS, Android) |
| DC7 | [PDF thumbnailer and renderer](#dc7-pdf-thumbnailer-and-renderer) | Documents and PDF | Small | CPU (Windows, Linux, macOS, Android) |
| DC9 | [PDF protection tool](#dc9-pdf-protection-tool) | Documents and PDF | Small | CPU (Windows, Linux, macOS, Android) |
| IM4 | [Image batch processor](#im4-image-batch-processor) | Imaging, fonts and synthetic data | Small | CPU (Windows, Linux, macOS, Android) |
| IM6 | [Text corpus generator](#im6-text-corpus-generator) | Imaging, fonts and synthetic data | Small | CPU (Windows, Linux, macOS, Android) |
| DS2 | [Chat-data converter and validator](#ds2-chat-data-converter-and-validator) | Data and datasets | Small | CPU (Windows, Linux, macOS, Android) |
| DS5 | [Annotation format converter](#ds5-annotation-format-converter) | Data and datasets | Small | CPU (Windows, Linux, macOS, Android) |
| PF4 | [Model memory planner](#pf4-model-memory-planner) | Devices, benchmarking and profiling | Small | CPU, CUDA, Vulkan, HIP, Android |
| IX2 | [Model format converter](#ix2-model-format-converter) | Interchange and packaging | Small | CPU, CUDA, Vulkan, HIP, Android |
| IX4 | [Deployment packager](#ix4-deployment-packager) | Interchange and packaging | Small | CPU (Windows, Linux, macOS, Android) |
| IX5 | [Checkpoint diff tool](#ix5-checkpoint-diff-tool) | Interchange and packaging | Small | CPU (Windows, Linux, macOS, Android) |

### Desktop or CLI app (79)

| ID | Application | Category | Size | Devices |
|---|---|---|---|---|
| TX1 | [Local chat assistant](#tx1-local-chat-assistant) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| TX2 | [Batch content generator](#tx2-batch-content-generator) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| TX3 | [Summarizer and rewriter with an encoder-decoder](#tx3-summarizer-and-rewriter-with-an-encoder-decoder) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| TX5 | [Model comparison workbench](#tx5-model-comparison-workbench) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| TX6 | [Large-model chat on a modest machine](#tx6-large-model-chat-on-a-modest-machine) | Text and chat | Medium | CPU, CUDA, Vulkan, HIP |
| TX7 | [Zero-shot text classifier](#tx7-zero-shot-text-classifier) | Text and chat | Small | CPU, CUDA, Vulkan, HIP, Android |
| TX9 | [Faster chat with a draft model](#tx9-faster-chat-with-a-draft-model) | Text and chat | Medium | CPU, CUDA, Vulkan, HIP |
| RS1 | [Document Q&A over a folder](#rs1-document-qa-over-a-folder) | Retrieval and search | Small | CPU, CUDA, Vulkan, HIP, Android |
| RS3 | [Custom embedding model trainer](#rs3-custom-embedding-model-trainer) | Retrieval and search | Medium | CPU, CUDA, Vulkan, HIP |
| RS5 | [Retrieval quality harness](#rs5-retrieval-quality-harness) | Retrieval and search | Small | CPU, CUDA, Vulkan, HIP, Android |
| AG1 | [Tool-using assistant with C# tools](#ag1-tool-using-assistant-with-c-tools) | Agents and tools | Small | CPU, CUDA, Vulkan, HIP, Android |
| AG3 | [MCP-connected local assistant](#ag3-mcp-connected-local-assistant) | Agents and tools | Small | CPU, CUDA, Vulkan, HIP, Android |
| AG5 | [Web research helper](#ag5-web-research-helper) | Agents and tools | Medium | CPU, CUDA, Vulkan, HIP, Android |
| CD1 | [Repository coding agent](#cd1-repository-coding-agent) | Code tools | Small | CPU, CUDA, Vulkan, HIP |
| CD4 | [Coding benchmark runner](#cd4-coding-benchmark-runner) | Code tools | Medium | CPU, CUDA, Vulkan, HIP |
| CD5 | [Code dataset builder](#cd5-code-dataset-builder) | Code tools | Small | CPU (Windows, Linux, macOS, Android) |
| TR1 | [LoRA fine-tuning studio](#tr1-lora-fine-tuning-studio) | Training and fine-tuning | Medium | CPU, CUDA, Vulkan, HIP |
| TR2 | [Preference tuning pipeline](#tr2-preference-tuning-pipeline) | Training and fine-tuning | Medium | CPU, CUDA, Vulkan, HIP |
| TR3 | [Knowledge distillation workshop](#tr3-knowledge-distillation-workshop) | Training and fine-tuning | Medium | CPU, CUDA, Vulkan, HIP |
| TR4 | [Small language model from scratch](#tr4-small-language-model-from-scratch) | Training and fine-tuning | Large | CPU, CUDA, Vulkan, HIP |
| TR5 | [Vision-language fine-tuning for documents](#tr5-vision-language-fine-tuning-for-documents) | Training and fine-tuning | Medium | CPU, CUDA, Vulkan, HIP |
| TR6 | [Training run tracker](#tr6-training-run-tracker) | Training and fine-tuning | Small | CPU (Windows, Linux, macOS, Android) |
| ML1 | [Tabular predictor builder](#ml1-tabular-predictor-builder) | Model building and classic ML | Small | CPU, CUDA, Vulkan, HIP, Android |
| ML3 | [Time-series forecaster](#ml3-time-series-forecaster) | Model building and classic ML | Medium | CPU, CUDA, Vulkan, HIP, Android |
| ML4 | [Neural network teaching lab](#ml4-neural-network-teaching-lab) | Model building and classic ML | Small | CPU, CUDA, Vulkan, HIP, Android |
| ML5 | [Network design advisor](#ml5-network-design-advisor) | Model building and classic ML | Small | CPU, CUDA, Vulkan, HIP, Android |
| RL1 | [Classic-control RL lab](#rl1-classic-control-rl-lab) | Reinforcement learning | Small | CPU, CUDA, Vulkan, HIP, Android |
| RL2 | [Reasoning tuner with verifiable rewards](#rl2-reasoning-tuner-with-verifiable-rewards) | Reinforcement learning | Large | CPU, CUDA, Vulkan, HIP |
| RL3 | [Coding-agent RL trainer](#rl3-coding-agent-rl-trainer) | Reinforcement learning | Large | CPU, CUDA, Vulkan, HIP |
| RL4 | [Judge-model reward pipeline](#rl4-judge-model-reward-pipeline) | Reinforcement learning | Medium | CPU, CUDA, Vulkan, HIP |
| RL5 | [Custom simulation environment platform](#rl5-custom-simulation-environment-platform) | Reinforcement learning | Large | CPU, CUDA, Vulkan, HIP, Android |
| DC1 | [PDF content extractor](#dc1-pdf-content-extractor) | Documents and PDF | Small | CPU (Windows, Linux, macOS, Android) |
| DC2 | [PDF redaction tool](#dc2-pdf-redaction-tool) | Documents and PDF | Small | CPU (Windows, Linux, macOS, Android) |
| DC3 | [PDF page organizer](#dc3-pdf-page-organizer) | Documents and PDF | Small | CPU (Windows, Linux, macOS, Android) |
| DC6 | [Searchable PDF maker for scans](#dc6-searchable-pdf-maker-for-scans) | Documents and PDF | Medium | CPU, CUDA, Vulkan, HIP |
| IM1 | [Synthetic OCR training-set generator](#im1-synthetic-ocr-training-set-generator) | Imaging, fonts and synthetic data | Small | CPU (Windows, Linux, macOS, Android) |
| IM2 | [Font checker and subsetter](#im2-font-checker-and-subsetter) | Imaging, fonts and synthetic data | Small | CPU (Windows, Linux, macOS, Android) |
| IM3 | [Handwriting font maker](#im3-handwriting-font-maker) | Imaging, fonts and synthetic data | Medium | CPU (Windows, Linux, macOS, Android) |
| VS1 | [Image classifier trainer](#vs1-image-classifier-trainer) | Vision and OCR | Small | CPU, CUDA, Vulkan, HIP, Android |
| VS2 | [Object detection pipeline](#vs2-object-detection-pipeline) | Vision and OCR | Large | CPU, CUDA, Vulkan, HIP |
| VS3 | [Semantic segmentation tool](#vs3-semantic-segmentation-tool) | Vision and OCR | Medium | CPU, CUDA, Vulkan, HIP |
| VS4 | [Text-line OCR engine](#vs4-text-line-ocr-engine) | Vision and OCR | Medium | CPU, CUDA, Vulkan, HIP, Android |
| VS5 | [Page reader with a vision-language model](#vs5-page-reader-with-a-vision-language-model) | Vision and OCR | Small | CPU, CUDA, Vulkan, HIP |
| VS7 | [From-scratch vision-language model](#vs7-from-scratch-vision-language-model) | Vision and OCR | Large | CPU, CUDA, Vulkan, HIP |
| VS8 | [Mark and region reader](#vs8-mark-and-region-reader) | Vision and OCR | Medium | CPU, CUDA, Vulkan, HIP, Android |
| AU1 | [Meeting and lecture transcriber](#au1-meeting-and-lecture-transcriber) | Audio and speech | Small | CPU, CUDA, Vulkan, HIP, Android |
| AU2 | [Live captioning](#au2-live-captioning) | Audio and speech | Small | CPU, CUDA, Vulkan, HIP, Android |
| AU3 | [Article read-aloud](#au3-article-read-aloud) | Audio and speech | Small | CPU, CUDA, Vulkan, HIP, Android |
| AU4 | [Consented voice cloning](#au4-consented-voice-cloning) | Audio and speech | Medium | CPU, CUDA, Vulkan, HIP, Android |
| AU5 | [Custom voice fine-tuning](#au5-custom-voice-fine-tuning) | Audio and speech | Medium | CPU, CUDA, Vulkan, HIP |
| AU6 | [Speech recognition fine-tuning](#au6-speech-recognition-fine-tuning) | Audio and speech | Medium | CPU, CUDA, Vulkan, HIP |
| AU7 | [Podcast and voice cleanup studio](#au7-podcast-and-voice-cleanup-studio) | Audio and speech | Small | CPU (Windows, Linux, macOS, Android) |
| AU8 | [Speech dataset preparation tool](#au8-speech-dataset-preparation-tool) | Audio and speech | Small | CPU, CUDA, Vulkan, HIP, Android |
| AU9 | [Small on-device speech recognizer](#au9-small-on-device-speech-recognizer) | Audio and speech | Large | CPU, CUDA, Vulkan, HIP, Android |
| AU10 | [Voice assistant](#au10-voice-assistant) | Audio and speech | Medium | CPU, CUDA, Vulkan, HIP, Android |
| AU11 | [Audio-language chat](#au11-audio-language-chat) | Audio and speech | Large | CPU, CUDA, Vulkan, HIP |
| DS1 | [Dataset assembly pipeline](#ds1-dataset-assembly-pipeline) | Data and datasets | Small | CPU (Windows, Linux, macOS, Android) |
| DS3 | [Tokenizer and token-file builder](#ds3-tokenizer-and-token-file-builder) | Data and datasets | Small | CPU (Windows, Linux, macOS, Android) |
| DS4 | [Dataset quality report](#ds4-dataset-quality-report) | Data and datasets | Small | CPU (Windows, Linux, macOS, Android) |
| DS6 | [Teacher-labelled dataset generator](#ds6-teacher-labelled-dataset-generator) | Data and datasets | Medium | CPU, CUDA, Vulkan, HIP |
| MB6 | [Desktop AI workbench](#mb6-desktop-ai-workbench) | Mobile and desktop apps | Medium | CPU, CUDA, Vulkan, HIP (Windows) |
| PF1 | [Device health checker](#pf1-device-health-checker) | Devices, benchmarking and profiling | Small | CPU, CUDA, Vulkan, HIP, Android |
| PF2 | [Model benchmark suite](#pf2-model-benchmark-suite) | Devices, benchmarking and profiling | Small | CPU, CUDA, Vulkan, HIP, Android |
| PF3 | [Inference and training profiler](#pf3-inference-and-training-profiler) | Devices, benchmarking and profiling | Small | CPU, CUDA, Vulkan, HIP, Android |
| PF5 | [Custom kernel development kit](#pf5-custom-kernel-development-kit) | Devices, benchmarking and profiling | Large | CPU, CUDA, Vulkan, HIP |
| PF7 | [Android device bring-up](#pf7-android-device-bring-up) | Devices, benchmarking and profiling | Small | Android (CPU, Vulkan) |
| IX1 | [ONNX converter with verification](#ix1-onnx-converter-with-verification) | Interchange and packaging | Small | CPU, CUDA, Vulkan, HIP, Android |
| IX3 | [Model cache manager](#ix3-model-cache-manager) | Interchange and packaging | Small | CPU (Windows, Linux, macOS, Android) |
| EX1 | [New model family plug-in](#ex1-new-model-family-plug-in) | Library extension and conformance | Large | CPU, CUDA, Vulkan, HIP, Android |
| EX2 | [Conformance suite for an implementation](#ex2-conformance-suite-for-an-implementation) | Library extension and conformance | Medium | CPU (Windows, Linux, macOS, Android) |
| EX3 | [Audio processor or image transform plug-in](#ex3-audio-processor-or-image-transform-plug-in) | Library extension and conformance | Small | CPU (Windows, Linux, macOS, Android) |
| EX4 | [New device backend](#ex4-new-device-backend) | Library extension and conformance | Large | the new device, with the CPU as fallback |
| EX5 | [Dataset source or format plug-in](#ex5-dataset-source-or-format-plug-in) | Library extension and conformance | Small | CPU (Windows, Linux, macOS, Android) |
| PL1 | [Text-to-image generator](#pl1-text-to-image-generator) | Planned capabilities | Large | CPU, CUDA, Vulkan, HIP |
| PL2 | [Audio and music generation by diffusion](#pl2-audio-and-music-generation-by-diffusion) | Planned capabilities | Large | CPU, CUDA, Vulkan, HIP |
| PL3 | [Video captioning and frame analysis](#pl3-video-captioning-and-frame-analysis) | Planned capabilities | Large | CPU, CUDA, Vulkan, HIP |
| PL4 | [Office document reader and converter](#pl4-office-document-reader-and-converter) | Planned capabilities | Large | CPU (Windows, Linux, macOS, Android) |
| PL6 | [Typesetting QA against HarfBuzz](#pl6-typesetting-qa-against-harfbuzz) | Planned capabilities | Medium | CPU (Windows, Linux, macOS, Android) |
| PL7 | [Shared application starter kit](#pl7-shared-application-starter-kit) | Planned capabilities | Medium | CPU, CUDA, Vulkan, HIP, Android |

### Mobile app (6)

| ID | Application | Category | Size | Devices |
|---|---|---|---|---|
| MB1 | [On-device chat app](#mb1-on-device-chat-app) | Mobile and desktop apps | Medium | Android (CPU, Vulkan) |
| MB2 | [Offline voice notes](#mb2-offline-voice-notes) | Mobile and desktop apps | Medium | Android (CPU, Vulkan) |
| MB3 | [Phone document scanner](#mb3-phone-document-scanner) | Mobile and desktop apps | Medium | Android (CPU, Vulkan) |
| MB4 | [Read-aloud app](#mb4-read-aloud-app) | Mobile and desktop apps | Medium | Android (CPU, Vulkan) |
| MB5 | [Field audio recorder with live cleanup](#mb5-field-audio-recorder-with-live-cleanup) | Mobile and desktop apps | Medium | Android (CPU, Vulkan) |
| PL5 | [iPhone and Mac app on Apple hardware](#pl5-iphone-and-mac-app-on-apple-hardware) | Planned capabilities | Large | CPU only today (macOS); iOS not targeted |

### Service or API (24)

| ID | Application | Category | Size | Devices |
|---|---|---|---|---|
| RS2 | [Hybrid search service](#rs2-hybrid-search-service) | Retrieval and search | Medium | CPU, CUDA, Vulkan, HIP, Android |
| RS4 | [Reranking search pipeline](#rs4-reranking-search-pipeline) | Retrieval and search | Medium | CPU, CUDA, Vulkan, HIP, Android |
| RS6 | [PDF knowledge base](#rs6-pdf-knowledge-base) | Retrieval and search | Medium | CPU, CUDA, Vulkan, HIP, Android |
| AG2 | [MCP tool server for in-house tools](#ag2-mcp-tool-server-for-in-house-tools) | Agents and tools | Small | CPU (Windows, Linux, macOS, Android) |
| AG4 | [Server-side agent API](#ag4-server-side-agent-api) | Agents and tools | Medium | CPU, CUDA, Vulkan, HIP |
| AG6 | [Local models as tools for other assistants](#ag6-local-models-as-tools-for-other-assistants) | Agents and tools | Small | CPU, CUDA, Vulkan, HIP |
| CD2 | [Sandboxed build fixer](#cd2-sandboxed-build-fixer) | Code tools | Medium | CPU, CUDA, Vulkan, HIP |
| CD3 | [Code completion server](#cd3-code-completion-server) | Code tools | Medium | CPU, CUDA, Vulkan, HIP |
| ML2 | [Prediction microservice](#ml2-prediction-microservice) | Model building and classic ML | Small | CPU, CUDA, Vulkan, HIP |
| ML6 | [Text classifier on a BERT encoder](#ml6-text-classifier-on-a-bert-encoder) | Model building and classic ML | Medium | CPU, CUDA, Vulkan, HIP, Android |
| RL6 | [Feedback-driven assistant tuning](#rl6-feedback-driven-assistant-tuning) | Reinforcement learning | Medium | CPU, CUDA, Vulkan, HIP |
| DC4 | [PDF form filler](#dc4-pdf-form-filler) | Documents and PDF | Medium | CPU (Windows, Linux, macOS, Android) |
| DC5 | [PDF signing and verification service](#dc5-pdf-signing-and-verification-service) | Documents and PDF | Medium | CPU (Windows, Linux, macOS, Android) |
| DC8 | [Report and letter generator](#dc8-report-and-letter-generator) | Documents and PDF | Medium | CPU (Windows, Linux, macOS, Android) |
| IM5 | [Multilingual text renderer](#im5-multilingual-text-renderer) | Imaging, fonts and synthetic data | Medium | CPU (Windows, Linux, macOS, Android) |
| VS6 | [Visual question-answering API](#vs6-visual-question-answering-api) | Vision and OCR | Medium | CPU, CUDA, Vulkan, HIP |
| SV1 | [OpenAI-compatible local model server](#sv1-openai-compatible-local-model-server) | Serving and APIs | Small | CPU, CUDA, Vulkan, HIP |
| SV2 | [Team model gateway](#sv2-team-model-gateway) | Serving and APIs | Medium | CPU, CUDA, Vulkan, HIP |
| SV3 | [Browser chat page](#sv3-browser-chat-page) | Serving and APIs | Small | CPU, CUDA, Vulkan, HIP |
| SV4 | [Embedding API](#sv4-embedding-api) | Serving and APIs | Small | CPU, CUDA, Vulkan, HIP |
| SV5 | [Custom ASP.NET Core app with the engine](#sv5-custom-aspnet-core-app-with-the-engine) | Serving and APIs | Medium | CPU, CUDA, Vulkan, HIP |
| SV6 | [ONNX model serving](#sv6-onnx-model-serving) | Serving and APIs | Medium | CPU (Windows, Linux, macOS, Android); Idrak's import on CUDA, Vulkan, HIP |
| SV7 | [Schema-constrained JSON API](#sv7-schema-constrained-json-api) | Serving and APIs | Large | CPU, CUDA, Vulkan, HIP |
| PF6 | [Telemetry exporter](#pf6-telemetry-exporter) | Devices, benchmarking and profiling | Medium | CPU, CUDA, Vulkan, HIP, Android |

### Multi-machine platform (6)

| ID | Application | Category | Size | Devices |
|---|---|---|---|---|
| CL1 | [Cluster planner and simulator](#cl1-cluster-planner-and-simulator) | Cluster and distributed | Medium | CPU, CUDA, Vulkan, HIP |
| CL2 | [Multi-machine data-parallel training](#cl2-multi-machine-data-parallel-training) | Cluster and distributed | Large | CPU, CUDA, Vulkan, HIP |
| CL3 | [Pipeline-parallel pre-training](#cl3-pipeline-parallel-pre-training) | Cluster and distributed | Large | CPU, CUDA, Vulkan, HIP |
| CL4 | [Fault-tolerance testbed](#cl4-fault-tolerance-testbed) | Cluster and distributed | Medium | CPU, CUDA, Vulkan, HIP |
| CL5 | [Link benchmark and calibration](#cl5-link-benchmark-and-calibration) | Cluster and distributed | Small | CPU, CUDA, Vulkan, HIP |
| CL6 | [Multi-host serving tier](#cl6-multi-host-serving-tier) | Cluster and distributed | Large | CPU, CUDA, Vulkan, HIP |

## Applications that need a capability not built yet

| ID | Application | What is missing |
|---|---|---|
| SV7 | [Schema-constrained JSON API](#sv7-schema-constrained-json-api) | Constrained decoding (structured output, logits processors) is not built; `/v1` refuses `json_schema` by name, and `run --schema` checks answers after generation. |
| CL6 | [Multi-host serving tier](#cl6-multi-host-serving-tier) | Generation across pipeline stages exists (`PipelineStage.Serve`), but there is no serving tier over several hosts behind the endpoints yet. |
| PL1 | [Text-to-image generator](#pl1-text-to-image-generator) | `Idrak.Diffusion` and `Idrak.Diffusion.Plugins` are reserved names with no types. |
| PL2 | [Audio and music generation by diffusion](#pl2-audio-and-music-generation-by-diffusion) | `Idrak.Diffusion` is reserved; nothing is built. |
| PL3 | [Video captioning and frame analysis](#pl3-video-captioning-and-frame-analysis) | `Idrak.Video` and `Idrak.Video.Plugins` are reserved names with no types. |
| PL4 | [Office document reader and converter](#pl4-office-document-reader-and-converter) | `Idrak.Data.Plugins` is reserved; no Office format is built. |
| PL5 | [iPhone and Mac app on Apple hardware](#pl5-iphone-and-mac-app-on-apple-hardware) | `Idrak.CoreML` is reserved, there is no Metal device, and `Idrak.Maui` has no iOS or Mac Catalyst target; audio capture has no Apple backend. |
| PL6 | [Typesetting QA against HarfBuzz](#pl6-typesetting-qa-against-harfbuzz) | `Idrak.HarfBuzz` is reserved; HarfBuzz is not available as a shaper at run time. |
| PL7 | [Shared application starter kit](#pl7-shared-application-starter-kit) | `Idrak.Extensions` is reserved with no types; today each app (or Idrak.Maui) holds its own helpers. |

## Package coverage

Every package under `src/` appears in at least one application:

| Package | Applications |
|---|---|
| `Idrak.Abstraction` | [TX1](#tx1-local-chat-assistant), [TX4](#tx4-text-continuation-and-writing-aid), [TX9](#tx9-faster-chat-with-a-draft-model), [RS1](#rs1-document-qa-over-a-folder), [RS2](#rs2-hybrid-search-service), [AG1](#ag1-tool-using-assistant-with-c-tools), [AG2](#ag2-mcp-tool-server-for-in-house-tools), [AG4](#ag4-server-side-agent-api), [CD3](#cd3-code-completion-server), [CD6](#cd6-prompt-and-tokenizer-inspector), [TR6](#tr6-training-run-tracker), [ML4](#ml4-neural-network-teaching-lab), [ML5](#ml5-network-design-advisor), [RL5](#rl5-custom-simulation-environment-platform), [RL6](#rl6-feedback-driven-assistant-tuning), [DC1](#dc1-pdf-content-extractor), [DC2](#dc2-pdf-redaction-tool), [DC4](#dc4-pdf-form-filler), [DC5](#dc5-pdf-signing-and-verification-service), [IM3](#im3-handwriting-font-maker), [IM4](#im4-image-batch-processor), [VS4](#vs4-text-line-ocr-engine), [SV2](#sv2-team-model-gateway), [SV4](#sv4-embedding-api), [CL1](#cl1-cluster-planner-and-simulator), [CL3](#cl3-pipeline-parallel-pre-training), [PF1](#pf1-device-health-checker), [PF2](#pf2-model-benchmark-suite), [PF3](#pf3-inference-and-training-profiler), [PF4](#pf4-model-memory-planner), [PF5](#pf5-custom-kernel-development-kit), [PF6](#pf6-telemetry-exporter), [EX1](#ex1-new-model-family-plug-in), [EX3](#ex3-audio-processor-or-image-transform-plug-in), [EX4](#ex4-new-device-backend) |
| `Idrak` | [TX1](#tx1-local-chat-assistant), [TX2](#tx2-batch-content-generator), [TX3](#tx3-summarizer-and-rewriter-with-an-encoder-decoder), [TX4](#tx4-text-continuation-and-writing-aid), [TX5](#tx5-model-comparison-workbench), [TX6](#tx6-large-model-chat-on-a-modest-machine), [TX9](#tx9-faster-chat-with-a-draft-model), [RS3](#rs3-custom-embedding-model-trainer), [RS4](#rs4-reranking-search-pipeline), [AG6](#ag6-local-models-as-tools-for-other-assistants), [CD3](#cd3-code-completion-server), [CD6](#cd6-prompt-and-tokenizer-inspector), [TR1](#tr1-lora-fine-tuning-studio), [TR4](#tr4-small-language-model-from-scratch), [TR6](#tr6-training-run-tracker), [ML1](#ml1-tabular-predictor-builder), [ML2](#ml2-prediction-microservice), [ML3](#ml3-time-series-forecaster), [ML4](#ml4-neural-network-teaching-lab), [ML5](#ml5-network-design-advisor), [ML6](#ml6-text-classifier-on-a-bert-encoder), [VS1](#vs1-image-classifier-trainer), [VS2](#vs2-object-detection-pipeline), [VS3](#vs3-semantic-segmentation-tool), [VS7](#vs7-from-scratch-vision-language-model), [VS8](#vs8-mark-and-region-reader), [DS3](#ds3-tokenizer-and-token-file-builder), [DS4](#ds4-dataset-quality-report), [SV1](#sv1-openai-compatible-local-model-server), [SV2](#sv2-team-model-gateway), [SV5](#sv5-custom-aspnet-core-app-with-the-engine), [SV6](#sv6-onnx-model-serving), [CL2](#cl2-multi-machine-data-parallel-training), [CL3](#cl3-pipeline-parallel-pre-training), [CL6](#cl6-multi-host-serving-tier), [PF1](#pf1-device-health-checker), [PF2](#pf2-model-benchmark-suite), [PF3](#pf3-inference-and-training-profiler), [PF4](#pf4-model-memory-planner), [IX1](#ix1-onnx-converter-with-verification), [IX2](#ix2-model-format-converter), [IX3](#ix3-model-cache-manager), [IX4](#ix4-deployment-packager), [IX5](#ix5-checkpoint-diff-tool), [EX1](#ex1-new-model-family-plug-in) |
| `Idrak.Gpu` | [TX1](#tx1-local-chat-assistant), [TX2](#tx2-batch-content-generator), [TX6](#tx6-large-model-chat-on-a-modest-machine), [ML3](#ml3-time-series-forecaster), [MB1](#mb1-on-device-chat-app), [MB6](#mb6-desktop-ai-workbench), [PF1](#pf1-device-health-checker), [PF5](#pf5-custom-kernel-development-kit) |
| `Idrak.Network` | [CL1](#cl1-cluster-planner-and-simulator), [CL2](#cl2-multi-machine-data-parallel-training), [CL3](#cl3-pipeline-parallel-pre-training), [CL5](#cl5-link-benchmark-and-calibration), [CL6](#cl6-multi-host-serving-tier) |
| `Idrak.Cluster` | [CL1](#cl1-cluster-planner-and-simulator), [CL2](#cl2-multi-machine-data-parallel-training), [CL4](#cl4-fault-tolerance-testbed), [CL5](#cl5-link-benchmark-and-calibration) |
| `Idrak.Data` | [TX1](#tx1-local-chat-assistant), [TX7](#tx7-zero-shot-text-classifier), [RS3](#rs3-custom-embedding-model-trainer), [RS6](#rs6-pdf-knowledge-base), [CD4](#cd4-coding-benchmark-runner), [CD5](#cd5-code-dataset-builder), [TR1](#tr1-lora-fine-tuning-studio), [TR2](#tr2-preference-tuning-pipeline), [ML1](#ml1-tabular-predictor-builder), [DC1](#dc1-pdf-content-extractor), [DC2](#dc2-pdf-redaction-tool), [DC3](#dc3-pdf-page-organizer), [DC4](#dc4-pdf-form-filler), [DC5](#dc5-pdf-signing-and-verification-service), [DC6](#dc6-searchable-pdf-maker-for-scans), [DC7](#dc7-pdf-thumbnailer-and-renderer), [DC8](#dc8-report-and-letter-generator), [DC9](#dc9-pdf-protection-tool), [IM1](#im1-synthetic-ocr-training-set-generator), [VS2](#vs2-object-detection-pipeline), [DS1](#ds1-dataset-assembly-pipeline), [DS2](#ds2-chat-data-converter-and-validator), [DS4](#ds4-dataset-quality-report), [DS5](#ds5-annotation-format-converter), [IX3](#ix3-model-cache-manager), [EX5](#ex5-dataset-source-or-format-plug-in), [PL4](#pl4-office-document-reader-and-converter) |
| `Idrak.Imaging` | [TR5](#tr5-vision-language-fine-tuning-for-documents), [DC4](#dc4-pdf-form-filler), [DC7](#dc7-pdf-thumbnailer-and-renderer), [DC8](#dc8-report-and-letter-generator), [IM1](#im1-synthetic-ocr-training-set-generator), [IM2](#im2-font-checker-and-subsetter), [IM3](#im3-handwriting-font-maker), [IM4](#im4-image-batch-processor), [IM5](#im5-multilingual-text-renderer), [VS1](#vs1-image-classifier-trainer), [VS5](#vs5-page-reader-with-a-vision-language-model), [PL6](#pl6-typesetting-qa-against-harfbuzz) |
| `Idrak.Imaging.Plugins` | [IM2](#im2-font-checker-and-subsetter) |
| `Idrak.Text` | [TX1](#tx1-local-chat-assistant), [TX2](#tx2-batch-content-generator), [TX3](#tx3-summarizer-and-rewriter-with-an-encoder-decoder), [TX5](#tx5-model-comparison-workbench), [TX7](#tx7-zero-shot-text-classifier), [TX8](#tx8-email-to-json-extractor), [RS1](#rs1-document-qa-over-a-folder), [RS2](#rs2-hybrid-search-service), [RS3](#rs3-custom-embedding-model-trainer), [RS4](#rs4-reranking-search-pipeline), [RS5](#rs5-retrieval-quality-harness), [RS6](#rs6-pdf-knowledge-base), [AG1](#ag1-tool-using-assistant-with-c-tools), [AG3](#ag3-mcp-connected-local-assistant), [AG4](#ag4-server-side-agent-api), [AG5](#ag5-web-research-helper), [AG6](#ag6-local-models-as-tools-for-other-assistants), [CD1](#cd1-repository-coding-agent), [CD2](#cd2-sandboxed-build-fixer), [CD4](#cd4-coding-benchmark-runner), [CD6](#cd6-prompt-and-tokenizer-inspector), [TR1](#tr1-lora-fine-tuning-studio), [TR2](#tr2-preference-tuning-pipeline), [TR3](#tr3-knowledge-distillation-workshop), [TR4](#tr4-small-language-model-from-scratch), [TR5](#tr5-vision-language-fine-tuning-for-documents), [ML6](#ml6-text-classifier-on-a-bert-encoder), [RL2](#rl2-reasoning-tuner-with-verifiable-rewards), [RL3](#rl3-coding-agent-rl-trainer), [RL4](#rl4-judge-model-reward-pipeline), [RL6](#rl6-feedback-driven-assistant-tuning), [DC6](#dc6-searchable-pdf-maker-for-scans), [IM1](#im1-synthetic-ocr-training-set-generator), [IM6](#im6-text-corpus-generator), [VS4](#vs4-text-line-ocr-engine), [VS5](#vs5-page-reader-with-a-vision-language-model), [VS6](#vs6-visual-question-answering-api), [VS7](#vs7-from-scratch-vision-language-model), [AU10](#au10-voice-assistant), [AU11](#au11-audio-language-chat), [DS6](#ds6-teacher-labelled-dataset-generator), [SV1](#sv1-openai-compatible-local-model-server), [SV4](#sv4-embedding-api), [SV5](#sv5-custom-aspnet-core-app-with-the-engine), [SV7](#sv7-schema-constrained-json-api), [CL2](#cl2-multi-machine-data-parallel-training), [CL3](#cl3-pipeline-parallel-pre-training), [MB1](#mb1-on-device-chat-app), [MB3](#mb3-phone-document-scanner) |
| `Idrak.Text.Plugins` | [TX1](#tx1-local-chat-assistant), [TX2](#tx2-batch-content-generator), [TX3](#tx3-summarizer-and-rewriter-with-an-encoder-decoder), [TX4](#tx4-text-continuation-and-writing-aid), [TX5](#tx5-model-comparison-workbench), [TX6](#tx6-large-model-chat-on-a-modest-machine), [TX7](#tx7-zero-shot-text-classifier), [TX8](#tx8-email-to-json-extractor), [TX9](#tx9-faster-chat-with-a-draft-model), [RS1](#rs1-document-qa-over-a-folder), [RS2](#rs2-hybrid-search-service), [RS3](#rs3-custom-embedding-model-trainer), [RS4](#rs4-reranking-search-pipeline), [RS6](#rs6-pdf-knowledge-base), [AG1](#ag1-tool-using-assistant-with-c-tools), [AG3](#ag3-mcp-connected-local-assistant), [AG5](#ag5-web-research-helper), [CD1](#cd1-repository-coding-agent), [CD2](#cd2-sandboxed-build-fixer), [CD3](#cd3-code-completion-server), [CD5](#cd5-code-dataset-builder), [TR1](#tr1-lora-fine-tuning-studio), [TR3](#tr3-knowledge-distillation-workshop), [TR4](#tr4-small-language-model-from-scratch), [ML6](#ml6-text-classifier-on-a-bert-encoder), [RL2](#rl2-reasoning-tuner-with-verifiable-rewards), [AU10](#au10-voice-assistant), [SV1](#sv1-openai-compatible-local-model-server), [MB1](#mb1-on-device-chat-app) |
| `Idrak.Vision` | [DC6](#dc6-searchable-pdf-maker-for-scans), [VS1](#vs1-image-classifier-trainer), [VS2](#vs2-object-detection-pipeline), [VS3](#vs3-semantic-segmentation-tool), [VS4](#vs4-text-line-ocr-engine), [VS7](#vs7-from-scratch-vision-language-model), [VS8](#vs8-mark-and-region-reader) |
| `Idrak.Vision.Plugins` | [TR5](#tr5-vision-language-fine-tuning-for-documents), [DC6](#dc6-searchable-pdf-maker-for-scans), [VS4](#vs4-text-line-ocr-engine), [VS5](#vs5-page-reader-with-a-vision-language-model), [VS6](#vs6-visual-question-answering-api), [VS7](#vs7-from-scratch-vision-language-model), [MB3](#mb3-phone-document-scanner), [PL3](#pl3-video-captioning-and-frame-analysis) |
| `Idrak.Audio` | [AU1](#au1-meeting-and-lecture-transcriber), [AU2](#au2-live-captioning), [AU3](#au3-article-read-aloud), [AU4](#au4-consented-voice-cloning), [AU5](#au5-custom-voice-fine-tuning), [AU6](#au6-speech-recognition-fine-tuning), [AU7](#au7-podcast-and-voice-cleanup-studio), [AU8](#au8-speech-dataset-preparation-tool), [AU9](#au9-small-on-device-speech-recognizer), [AU10](#au10-voice-assistant), [AU11](#au11-audio-language-chat), [MB2](#mb2-offline-voice-notes), [MB4](#mb4-read-aloud-app), [MB5](#mb5-field-audio-recorder-with-live-cleanup), [EX3](#ex3-audio-processor-or-image-transform-plug-in), [PL2](#pl2-audio-and-music-generation-by-diffusion) |
| `Idrak.Audio.Plugins` | [AU1](#au1-meeting-and-lecture-transcriber), [AU2](#au2-live-captioning), [AU3](#au3-article-read-aloud), [AU4](#au4-consented-voice-cloning), [AU5](#au5-custom-voice-fine-tuning), [AU6](#au6-speech-recognition-fine-tuning), [AU7](#au7-podcast-and-voice-cleanup-studio), [AU8](#au8-speech-dataset-preparation-tool), [AU9](#au9-small-on-device-speech-recognizer), [AU10](#au10-voice-assistant), [AU11](#au11-audio-language-chat), [MB2](#mb2-offline-voice-notes), [MB4](#mb4-read-aloud-app), [MB5](#mb5-field-audio-recorder-with-live-cleanup) |
| `Idrak.Reinforcement` | [RL1](#rl1-classic-control-rl-lab), [RL2](#rl2-reasoning-tuner-with-verifiable-rewards), [RL3](#rl3-coding-agent-rl-trainer), [RL4](#rl4-judge-model-reward-pipeline), [RL5](#rl5-custom-simulation-environment-platform), [RL6](#rl6-feedback-driven-assistant-tuning), [RL7](#rl7-bandit-testing-simulator) |
| `Idrak.Reinforcement.Plugins` | [CD2](#cd2-sandboxed-build-fixer), [CD4](#cd4-coding-benchmark-runner), [CD5](#cd5-code-dataset-builder), [RL1](#rl1-classic-control-rl-lab), [RL3](#rl3-coding-agent-rl-trainer), [RL7](#rl7-bandit-testing-simulator) |
| `Idrak.AspNetCore` | [TX3](#tx3-summarizer-and-rewriter-with-an-encoder-decoder), [RS2](#rs2-hybrid-search-service), [AG4](#ag4-server-side-agent-api), [CD3](#cd3-code-completion-server), [ML2](#ml2-prediction-microservice), [VS6](#vs6-visual-question-answering-api), [SV1](#sv1-openai-compatible-local-model-server), [SV2](#sv2-team-model-gateway), [SV3](#sv3-browser-chat-page), [SV4](#sv4-embedding-api), [SV5](#sv5-custom-aspnet-core-app-with-the-engine), [SV6](#sv6-onnx-model-serving), [SV7](#sv7-schema-constrained-json-api), [CL6](#cl6-multi-host-serving-tier), [PF6](#pf6-telemetry-exporter) |
| `Idrak.Mcp` | [AG2](#ag2-mcp-tool-server-for-in-house-tools), [AG3](#ag3-mcp-connected-local-assistant), [AG6](#ag6-local-models-as-tools-for-other-assistants) |
| `Idrak.Onnx.Runtime` | [SV6](#sv6-onnx-model-serving), [IX1](#ix1-onnx-converter-with-verification) |
| `Idrak.Maui` | [MB1](#mb1-on-device-chat-app), [MB2](#mb2-offline-voice-notes), [MB3](#mb3-phone-document-scanner), [MB4](#mb4-read-aloud-app), [MB5](#mb5-field-audio-recorder-with-live-cleanup), [MB6](#mb6-desktop-ai-workbench), [PL5](#pl5-iphone-and-mac-app-on-apple-hardware), [PL7](#pl7-shared-application-starter-kit) |
| `Idrak.Cli` | [SV3](#sv3-browser-chat-page) |
| `Idrak.Cli.Commands` | [MB6](#mb6-desktop-ai-workbench), [PF7](#pf7-android-device-bring-up) |
| `Idrak.Abstraction.Testing` | [RS5](#rs5-retrieval-quality-harness), [RL5](#rl5-custom-simulation-environment-platform), [IM3](#im3-handwriting-font-maker), [DS5](#ds5-annotation-format-converter), [EX1](#ex1-new-model-family-plug-in), [EX2](#ex2-conformance-suite-for-an-implementation), [EX3](#ex3-audio-processor-or-image-transform-plug-in) |
| `Idrak.Diffusion` | [PL1](#pl1-text-to-image-generator), [PL2](#pl2-audio-and-music-generation-by-diffusion) |
| `Idrak.Diffusion.Plugins` | [PL1](#pl1-text-to-image-generator) |
| `Idrak.Video` | [PL3](#pl3-video-captioning-and-frame-analysis) |
| `Idrak.Video.Plugins` | [PL3](#pl3-video-captioning-and-frame-analysis) |
| `Idrak.Data.Plugins` | [PL4](#pl4-office-document-reader-and-converter) |
| `Idrak.HarfBuzz` | [PL6](#pl6-typesetting-qa-against-harfbuzz) |
| `Idrak.CoreML` | [PL5](#pl5-iphone-and-mac-app-on-apple-hardware) |
| `Idrak.Extensions` | [PL7](#pl7-shared-application-starter-kit) |
