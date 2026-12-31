# Items to review

Things left as they are for now that need a decision later.

## The chat API server in Idrak.AspNetCore

`src/Idrak.AspNetCore` (`MapChatApi` in IdrakEndpoints.cs, wire types in ChatApi.cs) serves Idrak's own models over
the local chat API common clients speak (`/api/chat`, `/api/tags`, `/api/ps`, `/api/version`), so those clients can
use an Idrak model. It is a server, not a client: the library does not call any other model server. It was kept when
the OpenAI-compatible client and the teacher paths were removed (commit 6d5efb3). Decided: kept, under
provider-neutral names (`MapChatApi`, `ChatApiOptions`, `ChatApi*` types; the former names are obsolete forwarders
for one release).

## Teacher-generated samples

Removed from the library entirely. Generating samples with an outside model (for example through Postman) is left to
the user, who brings the results in as a dataset. To revisit much later.

## Model families the library does not fully cover

What the contracts offer these models and what they lack, read from the models' published settings and the code at commit
3228033b2 (the voice rows: with the voice contracts that followed); no model was run. Every family is a plug-in: the library holds the contracts and the shared parts only.

| Model | Area | Takes in | Abstraction | Missing in the library | Plug-in |
|---|---|---|---|---|---|
| Qwen 3.5 9B | Chat | Text, images, video | Text fully, images almost | The interleaved order of image positions | Extends the Qwen ones |
| Qwen 3.8 27B | Code | Text, images, video | Text fully, images almost | The same | The same |
| Qwen 4 35B | Code | Text, images, video | Text fully, images almost | The same | The same |
| Muse Glimmer 30B | Code | Text, images, video | Mostly | An output scale, a second normalization epsilon | New |
| Gemma 4 12B | Chat | Text, images, video, audio | Mostly | Attention sizes that differ between layers | New |
| Gemma 4 E4B | Chat | Text, images, video, audio | Partly | The same, word inputs in every layer, layers that share another layer's cache | The same as 12B |
| Nemotron 3.5 30B | Chat | Text | Partly | Layers with one part only, squared ReLU, its expert scoring; its Mamba layer has a place (`SequenceMixers`) but no implementation | New |
| Inkling 2 Mini 26B | Code | Text, images | Least | Its position method, layers that run several times, limits on its experts | New |
| GLM 5.3 Flash | Leading agents | Text, images, video | Partly | Compressed (latent) attention, expert scoring, a limited activation | New |
| DeepSeek V4.1 Flash | Code | Text, images | Partly | The same kinds as GLM, layers that share another layer's cache | New |
| Kokoro 82M | Text to speech | Text | Fully | Nothing found by reading; its networks are the plug-in's | New |
| Qwen3 TTS 1.7B | Text to speech, voice cloning | Text, a voice sample | Mostly | A ready way to give the text decoder vectors at every step (today in the prompt only), a contract from sound to codes | New |
| Parakeet 0.6B | Speech to text | Audio | Fully to run it | The training loss of a prediction network | New |

Abstractions the text and image models lack:

| Abstraction | Today | Needed by |
|---|---|---|
| How experts are chosen and scored | One fixed way | Nemotron, Inkling, GLM, DeepSeek |
| Kinds of attention, compressed (latent) included | One kind, with settings | GLM, DeepSeek |
| Layers that share another layer's cache | None | Gemma 4 E4B, DeepSeek |
| Layer plan: layers with one part, layers that repeat | Every layer has two parts and runs once | Nemotron, Inkling |
| Video input: reading a video and choosing its frames | A place to register video as a kind of message part | The three Qwens, Muse, both Gemma 4, GLM |
| Activations by name | A fixed list | Nemotron, GLM, DeepSeek |

The Qwens, Muse and Gemma 4 12B need settings on contracts that exist, and video. Gemma 4 E4B's word inputs may fit
`TokenMemories`, and Inkling's position method the position biases; neither was tried.
