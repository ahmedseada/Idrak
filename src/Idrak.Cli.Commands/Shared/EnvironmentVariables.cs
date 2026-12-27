// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;

namespace Idrak.Cli.Shared;

/// <summary>
/// Every environment variable the Idrak libraries and the tool read (plans/done/idrak-cli.md, "Environment variables"): the
/// one table <c>idrak env</c>, <c>idrak help env</c> and the end of each command's help are made from. A test scans the
/// sources for variable names read and fails when one is missing here. Each meaning is taken from the code that reads
/// the variable.
/// </summary>
internal static class EnvironmentVariables
{
    /// <summary>One variable.</summary>
    /// <param name="Name">The variable's name.</param>
    /// <param name="Group">Its group in listings ("Devices and backends", ...).</param>
    /// <param name="Default">What applies when it is not set.</param>
    /// <param name="Meaning">What it does.</param>
    /// <param name="Commands">The commands it affects (names as in <c>idrak help</c>); <see cref="Every"/>: every command.</param>
    /// <param name="Secret">A token or key: listings say only whether it is set.</param>
    public sealed record Variable(string Name, string Group, string Default, string Meaning, string[] Commands, bool Secret = false);

    /// <summary>Marks a variable that affects every command.</summary>
    public const string Every = "*";

    // Commands that run models or kernels on a device (the device and backend variables affect these).
    private static readonly string[] OnDevice =
    [
        "doctor", "devices", "version", "report", "init", "chat", "run", "batch", "compare", "complete", "embed", "agent", "serve", "ui",
        "memory", "merge", "convert", "bench", "eval", "score", "profile", "check", "tuning show", "tune", "train", "resume", "predict",
        "distill", "create", "pretrain", "suggest", "explain", "rag index", "rag ask", "rag search", "rag eval", "test", "trace", "demo", "onnx import", "onnx export",
        "onnx check", "vlm check", "transcribe", "speak", "voice add", "data mel",
    ];

    // Commands that read models from the hub or the local stores (a model argument, or an index's embedding model).
    private static readonly string[] Models =
    [
        "pull", "list", "rm", "show", "search", "verify", "convert", "diff", "inspect", "chat", "run", "batch", "compare", "complete", "embed",
        "tokenize", "template", "agent", "serve", "ui", "memory", "merge", "bench", "eval", "score", "profile", "check", "tune",
        "distill", "create", "pretrain", "data stats", "data tokenizer", "data tokens", "rag index", "rag ask", "rag search", "rag eval", "suggest", "vlm check",
        "transcribe", "speak", "voice add",
    ];

    // Commands that read or write the installed voices.
    private static readonly string[] VoiceStore = ["speak", "voice add", "voice list", "voice show", "voice remove", "voice export", "voice import"];

    // Commands that read datasets from remote sources (the others read local files only).
    private static readonly string[] Data = ["data", "data mix", "tune"];

    // Commands that read or clear the tuning caches and compiled kernels besides those running on a device.
    private static readonly string[] Caches = [.. OnDevice, "cache info", "cache clear"];

    // Commands that read or store the hub and repository tokens.
    private static readonly string[] Logins = ["login", "logout", "doctor"];

    // Commands that call a running server (they go through the proxy settings unless NO_PROXY spares the host).
    private static readonly string[] Clients = ["ping", "api", "server ps", "server stop", "server load", "server unload"];

    // Commands that reach the network: model and data downloads, the package feed, the network checks, server calls.
    private static readonly string[] Network = [.. Models, .. Data, .. Clients, "update", "doctor"];

    // Commands that read a model's tokenizer (TokenizerOptions' variables).
    private static readonly string[] Tokenizing = ["tokenize", "data tokens", "chat", "run", "serve", "create", "pretrain", "train"];

    // Commands whose child processes get the variables the coding tools set.
    private static readonly string[] ChildCommands = ["agent", "tools test"];

    private const string Child = "Set for the coding tools' commands";

    /// <summary>The group of the variables the tool sets for the coding tools' commands (not settings).</summary>
    public const string ChildGroup = Child;

    private const string Devices = "Devices and backends", Tuning = "Tuning and caches", Memory = "Memory", Cpu = "CPU",
        Vulkan = "Vulkan", Hip = "HIP", Sources = "Model and data sources", Audio = "Audio", Tool = "The tool", Tests = "Tests and diagnostics", DotNet = ".NET",
        Cluster = "Cluster", Code = "Code data", Fonts = "Fonts", Documents = "Documents";

    // Read by FontMaps and FontMapDrawing (Idrak.Abstraction): the legacy font support, wherever fonts are read.
    private static readonly string[] FontCommands = ["data synth", "data fonts"];

    // Plan 28: read by the document options (DocumentOptions, DocumentWriteOptions, DocumentDrawOptions, SignatureCheckOptions)
    // and FontWriteOptions in Idrak.Abstraction, wherever documents are read, written or drawn and fonts written: idrak data
    // redact reads and writes documents (phase D10), idrak bench documents measures all of it (phase D13).
    private static readonly string[] DocumentCommands = ["data redact", "bench documents"];

    // Plan 28's follow-up: idrak data synth writes its pages as PDFs (--format pdf, pdf-vector) through DocumentWriteOptions,
    // and gives them their size from the resolution DocumentDrawOptions reads; its options win.
    private static readonly string[] DocumentWriteCommands = [.. DocumentCommands, "data synth"];

    // Plan 28, phase D13: the documents bench's own settings (BenchDocumentsCommand), each under its option.
    private static readonly string[] DocumentBenchCommands = ["bench documents"];

    // Plan 36: read by CodeExtractorOptions.FromEnvironment (Idrak.Data); idrak data code names them in its help, its flags win.
    private static readonly string[] CodeData = ["data code"];

    // Plan 27, phase R2: read by ReinforcementOptions.FromEnvironment and ModulePolicyOptions.FromEnvironment in
    // Idrak.Reinforcement (the library and its tests), and by idrak reinforce (R5), whose command line wins.
    private const string Reinforcement = "Reinforcement learning";

    private static readonly string[] ReinforcementRun = ["reinforce"];

    // Plan 27, phases R3 and R5: the language-model policy's and on-policy distillation's settings (idrak reinforce, and
    // idrak distill --on-policy).
    private static readonly string[] OnPolicyRun = ["reinforce", "distill"];
    // Plan 27, phase R6: read by OffPolicyOptions.FromEnvironment in Idrak.Reinforcement (the off-policy trainer, DQN: the
    // library and its tests); idrak reinforce --algorithm dqn reads them from R9, its command line winning.
    private static readonly string[] OffPolicyRun = ["reinforce"];

    // Plan 27, phase R4: the command sandboxes (the coding tools' commands, the coding environment's
    // builds and tests): idrak agent and the tests; idrak reinforce (R5) joins them.
    private const string Sandbox = "Command sandbox";

    private static readonly string[] SandboxRun = ["agent", "reinforce", "test"];

    // Plan 23: read by ClusterOptions.FromEnvironment (the library and its tests) and by the commands that start ranks
    // (cluster sim from phase C2; cluster start and --cluster on the training commands from C5 and C8; reinforce from Plan 27, R3c).
    private static readonly string[] ClusterRun =
    [
        "cluster sim", "cluster start", "cluster bench", "cluster ui", "cluster replay", "cluster calibrate", "cluster inspect", "pretrain", "train", "tune",
        "resume", "distill", "reinforce", "profile", "tuning show", "test",
    ];

    // Plan 23, phase C9: the dashboard (cluster ui, and cluster sim --dashboard).
    private static readonly string[] ClusterUi = ["cluster ui", "cluster sim"];

    /// <summary>The table, in listing order.</summary>
    public static IReadOnlyList<Variable> All { get; } =
    [
        new("IDRAK_DISABLE_CUDA", Devices, "not set", "1 or true: CUDA devices are not looked for (the backend reports itself disabled)", OnDevice),
        new("IDRAK_DISABLE_VULKAN", Devices, "not set", "1 or true: Vulkan devices are not looked for", OnDevice),
        new("IDRAK_DISABLE_HIP", Devices, "not set", "1 or true: HIP devices are not looked for", OnDevice),
        new("IDRAK_VULKAN_REFUSE_KERNELS", Vulkan, "none", "Kernels the Vulkan backend treats as refused by the driver (tests and diagnostics): names, or name:sized for the subgroup-size request only", OnDevice),
        new("IDRAK_HIP_WAIT", Devices, "poll", "block: waits for a HIP GPU use the runtime's blocking synchronize (which may sleep in timer steps) instead of polling", OnDevice),
        new("IDRAK_CUDA_DEBUG", Devices, "not set", "1: synchronize after every CUDA kernel and name the one that failed (slow)", OnDevice),
        new("IDRAK_CUDA_HIDE", Devices, "none", "Runs a CUDA device as a lower card or an older driver would (comma-separated; to prove those paths on a newer one): compute=7.5 (a lower compute capability), ptx=7.8 (a lower PTX ISA than the driver takes), plain (only the plain texts, as written: every module's fallback runs), and features the kernels do not use: pdl, cp.async, ldmatrix, mma.int8, mma.bf16, mma.f16, mma.fp8, mma.fp4, mma (every kind), optin (shared memory past a block's static limit), graphs, target.a and target.f (the architecture-specific targets sm_NNa and sm_NNf: the instructions only they have), pragma (PTX 9.3's mma_throughput pragma in the tensor-core kernels), writers (the norm and the gated activation writing x's digits for the products after it: each product, or a group of products of one x once, rounds x itself), tile.gated (a prompt's gate/up pair by the fused tile of its products' lane, one kernel with the activation as its epilogue: the pair is the two products, then the gated activation), rows.words (a few rows' products over the codes made int8 a word at a time against x as it is: the other lanes alone), rows.wide (a few rows' products over the codes read 8 contiguous values a thread, the weights where they lie: the other lanes alone), rows.xshared (the wide lanes with x staged in shared memory a block: the wide lanes read x from global memory alone); and the tuner's ways with a fallback: loop.first (the token loop's lane runs the loop from a recording's first chunk, made before it, not after that chunk run a launch a step), retime.alone (every tie set used at a point of the pass takes its sample there, not only the first, each sample one use rather than the set's every place in the pass), retime.replay (a decoding step's tie keeps its replay's winner, not re-timed in the real decoding step's chunks), retime.passes (a prompt's tie re-timed by its uses' segments in the pass, not over whole prompt passes), group.each (a prompt's group whose lanes share no rounding of x is refused and each product's lane asked again), sizes.whole (a rows product's size place whose measurement tied keeps its own head to head's winner, not re-timed with the sizes after it), sizes.each (every few row count measures a rows product's first two size places for itself, not shared by the counts that run one kernel: 3 rows with 4, 5 to 7 with 8), sizes.joint (a rows product's lanes a row and warps a block measured together, every pair, not the lanes at the middle of the warps offered and then the warps at those lanes), sizes.wide (a few rows' wide form measured among the other lanes, each split at sizes of its own, not once against their winner at its split at the words lane's sizes), settle.each (every replayed measurement settles the device's clocks before its timings, not only the first after a pause: one right after another replays each graph once), rows.lend (every few row count of a stored product, 2 to 8, and every rows class past them measures its own route and sizes, none taken from the nearest measured count or class within IDRAK_TUNE_NEIGHBOUR_OCTAVES)", OnDevice),
        new("IDRAK_STFT_PATH", Devices, "auto (the host on the CPU, composed device operations elsewhere)", "host or composed: how the short-time Fourier transform of audio features is computed, over the options' auto", ["transcribe", "data mel"]),
        new("IDRAK_ATTENTION_PATH", Devices, "measured", "spans or composed: attention that can run either way (a bidirectional pass, ranges with a dense mask) through the key-range kernel or through the full scores, instead of the faster as measured on the device (composed only where the device's free memory holds the scores)", OnDevice),
        new("IDRAK_WINDOW_KERNELS", Devices, "on", "0 or false: sliding-window and soft-capped attention through basic operations over the whole cache instead of the attention kernels (to compare or isolate them)", OnDevice),
        new("IDRAK_WEIGHT_PLACEMENT", Devices, "auto (stream while IDRAK_OFFLOAD=1)", "Where a decoder's layers go on a GPU (WeightPlacements): device (all there; a model that does not fit fails), split (the first layers there as its free memory allows, the rest computed by the CPU from system memory), stream (all there, what does not fit kept in system memory, staged each pass or read in place: IDRAK_WEIGHT_STAGING) or auto (the device when it fits, else split or stream by the bus, the device's readings and the CPU's measured at load)", OnDevice),
        new("IDRAK_WEIGHT_STAGING", Devices, "measured", "How a streaming placement reads the layers it keeps in system memory: on (staged on the device before each layer computes), off (read in place where they live by every pass) or auto (whichever the device's readings measure faster at load, for a decoding step and for a prompt's pass of IDRAK_WEIGHT_PROMPT_ROWS rows apart: a layer's bytes over the bus and the device's reading against the device's reading in place)", OnDevice),
        new("IDRAK_WEIGHT_PROMPT_ROWS", Devices, "256", "The rows of a prompt's pass a streaming placement measures its readings at (in device memory and in place), deciding whether a pass longer than a decoding step's reads the layers kept in system memory in place; 0: none measured, such a pass staged", OnDevice),
        new("IDRAK_DEVICE_LAYERS", Devices, "auto", "The decoder layers a split keeps on the GPU: a count, or auto (as its measured free memory allows); --device-layers on run, serve, ui and tune wins", OnDevice),
        new("IDRAK_VIEWS", Devices, "on", "0, false, off or no: permutes, transposes, narrows, selects and expands copy their input instead of returning views that share its storage (TensorViews.Enabled; the same results, to check against)", OnDevice),
        new("IDRAK_WEIGHT_GROW", Devices, "on", "0, false, off or no: a split or auto placement keeps its layers where the load put them instead of moving them between the GPU and the CPU at step boundaries as the GPU's free memory changes", OnDevice),
        new("IDRAK_LAZY_LOAD", Devices, "off", "1, true, on or yes: each decoder layer is read and built on its first use, so a model of any size starts at once (the checkpoint stays open while the model is loaded)", OnDevice),
        new("IDRAK_MOE_EXPERTS", Devices, "auto", "Where a mixture-of-experts model's experts live (ExpertPlacements): resident (every expert on the GPU), offload (the most used of each layer in a GPU cache, learned from the routing's counts, the rest in system memory, copied in when the router picks them) or auto (resident when the model fits the GPU's measured free memory, else offload); --moe-experts on run, serve, ui and tune wins; with IDRAK_LAZY_LOAD=1 each expert is read the first time it is picked", OnDevice),
        new("IDRAK_MOE_DEVICE_EXPERTS_MB", Devices, "as the free memory allows", "The megabytes of experts an offloading expert placement keeps on the GPU (at least one expert a layer), instead of sizing the cache from the GPU's measured free memory", OnDevice),
        new("IDRAK_MOE_COLD", Devices, "copy", "What an offloaded expert the router picks does when it is not on the GPU: copy (copied in, the least used resident one going back first) or cpu (its rows computed by the CPU from system memory, as llama.cpp's --cpu-moe; copied in once it is picked more often than a resident one)", OnDevice),
        new("IDRAK_LEND_DEVICE_MEMORY", Devices, "off", "1, on, true or yes: a load that does not fit a device asks the models already on it to give back device memory (their layers to the host, cheapest first, each loan said to the telemetry) before it goes to the host; off, the new model goes to the host and the loaded ones keep their speed (ComputeResources.LendDeviceMemory)", OnDevice),
        new("IDRAK_MOE_CACHE_ELASTIC", Devices, "on", "0, off, false or no: the caches of a mixture's experts placed apart keep their placed size; on, a prompt's pass that meets a shortage of the device's memory first takes a quarter of each back, once a pass (the least used experts to system memory), before layers go back to the host or the pass takes smaller pieces, a step boundary short of the run's working memory takes it from them before a layer goes back, and at step boundaries they grow back into room beside the run's need (ComputeResources.ElasticExpertCaches)", OnDevice),
        new("IDRAK_MOE_ROUTING", Devices, "device where it can", "host: mixture-of-experts blocks read their routing back to the host and compute it there, then run the experts through the device's expert operations where it has them (else each expert's own layers), instead of routing where the tensors are (MixtureOfExperts.RoutesOnDevice; the same results bit for bit, to compare or isolate them; a step routed on the host is not recorded)", OnDevice),
        new("IDRAK_POWER_SOURCE", Devices, "as the system reports", "ac or battery: the power source tuning choices are measured and kept under", OnDevice),

        new("IDRAK_CACHE", Tuning, "~/.cache/idrak", "The cache folder: downloaded models, tuning choices, compiled kernels (--cache wins for the tool; an app sets ComputeResources.CacheFolder)", [Every]),
        new("IDRAK_AUTOTUNE", Tuning, "1 (measure)","0, false, off or no (every backend alike): the formulas only, no measuring of kernel choices on the device", OnDevice),
        new("IDRAK_TUNING_CACHE", Tuning, "on, under the cache folder", "0, false, off or no: measured choices are not kept (CPU, CUDA, HIP, Vulkan and the cluster's); a path: the CUDA and HIP choices' folder, with Vulkan's file vulkan-tuning.tsv (unless IDRAK_VULKAN_TUNING_CACHE names one). Processes saving at once both keep their choices (a lock beside each file)", Caches),
        new("IDRAK_TUNING_KEEP", Tuning, "4", "The builds whose measured choices a device's tuning file keeps side by side (CUDA's and HIP's sections, one an identity of device, driver and library build; Vulkan's kernel choices, unless IDRAK_VULKAN_TUNING_KEEP; the CPU's variants of each shape), the least recently used left out first, so builds run in turn each keep their own; at least 1 (ComputeResources.TuningBuildsKept)", Caches),
        new("IDRAK_TUNE_NEIGHBOUR_OCTAVES", Tuning, "1", "How far a measured kernel choice reaches, in octaves of the work that follows the data (a convolution's, product's or attention's batch and lengths): a size class none measured takes the nearest measured class's choice within it instead of measuring (ComputeResources.TuningNeighbourOctaves); 0: every class measured", OnDevice),
        new("IDRAK_TUNE_BUDGET_MS", Tuning, "500", "How long the first use of a shape may stall while its kernel choices are measured, in milliseconds: each candidate runs once, and where every candidate's full rounds would outlast it, only those clearly slower than the quickest single run are left out; the rest are always measured in full (ComputeResources.TuningBudget; Vulkan and HIP)", OnDevice),
        new("IDRAK_TUNE_CONFIDENCE", Tuning, "0.8", "When a measurement's rounds (CPU, CUDA, Vulkan, HIP) count as settled and stop: each candidate's median has an interval from its own samples' order statistics that holds the median at this confidence, and every candidate sits inside or outside the 3 % tie band of the fastest within its interval; a head to head stops once every other lane is slower than the leader at this confidence. 1: every round (ComputeResources.TuningConfidence)", [Every]),
        new("IDRAK_TUNE_ROUNDS_SHARE", Tuning, "4", "How long a measurement's timed rounds may run (CPU, CUDA, Vulkan, HIP), in multiples of IDRAK_TUNE_BUDGET_MS: past it, each of its phases stops at its next even round, settled or not; 0: no limit (ComputeResources.TuningRoundsShare)", [Every]),
        new("IDRAK_TUNE_STEP_BAND", Tuning, "0.10", "How far behind the measurement's winner a decoding step's candidate may be (a share of its time) and still be re-timed in the real step: a product measured on its own ranks its lanes other than the step runs them; 0 keeps the head to head's tie alone (ComputeResources.StepTieBand)", OnDevice),
        new("IDRAK_TUNE_INNER_LANES", Tuning, "0", "1: a lane's own settings (CUDA's split, rows and warps) are decided in the decoding step before the choice among its lanes (inner first), as a composition's inner choices always are; 0 (the default) leaves them as measured (ComputeResources.StepInnerLanes)", OnDevice),
        new("IDRAK_TUNE_STEP_DRIFT", Tuning, "0.03", "How far apart one lane's two chunks of a decoding step's re-time in the real step may be (a share of the faster; each chunk its faster half) and still decide: further apart, the step's time moved inside the set (a device leaving a low clock state part way through it) and the set starts its chunks over (ComputeResources.StepDrift)", OnDevice),
        new("IDRAK_TUNE_STEP_RESTARTS", Tuning, "2", "How many times a decoding step's re-time may start a set's chunks over where its lanes' chunks drifted apart past IDRAK_TUNE_STEP_DRIFT; 0 never (ComputeResources.StepRestarts)", OnDevice),
        new("IDRAK_RETIME_LIMIT_S", Tuning, "120", "The most seconds a measured choice's tie is re-timed in the real pass (from its opening) or decoding step (from its first chunk) before it is closed on its first lane, the head to head's winner, so a tie the pass cannot tell apart or cannot time ends on every device; 0: no limit (ComputeResources.RetimeLimit)", [Every]),
        new("IDRAK_CPU_HIDE", Tuning, "none", "The CPU tuner's ways with a fallback, taken away (comma-separated): retime.pass (a measured choice's tie keeps its head to head's winner, not re-timed again inside the real pass), tune.quiet (every measurement waits for the runtime's quiet, also where its candidates' code settled before), rows.stream (a few rows of x by a B transposed, MatMul's transposeB, by the tiles, not the rows' own kernel: the same bits), tune.cold (a stored weight's product candidates timed on the weight itself, warm in the cache, not on its copies rotated past the caches while the CPU holds more than they do), retime.group (each choice of a grouped or gate/up pass a point of its own in the pass, not one point for the pass's choices), decode.runs (decoding attention a row at a time, not each row's positions in runs, a run to each thread, a key/value head's paired rows reading the keys once), tiles.tail (a decoding product's tiles whole to the end of its call, not its last round cut to half their width: the same bits), kv.widen (every unit of a prompt's attention reads a typed cache's rows through its type, not the call's rows widened into floats once: the same bits), attn.tiles (a prompt's attention a row or a pair of rows a unit, never a tile of a head's rows reading its keys and values once for the tile: the same bits)", OnDevice),
        new("IDRAK_TUNE_LOG", Tuning, "not set", "1: print every tuning measurement (candidates, time ratios, the choice) to the error output", OnDevice),
        new("IDRAK_TUNE_BUSY", Tuning, "not set", "1: refuse a kernel choice measured while the device was busy (a calibration read timed as each measurement starts and ends, past three times its idle spread) and measure it again, at most three times; a choice still refused is used in this process only and not saved (CUDA, Vulkan and HIP)", OnDevice),
        new("IDRAK_VULKAN_TUNE_OPS", Tuning, "every operation", "Operation names (comma-separated: MatMul, Rows, Splits, SpanAttention, …): only these measure their Vulkan kernel choices, the others keep the stored or formula's (diagnostics: isolating one operation's measurement)", OnDevice),
        new("IDRAK_VULKAN_TUNING_CACHE", Tuning, "follows IDRAK_TUNING_CACHE (<cache>/vulkan/tuning.tsv)", "0, false, off or no: no Vulkan tuning file; a path: the file, over IDRAK_TUNING_CACHE", Caches),
        new("IDRAK_HIP_KERNEL_CACHE", Tuning, "<cache>/hip/kernels", "0, false, off or no: HIP's kernels are not kept (its kernel set and the kernels a stored type's load writes assembled at every start); a path: the folder", Caches),
        new("IDRAK_HIP_KERNEL_CACHE_MB", Tuning, "1024", "The most MiB HIP's kernel cache keeps of the kernels a load writes (a stored type's, each one's code object): past it, the least recently written files go (ComputeResources.HipKernelCacheBytes)", Caches),
        new("IDRAK_CUDA_KERNEL_CACHE", Tuning, "<cache>/cuda/kernels", "0, false, off or no: the CUDA kernels' compiled code is not kept (the driver compiles their PTX itself, one module at a time); a path: the folder", Caches),
        new("IDRAK_CUDA_KERNEL_CACHE_MB", Tuning, "1024", "The most MiB the CUDA kernel cache keeps: past it, the least recently written files go (ComputeResources.CudaKernelCacheBytes)", Caches),

        new("IDRAK_OFFLOAD", Memory, "not set", "1 or true: move tensors to system memory when device memory runs out", OnDevice),
        new("IDRAK_KV_CACHE_TYPE", Memory, "auto", "float32, float16, int8 (a float32 scale per 32 values), int8row (a float32 scale a row) or bfloat16 forces the key/value caches' format (KeyValueLayouts.DefaultLayout; --kv over it); auto: float16 where one float16 rounding of the keys and values passes the precision gate of the model's key and value weights' types and the device holds such a cache (CUDA, CPU), float32 otherwise (F16, BF16, F32 models)", OnDevice),
        new("IDRAK_KV_PROMPT_WIDEN", Memory, "float16", "float16 or float32: what a prompt over int8 key/value rows widens the rows it can see to on CUDA and Vulkan (ComputeResources.StoredPromptsInFloat32): float16, one rounding past each value's code times its scale, runs the float16 cache's prompt lanes; float32 keeps every value exact on the float32 cache's lanes", OnDevice),
        new("IDRAK_STATE_SNAPSHOTS", Memory, "0 (automatic)", "How many snapshots of the recurrent layers' per-sequence state a decoding context keeps (the lengths it can rewind to: a prompt kept for the next one, a draft's tokens checked); 0: each kept while the device's measured room holds it twice over, the oldest giving way (ComputeResources.StateSnapshots)", OnDevice),
        new("IDRAK_LINEAR_ATTENTION_CHUNK", Tuning, "0 (measured)", "The tokens a linear attention's prompt runs in at a time (its chunked form; 1: token by token); 0: each device's measured length for the shape and prompt length (ComputeResources.LinearAttentionChunk)", OnDevice),
        new("IDRAK_LINEAR_ATTENTION_APPROX_NORM", Tuning, "1", "0, false, off or no: a linear attention's q and k norms take the rounded square root and a division rather than the hardware's reciprocal square root (CUDA's recurrent kernel; ComputeResources.LinearAttentionApproximateNorm)", OnDevice),
        new("IDRAK_KV_GROW", Memory, "on (grow)", "0: each new decoding context reserves its key/value caches' whole capacity at once; else they start at what the first step needs (rounded up to 256 positions) and double up to the capacity when needed (DecodingContext.DefaultGrowCaches)", OnDevice),
        new("IDRAK_KV_SHARE_PREFIX", Memory, "0", "1, true, on or yes: a model's generations keep their key/value caches in pages they share (TextGenerator.SharePrefix): a prompt that starts as another's, running now or earlier, reads its pages instead of computing and holding them again, the replies the same; serve's concurrent requests with one system prompt hold it once", ["chat", "run", "complete", "agent", "serve", "ui"]),
        new("IDRAK_KV_PAGE_TOKENS", Memory, "64", "The positions a page of the shared key/value cache holds (IDRAK_KV_SHARE_PREFIX; TextGenerator.PageTokens): prompts share whole pages", ["chat", "run", "complete", "agent", "serve", "ui"]),
        new("IDRAK_CPU_THREADS", Memory, "every core", "The most CPU threads the library's kernels, loaders and parsers use (ComputeResources.MaxCpuThreads; --threads wins for a command)", [Every]),
        new("IDRAK_CPU_MEMORY_LIMIT_MB", Memory, "unlimited", "The most MiB of tensor memory on the CPU (ComputeResources.CpuMemoryLimit)", [Every]),
        new("IDRAK_CPU_WIDEN_MB", Memory, "the CPU's caches together (its last level and every core's L2)", "The most MiB of a typed key/value cache's rows (float16 or another stored type) a CPU prompt's attention widens into float32 at once, a group of heads at a time (one at least): a prompt of any length reads its cache widened, the buffer this size; the results are the same at any size (ComputeResources.CpuWidenedBytes)", [Every]),
        new("IDRAK_UPLOAD_COPY_THREADS", Memory, "every CPU thread the library uses", "The most host threads one upload's copy into CUDA's pinned staging is split over, a stretch of IDRAK_UPLOAD_COPY_STRETCH_KB each; 1: every copy on the calling thread (ComputeResources.UploadCopyThreads)", [Every]),
        new("IDRAK_UPLOAD_COPY_STRETCH_KB", Memory, "128", "The least KiB each thread copies of an upload split over several; a copy shorter than two stays on the calling thread (ComputeResources.UploadCopyStretchBytes)", [Every]),
        new("IDRAK_MAPPED_UPLOADS", Memory, "auto: read with the host tier where the file is larger than the host's available memory and the tier has room (IDRAK_HOST_WEIGHT_CACHE_LEAST_SHARE), map elsewhere", "How a weight read in place from a file's mapping reaches another device (an expert copied in): map (copied out of the mapping: fastest where the file is in the system's cache), prompt (a prompt's passes read from the file, IDRAK_FILE_READS_IN_FLIGHT reads at once, a decoding step's few copies out of the mapping), read (every copy read from the file, the host tier keeping what was read: where the file is larger than the host's memory, a prompt's pass about twice as fast and the answer faster than the mapping's faults) or auto (ComputeResources.MappedUploadReads)", [Every]),
        new("IDRAK_FILE_READS_IN_FLIGHT", Memory, "4", "The library's reads of a file under way at once (an expert's pieces, a wave's experts), when IDRAK_MAPPED_UPLOADS reads: past 4 a solid-state disk read no faster; 1: one at a time (ComputeResources.FileReadsInFlight)", [Every]),
        new("IDRAK_FILE_READ_PIECE_KB", Memory, "1024", "The most KiB one read of a file takes, a multiple of 4 (ComputeResources.FileReadPieceBytes)", [Every]),
        new("IDRAK_HOST_WEIGHT_CACHE_MB", Memory, "auto: as many as the host's available memory holds beside IDRAK_HOST_WEIGHT_CACHE_RESERVE_MB", "The most MiB of weights read from their files (IDRAK_MAPPED_UPLOADS reading) the host keeps after their upload, the most recently used first, so an expert copied in again uploads from the host's memory instead of its file; 0: none kept (ComputeResources.HostWeightCacheBytes)", [Every]),
        new("IDRAK_HOST_WEIGHT_CACHE_LEAST_SHARE", Memory, "0.25", "The least share (0 to 1) of a file's weights read in place the host tier must expect room for (the commit available less its reserve and the device's charge) before IDRAK_MAPPED_UPLOADS=auto reads the file: a tier of a fifth of a mixture's experts already answers faster than the mapping where the file does not fit the host's memory, one of a seventh slower (ComputeResources.HostWeightCacheLeastShare)", [Every]),
        new("IDRAK_HOST_WEIGHT_CACHE_RESERVE_MB", Memory, "the library's host reserve (IDRAK_HOST_MEMORY_RESERVE_MB: an eighth of the host's memory)", "MiB of the host's available memory the kept weights always leave: under it they give their least recently used back to the system, so they shrink as the host's memory is taken (ComputeResources.HostWeightCacheReserveBytes)", [Every]),
        new("IDRAK_FILE_READS_UNBUFFERED", Memory, "auto: past the system's cache for a file larger than the host's available memory", "1, true, on or yes: the library's reads of a file go past the system's cache (several times a page fault's speed, and its pages do not fill the host's memory; a handle past the cache drops the file's cached pages, so only where the cache cannot hold it anyway); 0, false, off or no: through it (ComputeResources.FileReadsUnbuffered)", [Every]),
        new("IDRAK_CPU_POOL_IDLE_MS", Memory, "30000", "How long, in ms, a size of the CPU pool stays cached with none of its blocks taken or given back before they are freed; 0: kept until a miss (ComputeResources.CpuPoolIdle)", [Every]),
        new("IDRAK_GPU_POOL_IDLE_MS", Memory, "30000", "How long, in ms, a size of a CUDA, Vulkan or HIP device's pool (its cached blocks, and the pinned system blocks it keeps for reuse) stays cached with none of its blocks taken or given back before they go back to the driver, once the device has finished with them; 0: kept until a release or a miss (ComputeResources.GpuPoolIdle)", [Every]),
        new("IDRAK_CUDA_PARALLEL_COMPILE", Tuning, "on", "0 or false: a CUDA device's kernel modules load through the driver's own compile, one at a time, instead of its linker side by side with the code kept (ComputeResources.CudaParallelCompile)", OnDevice),
        new("IDRAK_CUDA_COMPILE_THREADS", Tuning, "the CPU threads", "How many of a CUDA device's kernel modules compile at once where it loads several together (ComputeResources.CudaCompileThreads)", OnDevice),
        new("IDRAK_CUDA_MODULE_PIECE_KB", Tuning, "64", "The least KiB of PTX a piece of a CUDA kernel module holds where the module is cut by kernel into pieces that compile side by side (at most IDRAK_CUDA_COMPILE_THREADS of them); 0: every module compiles whole (ComputeResources.CudaModulePieceBytes)", OnDevice),
        new("IDRAK_CUDA_DRIVER_CACHE", Tuning, "on", "off, 0 or false: CUDA_CACHE_DISABLE=1 for the whole process before the driver starts, where the library's kernel cache keeps the CUDA kernels' code and CUDA_CACHE_DISABLE is not set: faster first-run compiles (the driver writes its own cache one module at a time), at the cost of the driver's cache for any other CUDA code in the process (ComputeResources.CudaDriverCache)", OnDevice),
        new("CUDA_CACHE_DISABLE", Tuning, "not set", "The CUDA driver's own variable: 1 keeps no JIT cache of its own for the process; IDRAK_CUDA_DRIVER_CACHE=off sets it where it is not set (ComputeResources.CudaDriverCache)", OnDevice),
        new("IDRAK_TUNE_GIVE_BACK", Memory, "on", "0 or false: what a measurement of a CUDA, Vulkan or HIP device's kernel choices left in the device's pool (its candidates' outputs and scratch, its replays' copies) stays cached for reuse instead of going back to the driver when the measurement ends (ComputeResources.TuningGivesBack)", [Every]),
        new("IDRAK_CPU_POOL_GIVE_BACK_MB", Memory, "a sixty-fourth of the CPU's memory", "The MiB the CPU pool's frees (a released model, the idle sizes) add up to before the runtime's heap is compacted and the memory goes back to the system; negative: never (ComputeResources.CpuPoolGiveBack)", [Every]),
        new("IDRAK_MAP_WEIGHTS", Memory, "on", "0, off, false or no: a checkpoint's projection weights kept in system memory (the CPU's layers, a mixture's experts kept off the device) are copied into the process's memory instead of held where the file lies, mapped read-only (ComputeResources.MapWeights)", [Every]),
        new("IDRAK_WEIGHT_MIX", Memory, "measured", "How -w TYPE gives each weight matrix its type: measured (for a type of fewer bits a value than IDRAK_WEIGHT_MIX_BELOW_BITS, a plan measured on the model and kept in the cache folder's weight-plans: each group of matrices written alone as each type of IDRAK_WEIGHT_LADDER from the one asked, the calibration loss's rise measured, the most loss taken away a byte bought within the roles mix's bytes; applied once every group is measured, the roles mix until then), roles (the token table and the head as IDRAK_WEIGHT_MIX_TABLE, the roles of IDRAK_WEIGHT_MIX_STEP_UP one step up IDRAK_WEIGHT_LADDER) or pure (every matrix the type); a wider type is every matrix the type whatever the mix (PretrainedOptions.WeightMix, WeightMixes)", [Every]),
        new("IDRAK_WEIGHT_TYPES", Memory, "none", "The caller's own types over the mix: KEY=TYPE entries separated by ; or , (a key a role: table, head, query, key, value, attention_output, gate, up, down, other; or a matrix's name in the description, layers.3.mlp.down, a * any one part: layers.3.mlp.experts.*.down; a name wins over a role)", [Every]),
        new("IDRAK_WEIGHT_MIX_BELOW_BITS", Memory, "4", "The roles and measured mixes apply to a -w type of fewer bits a value than this", [Every]),
        new("IDRAK_WEIGHT_MIX_TABLE", Memory, "q6_k", "The token table's and the head's type under the roles mix (never fewer bits than asked)", [Every]),
        new("IDRAK_WEIGHT_MIX_STEP_UP", Memory, "value,attention_output,down", "The roles the roles mix writes one step up IDRAK_WEIGHT_LADDER", [Every]),
        new("IDRAK_WEIGHT_LADDER", Memory, "q2_k,q3_k,q4_k,q5_k,q6_k,q8_0", "The types a step up walks and the measured plan probes, fewest bits first", [Every]),
        new("IDRAK_WEIGHT_PROBE_SECONDS", Memory, "900 a load; every group for idrak convert", "The seconds the measured plan's probe may take, its model's load included: its measurements are kept as they are made, the roles mix is used until every group is measured, and the next -w load or conversion of the same source and type resumes where it stopped (the load says how far it is); 0 measures nothing (the roles mix). Set, it bounds a conversion too", [Every]),
        new("IDRAK_WEIGHT_PROBE_REFERENCE", Memory, "q8_0", "The type the measured plan's probe holds the model's matrices in while it measures each group (a matrix stored in no more bits a value stays as stored)", [Every]),
        new("IDRAK_WEIGHT_PROBE_TOKENS", Memory, "1024", "The calibration text's tokens the measured plan's probe scores (in windows of at most 512, each scored from its 257th)", [Every]),
        new("IDRAK_WEIGHT_PROBE_BAND", Memory, "4", "The consecutive layers one role's matrices (a dense projection's, or a mixture's experts') are measured together over by the measured plan's probe", [Every]),
        new("IDRAK_WEIGHT_PROBE_TEXT", Memory, "the library's weight-calibration.en.txt", "A text file the measured plan's probe scores instead of the library's own calibration text (generic everyday prose: letters, a report, explainers, a newsletter, notes, release notes, travel tips)", [Every]),
        new("IDRAK_CONVERTED_CACHE_MB", Memory, "half the cache folder's drive's free space when a copy is written", "The most MiB the converted copies of GGUF checkpoints take in the cache folder's converted folder: a load whose weights are written as another type (-w) keeps the converted file there, keyed by the source's identity, the type and the encoder's version, and a later load reads it instead of converting; the least recently used go first; 0: none kept (ComputeResources.ConvertedCacheBytes)", [Every]),
        new("IDRAK_GPU_MEMORY_LIMIT_MB", Memory, "the card's memory", "The most MiB of tensor memory on each GPU (ComputeResources.GpuMemoryLimit)", OnDevice),
        new("IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB", Memory, "measured: what the driver took for the device beyond Idrak's own (its start, its kernels' loads)", "The least MiB IDRAK_GPU_MEMORY_RESERVE_MB's default keeps free on each device, where a sixteenth is less (ComputeResources.GpuMemoryReserveFloor)", OnDevice),
        new("IDRAK_GPU_MEMORY_RESERVE_MB", Memory, "a sixteenth of the card, at least the floor", "MiB kept free on each GPU for the display and other programs (ComputeResources.GpuMemoryReserve); 0: none", OnDevice),
        new("IDRAK_HOST_MEMORY_RESERVE_MB", Memory, "an eighth of the host's memory", "MiB of the host's memory (physical and commit) a device whose storages are mapped into the process leaves free: a measurement that would leave less takes a lighter path (ComputeResources.HostMemoryReserve); 0: the device's reserve alone", OnDevice),
        new("IDRAK_DEVICE_COMMIT_SHARE", Memory, "measured: each device's, once a process", "The share of each byte of a CUDA, Vulkan or HIP device's memory the platform charges to the host's commit (a display driver that backs device memory with the host's commit charges 1): a load's placement counts it against the host's room beside the host's own copies of weights, and keeps experts, then layers, on the host until both fit (ComputeResources.DeviceCommitShare)", OnDevice),
        new("IDRAK_HOST_AVAILABLE_MB", Memory, "measured", "Diagnostics: the host's memory left, in MiB, reported instead of the reading (to reproduce a smaller machine's room)", OnDevice),
        new("IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB", Memory, "measured: the most a step needed beyond what it left", "The least MiB IDRAK_OFFLOAD_RETURN_HEADROOM_MB's default keeps free, where an eighth is less (ComputeResources.OffloadReturnHeadroomFloor)", OnDevice),
        new("IDRAK_OFFLOAD_RETURN_HEADROOM_MB", Memory, "an eighth of the card, at least the floor", "MiB kept free when offloaded tensors come back to the GPU (ComputeResources.OffloadReturnHeadroom)", OnDevice),
        new("IDRAK_ACTIVATION_ESTIMATE", Memory, "1 (estimate)", "0 or false: a tune starts from its activation settings and steps down only when a step runs out of device memory, instead of starting each batch shape at the rung its estimated memory fits (FineTuningOptions.EstimateActivations; --no-activation-estimate)", ["tune", "train", "distill", "reinforce", "test"]),
        new("IDRAK_WORKSPACE_SHARE", Memory, "0.5", "The share of a device's free memory one operation's working buffers may take at once (unfolded convolution patches, composed attention scores, a measured batch); in (0, 1] (ComputeResources.WorkspaceShare)", OnDevice),
        new("IDRAK_PROMPT_LAST_ROW", Memory, "on", "0, false, off or no: a prompt's pass for the next token runs its last decoder layer's work after attention (the output projection, the residual and the feed-forward block) over every position, then keeps the last; else over the last position alone (its keys and values still written for every position)",
            ["chat", "run", "batch", "compare", "complete", "agent", "serve", "ui", "bench", "eval", "reinforce", "distill"]),
        new("IDRAK_PREFILL_CHUNK", Memory, "0 (measured)", "The positions a prompt's pass feeds the model at a time, a long prompt cached piece by piece so the pass holds one piece's activations (GenerationOptions.PrefillChunk when that is 0); 0: as many as the workspace share of the device's free memory holds, the whole prompt on a device that reports none",
            ["chat", "run", "batch", "compare", "complete", "agent", "serve", "ui", "bench", "eval", "reinforce", "distill"]),
        new("IDRAK_PREFILL_MIN_CHUNK", Memory, "256", "The fewest positions a measured piece of a prompt's pass takes (IDRAK_PREFILL_CHUNK 0): each piece is a pass through every layer, so little memory measured free never makes a long prompt a pass per few positions (GenerationOptions.PrefillMinChunk when that is 0)",
            ["chat", "run", "batch", "compare", "complete", "agent", "serve", "ui", "bench", "eval", "reinforce", "distill"]),
        new("IDRAK_TRACK_STORAGES", Memory, "not set", "1 or true: record every storage a device makes with the method that made it, for Backend.LiveStorages (a debug listing)", OnDevice),
        new("IDRAK_GPU_CHUNK_MB", Memory, "32 of the device's allocation pages", "MiB of the chunks long-lived blocks (weights, attention caches) share on a GPU; 0: each block its own allocation", OnDevice),
        new("IDRAK_GPU_STACK_BYTES", Memory, "none beyond what kernels need", "The stack of each GPU thread, reserved for every thread the device can run at once", OnDevice),
        new("IDRAK_LOOKUP_TABLES", Memory, "auto", "auto, host or device: where a frozen model's separate token table lives (auto: on the GPU until it is full)", OnDevice),

        new("IDRAK_CPU_PARALLEL_ELEMENTS", Cpu, "measured", "Overrides the element-wise parallel cut-over (tests and benchmarks)", OnDevice),
        new("IDRAK_CPU_VECTORS", Cpu, "auto", "The vector paths of the CPU's kernels: auto, native, portable or scalar (ComputeResources.CpuVectors; every path gives the same results)", OnDevice),
        new("IDRAK_MEMORY_REFRESH_MS", Cpu, "250", "How long a reading of the system's memory is kept before it is read again, in ms; 0: read on every call", OnDevice),
        new("IDRAK_PRECISION_SHARE", Devices, "default", "The share of a stored type's own weight error a CUDA, Vulkan or HIP product's rounding of x may add (ComputeResources.PrecisionShare, the precision gate every lane that rounds x is offered by and the device proof holds it to): a positive number or a fraction (0.25, 1/4, 4); not set (or default), an eighth for every form of x but the int8 digits of a scaled integer block type of codes up to 8 bits (Q4_K, Q8_0, the 2- to 6-bit K types, the IQ and TQ types), which take IDRAK_INT8_PRECISION_SHARE's default: one digit, as the CPU's integer lanes; set, it applies to every form, those int8 digits included (1/8: two digits for Q4_K and Q8_0); above an eighth the lanes round x more coarsely, in fewer int8 digits or float terms: faster, with more of x's rounding in the products; a type with no scale keeps float32's floor, and device proofs and the CUDA, Vulkan and HIP tuning records are keyed by the shares in effect", OnDevice),
        new("IDRAK_INT8_PRECISION_SHARE", Devices, "4", "The precision gate's share for x's int8 digits over a scaled integer block type of codes up to 8 bits, every type the CPU's integer lanes take (ComputeResources.Int8PrecisionShare): not set (or default), IDRAK_PRECISION_SHARE's where that is set, else 4 (ProductPrecision.Int8Share: one int8 digit a block of 32 for every such type); every other form of x and type takes IDRAK_PRECISION_SHARE", OnDevice),
        new("IDRAK_DEVICE_PROOF", Devices, "open", "How a device proves itself when it is opened (DeviceProof): open (a few seeded cases of its operations against the CPU's results, recorded under the cache folder's tuning/proof so a warm start reads the record), full (every case, odd shapes and timings), off (no proof) or throw (as open, and a case that differs stops the device instead of sending its operation to the host); idrak devices --prove runs the full proof on demand", OnDevice),
        new("IDRAK_DEFAULT_PICK_WAIT", Devices, "2", "How long the default device's pick waits for a listed device's proof where no record holds its model step, in multiples of the best device's proof so far: past it the device is left out of the pick and recorded as not finished (later starts skip it until its device or driver changes), its proof going on; 0 waits for every proof (ComputeResources.DefaultPickWait)", OnDevice),
        new("IDRAK_REFUSED_KERNELS", Devices, "fall back", "throw: a kernel the driver refuses reaches the caller instead of falling back (to find the fault)", OnDevice),

        new("IDRAK_VULKAN_KERNELS", Vulkan, "on", "0 or false: every operation through the host fallback (to compare or isolate a kernel)", OnDevice),
        new("IDRAK_VULKAN_HIDE", Vulkan, "none", "Runs a Vulkan device as a lower device or an older driver would (comma-separated; to prove those paths on this one): api=1.1 or api=1.2 (a lower Vulkan version: features core above it only where their extension is listed), plain (Vulkan 1.1 with no optional feature: the floor every type runs on), and features the kernels do not use: 8bit, 16bit (storage access), int8, int16, int64, float16, float64 (arithmetic), dot (integer dot products), bf16, float8, coop.f16, coop.s8, coop.bf16, coop.fp8, coop2, coop (every cooperative-matrix kind), subgroups (reductions through workgroup memory alone), sizecontrol (no per-kernel subgroup size), rte16, infnan (no SignedZeroInfNanPreserve: the driver may assume every float is finite), timestamps, push (descriptor sets, never pushed), graphs (no recorded graphs: steps run directly), layout (explicit workgroup layout), memorymodel (no Vulkan memory model: no pass whose workgroups hand each other their writes), blocks (no block lane of decoding attention), blocks.grouped (no grouped block lane of decoding attention, a workgroup a key/value head's block for all its query rows), blocks.parts (no two-dispatch form of the grouped block lane, its blocks' states merged by a dispatch of their own: the form a device without the memory model takes), floatrows (no few-rows lane of the float32 product), stagedterms (no staged term lane of the 16-bit float prompts), parts (a pass's batch submitted whole, not in parts as it is recorded), coop2staged (no staged cooperative_matrix2 lane of the float32 product), coop2half (no cooperative_matrix2 float16 lane of the quantized prompt products), coop2piped (no cooperative_matrix2 lanes of the quantized prompt products staged ahead), coop2bytes (no cooperative_matrix2 int8 lanes of the prompt products whose codes are their own int8s as stored, as Q8_0's), coop2quads (no cooperative_matrix2 int8 lanes of the quantized prompt products staged ahead by 16-byte loads), coop2cover (none of their covering form: W's blocks that are not whole 16-byte words by the 16-byte words that cover them), rowsfactored (no factored form of the decoding products' rows lane: each value times its factors, then x), coop2wide (no wide form of the cooperative_matrix2 int8 prompt lane by 16-byte loads: two tiles of W's rows over two of x's, x in one stage), halfheads (no team-a-head lanes of the float16 cache's heads' norms and rotation), addnormheld (the decoding step's residual and norm pass reads its row twice and reduces it through workgroup memory, not held in registers and reduced through subgroups); and the tuner's ways with a fallback: retime.alone (every tie set used at a point of the pass takes its sample there, not only the first, each sample one use rather than the set's every place in the pass), retime.replay (a decoding step's tie keeps its replay's winner, not re-timed in the real decoding step's chunks), retime.passes (a prompt's tie re-timed by its uses' segments in the pass, not over whole prompt passes), tune.parts (a measurement runs every candidate whole, not leaving the clearly slower ones out on parts first: of a product's rows, of a row kernel's columns, of the rows each expert takes), tune.screen (a replayed measurement leaves the clearly slower candidates out only where they would outlast the tuning budget, not always), tune.settle (a measurement right after another warms the device up as long as one after a pause), settle.each (a measurement right after another, as the last measurement's end says, warms up a short while in passes of one run a submission, not once where the device's own work says it is at its clocks, nor in passes of runs back to back), subgroup.all (a device of one subgroup size measures each kernel's subgroup size too, not running its default), tune.prebuild (a measurement's candidates build their pipelines one after another in their first runs, not side by side before them), prebuild.load (a model's stored types' prompt kernels built only inside their prompt's measurement, not ahead as its weights are placed), route.first (a route's decoding kernel has its own choice measured first, every width and split, not first run at its formula's choice against the route and left out unmeasured where it is past the budget's margin), tile.gated (a prompt's gate/up pair is the two products, then the gated activation: no fused tile of the products' lane with the activation as its epilogue)", OnDevice),
        new("IDRAK_VULKAN_WIDTH", Vulkan, "measured", "Forces the kernels' workgroup width (a power of two within the device's limits; diagnostics only)", OnDevice),
        new("IDRAK_VULKAN_WIDTH_PROBE", Vulkan, "on", "0: keep the formula's width without measuring", OnDevice),
        new("IDRAK_VULKAN_HANDOFF_CHECK", Vulkan, "on", "0, false, off or no: the kernels whose workgroups hand each other their writes (the fused residual and norm pass, decoding attention's block lane) are offered without the check a device runs once per driver when it opens (they against the composition, bit for bit; a device that fails it composes them, its telemetry says why); IDRAK_VULKAN_HIDE=memorymodel takes them away", OnDevice),
        new("IDRAK_VULKAN_STORAGE", Vulkan, "measured", "staging, mapped-device, mapped-cached or mapped-uncached: the memory tensors are kept in (a memory the device does not offer is said, and the measured choice used)", OnDevice),
        new("IDRAK_VULKAN_WEIGHT_STORAGE", Vulkan, "measured", "staging, mapped-device, mapped-cached, mapped-uncached, or same (with the other tensors): the memory long-lived tensors (a model's weights, a read's caches) are kept in; by default the memory the device reads fastest, measured at start (a memory the device does not offer is said, and the measured choice used; where it holds no more, the rest go with the other tensors)", OnDevice),
        new("IDRAK_VULKAN_WEIGHT_STORAGE_MIN_BYTES", Vulkan, "65536", "bytes: the smallest long-lived tensor kept in the long-lived tensors' memory (IDRAK_VULKAN_WEIGHT_STORAGE); smaller ones (a norm's gains, a scale) stay with the other tensors, which the host reads in place where they are mapped", OnDevice),
        new("IDRAK_VULKAN_MEMORY_BUDGET", Vulkan, "on where reported", "0 or false: the driver's memory budget (VK_EXT_memory_budget) is not read; the memory available is the heap less what is in use and the reserve", OnDevice),
        new("IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE", Devices, "on", "0 or false: an integrated GPU whose system memory is larger than its own is not listed a second time (after every device, as \"NAME, system memory\") with its tensors there", OnDevice),
        new("IDRAK_VULKAN_STAGING", Vulkan, "not set", "1 or true: copies go through staging buffers everywhere", OnDevice),
        new("IDRAK_VULKAN_STAGING_BYTES", Vulkan, "from the heap", "The staging buffer's size in bytes (tests)", OnDevice),
        new("IDRAK_VULKAN_PAGE_BYTES", Vulkan, "from the heap", "The size of the memory pages storages are carved from, in bytes (tests)", OnDevice),
        new("IDRAK_VULKAN_MAX_STORAGE_BYTES", Vulkan, "maxStorageBufferRange", "Lowers the largest storage binding, to reach the windowed paths on any device (tests)", OnDevice),
        new("IDRAK_VULKAN_MAX_ALLOCATIONS", Vulkan, "the driver's cap", "Lowers the memory allocation count cap (to reproduce a low cap on any device)", OnDevice),
        new("IDRAK_VULKAN_PIPELINE_CACHE", Vulkan, "on", "0, false, off or no: no pipeline cache file is kept (the driver's own cache alone); on: the device's compiled pipelines kept beside the Vulkan tuning cache (vulkan-pipelines-DEVICE.bin), read at start where it is this device's and driver's", OnDevice),
        new("IDRAK_VULKAN_PIPELINE_CACHE_MB", Vulkan, "1024", "The most MiB a Vulkan pipeline cache file holds: past it, the file is deleted and the next process keeps only its own pipelines", OnDevice),
        new("IDRAK_VULKAN_BATCH_COMMANDS", Vulkan, "measured", "Commands recorded per submitted batch", OnDevice),
        new("IDRAK_VULKAN_TUNING_KEEP", Vulkan, "IDRAK_TUNING_KEEP (4)", "Builds (kernel generators' fingerprints) whose kernel choices a device keeps in the Vulkan tuning file: the running build's and the newest others; older builds' lines are left out when the file is read", OnDevice),
        new("IDRAK_VULKAN_BATCH_MS", Vulkan, "250", "Milliseconds of device work a submitted batch is cut at (each batch timed on the device, the commands a batch of a prompt's pass or of other work may hold following them); 0: no bound", OnDevice),
        new("IDRAK_VULKAN_IN_FLIGHT", Vulkan, "measured", "Batches in flight at once", OnDevice),
        new("IDRAK_VULKAN_PIPELINE_STATS", Vulkan, "not set", "1 or true (diagnostics): where the device lists VK_KHR_pipeline_executable_properties, each pipeline's statistics as its driver reports them (registers, workgroup memory, scratch, occupancy) once it is built: to the profile file (IDRAK_VULKAN_PROFILE) where one is written, else to the error output", OnDevice),
        new("IDRAK_VULKAN_GRAPHS", Vulkan, "measured", "replayed, single or live: how a decoding step runs: replayed from a recorded graph (single: recorded without simultaneous use, a replay waiting for its last), or run live every step; by default each form re-timed in the real decoding step's chunks and the fastest kept, a tie within 3 % holding replayed keeping replayed (IDRAK_VULKAN_HIDE=graphs still turns graphs off)", OnDevice),
        new("IDRAK_VULKAN_BARRIERS", Vulkan, "where storages are shared", "all: a barrier before every command (diagnostics: results that change with it point to a missed dependency)", OnDevice),
        new("IDRAK_VULKAN_BARRIER_KERNELS", Vulkan, "none", "Kernel names (comma-separated; copy and fill for copies and fills): a barrier before each of their commands (diagnostics)", OnDevice),
        new("IDRAK_VULKAN_KERNEL_LOG", Vulkan, "none", "A file the names of the Vulkan commands recorded are appended to, once each (diagnostics)", OnDevice),
        new("IDRAK_VULKAN_CHECK_NAN", Vulkan, "not set", "1: read back what every Vulkan kernel writes and report the first that writes NaN or +inf, naming it (slow; records no graphs; diagnostics)", OnDevice),
        new("IDRAK_VULKAN_PROFILE", Vulkan, "none", "A file the Vulkan queue's trace is appended to: each command recorded, each batch submitted (its device time on two timestamps, the host's wait for it), each graph recorded or replayed, each pipeline built (its kernel, the build's time, the calls that asked for it), each read and write of device memory by the host (diagnostics)", OnDevice),
        new("IDRAK_VULKAN_PROFILE_COMMANDS", Vulkan, "not set", "1 with IDRAK_VULKAN_PROFILE: each Vulkan command also timed alone on the device (a barrier and timestamps around it; records no graphs; diagnostics)", OnDevice),
        new("IDRAK_VULKAN_PROFILE_REPLAYS", Vulkan, "not set", "1 with IDRAK_VULKAN_PROFILE: each graph the Vulkan queue replays also timed on the device as it runs (a timestamp as the queue reaches it and one after its last command): its start and end in the trace, so a decoding step's device time and the device's idle time between steps read apart (diagnostics)", OnDevice),
        new("VK_ICD_FILENAMES", Vulkan, "the loader's search", "The Vulkan loader: which driver (ICD) files to use (needed for Turnip on a phone)", [.. OnDevice, "setup android"]),
        new("VK_DRIVER_FILES", Vulkan, "the loader's search", "The Vulkan loader: the newer name of VK_ICD_FILENAMES", [.. OnDevice, "setup android"]),
        new("VK_INSTANCE_LAYERS", Vulkan, "none", "The Vulkan loader: layers to enable (e.g. validation), read by the loader itself", OnDevice),

        new("IDRAK_HIP_RUNTIME", Hip, "the system's search", "A HIP runtime (a file name or path) tried before the graphics driver's", OnDevice),
        new("IDRAK_HIP_CODE_OBJECT", Hip, "5, then 4", "The code object version Idrak writes HIP's GCN kernels in (5 or 4), when the runtime needs one", OnDevice),
        new("IDRAK_HIP_ARGUMENT_BYTES", Hip, "4096", "The most bytes of kernel arguments a HIP GCN kernel may declare: one of the library's past it is left out (its operation through the host fallback), a plug-in's refused", OnDevice),
        new("IDRAK_HIP_HIDE", Hip, "none", "HIP's tuner ways with a fallback, taken away (comma-separated): retime.pass (a stored product's tie keeps its head to head's winner, not re-timed again inside the real pass), retime.passes (a prompt's tie re-timed by its uses' segments in the pass, not over whole prompt passes), retime.group (each ask of a grouped product a point of its own in the pass, not one point for the group's choice and its parts'), offload (an allocation past the device's limit fails as before, never pinned system memory, whatever IDRAK_OFFLOAD says), stage (offloaded weights read in place over the bus, no device copies per layer), prefetch (each layer's copies on the work stream when it is staged, none in the background), digits (a stored product never takes x as int8 digits by the dot products of four bytes), tile.piped (a prompt's stored product never takes the pipelined tile beside the tiled kernel), tile.piped2 (nor the pipelined tile that reads its LDS two k a batch), attention.tiled.h (a prompt over a float16 key/value cache never takes the tiled attention kernels, attention_decode_h a block a row instead), attention.tiled.hs (nor the float16 cache's split-rows tiled kernels, whose halves of a block take a tile's rows apart; the other tiled kernels stay), attention.tiled.stored (nor attention over a cache of bfloat16 or int8 rows, its span kernel a block a row instead), tile.gated (a prompt's gate and up projections never take the fused gate/up tiles: the two products, then the activation), attention.deep (a float16 cache's decoding never takes its deep-loads kernel, attention_decode_h_deep), rows.preload (a decoding step's stored products, groups and gate/up pairs never take the few-row forms that issue a round's loads at once), rows.ahead (nor those that issue their loads a block ahead), rows.quads (a stored product over int8 or int16 rows under a float32 scale never takes the few-row forms that read its codes 16 bytes at a time and its scale once a row), rows.quads.ahead (nor, over int8 or int16 rows under a float32 scale, the few-row forms that read the codes 16 bytes at a time with their loads issued ahead), tile.wide (nor the wide tile of 8 x 8 outputs a work-item over blocks of 128 x 128), tile.wide4 (nor its 8 x 4 form over blocks of 128 rows by 64), tile.late (nor the wide tiles' late forms, W decoded after a step's products with its loads in flight under them)", OnDevice),
        new("IDRAK_HIP_HOST_MEMORY", Hip, "measured", "The kind of HIP's pinned blocks that hold offloaded tensors in system memory: coherent (fine-grained: the device reads them without its caches), noncoherent (coarse-grained: kept in the device's caches between synchronization points) or auto (a kernel's read in place of a block of each kind timed at the first offload and the faster kept with the device's tuning; the coherent kind where the device does not report mapping host memory)", OnDevice),
        new("IDRAK_HIP_KERNELS", Hip, "on", "0 or false: HIP's GCN kernels stay off, every operation through the host fallback (to compare or isolate a kernel)", OnDevice),
        new("IDRAK_HIP_POINTWISE_BLOCKS", Hip, "8", "Blocks of 256 an element-wise HIP launch may take per compute unit (its grid-stride loop takes the rest)", OnDevice),
        new("IDRAK_HIP_ATTENTION_SPLIT", Hip, "measured, else 512", "Key positions one split of a HIP attention row takes (a multiple of 256; 0: no splits); unset, the split count is measured per shape (decoding's and over tables of ranges), 512 positions a split while nothing is measured; the splits are merged in split order", OnDevice),
        new("IDRAK_HIP_ATTENTION_ROWS", Hip, "measured", "Query rows of a head one block of HIP's tiled attention takes (2, 4 or 8, sharing each key and value tile; 0 or 1: a block a row), within the device's LDS; unset, a prompt's lane is measured per shape (the tiled kernel at 2, 4 or 8 rows against the decoding kernel)", OnDevice),
        new("IDRAK_HIP_GRAPHS", Hip, "on", "0, false, off or no: HIP records no graphs (a decoding step runs launch by launch); on where the runtime has the graph calls and records an empty stream", OnDevice),
        new("IDRAK_HIP_FINISH", Hip, "block", "How HIP finishes split sums and the fused decoding kernels' tails: block (the launch's last block, counted by a self-resetting counter: one launch) or launch (a second kernel); both add in the same order", OnDevice),
        new("ROCM_PATH", Hip, "/opt/rocm", "Where ROCm is (Linux)", OnDevice),

        new("IDRAK_VOICES", Sources, "voices/ under IDRAK_CACHE or ~/.cache/idrak", "The installed voices' folder (--voices wins; with --cache given and this unset: voices/ under it)", VoiceStore),
        new("IDRAK_ESPEAK", Sources, "espeak-ng on the PATH", "The espeak-ng program the phonemizer runs for a speech model whose text front end wants phonemes (Idrak.Audio.Plugins.EspeakNg.EspeakNgPhonemizer)", ["speak", "pretrain", "tune", "serve"]),
        new("IDRAK_ESPEAK_VOICE", Sources, "the checkpoint's language", "The espeak-ng voice the phonemizer uses instead of the model's language", ["speak", "pretrain", "tune", "serve"]),
        new("IDRAK_MP3_BITRATE", Audio, "128 for stereo, 64 for mono (96 and 64 below 32 kHz)", "The MP3 encoder's constant bit rate in kbit/s (Mp3EncodeOptions.Bitrate)", ["speak"]),
        new("IDRAK_MP3_RATE", Audio, "the sound's rate", "The rate MP3 is written at, in Hz: 32000, 44100, 48000, 16000, 22050 or 24000", ["speak"]),
        new("IDRAK_MP3_CHANNELS", Audio, "joint", "How two channels are written to MP3: joint, stereo or mono (the channels' mean)", ["speak"]),
        new("IDRAK_MP3_QUALITY", Audio, "standard", "The MP3 encoder's effort a granule: fast, standard or high", ["speak"]),
        new("IDRAK_MP3_LOWPASS", Audio, "by the bit rate", "The MP3 encoder's low-pass in Hz; 0: none", ["speak"]),
        new("IDRAK_MP3_FRAMES_PER_TASK", Audio, "by the length", "Frames an MP3 encoding task takes at once (the frames are encoded in parallel)", ["speak"]),
        new("IDRAK_AUDIO_CLEAN", Audio, "none", "The audio pipeline transcribe runs the sound through before the model hears it, files and --live (--audio-clean wins, none turns it off): \"highpass=80, dehum=50, presence=3, agc\"; idrak audio processors lists the processors", ["transcribe"]),
        new("IDRAK_RNNOISE_MODEL", Audio, "rnnoise/rnnoise.rnnn under IDRAK_CACHE or ~/.cache/idrak", "The rnnoise processor's model file when a step gives no model=PATH (RNNoise's classic format)", ["audio process", "audio processors", "transcribe", "speak", "pretrain", "voice train", "data audio"]),
        new("IDRAK_TOKENIZER_FORMAT", Sources, "the first file found: tokenizer.json, then a SentencePiece model, then vocab.txt", "Which tokenizer file a model folder is read from when it holds several: tokenizer.json, sentencepiece or vocab.txt (TokenizerOptions.Format)", Tokenizing),
        new("IDRAK_TOKENIZER_CACHE", Sources, "100000", "Encoded words a tokenizer keeps, so a repeated word is looked up instead of encoded again; 0: none (TokenizerOptions.PieceCacheLimit)", Tokenizing),
        new("IDRAK_TOKENIZER_CLEANUP", Sources, "the model's tokenizer_config.json (else off)", "1: a decode takes out the space before punctuation and English contractions (\" .\" to \".\"); 0: keeps it (TokenizerOptions.CleanUpSpaces)", Tokenizing),
        new("IDRAK_TOKENIZER_MAX_WORD_CHARS", Sources, "the tokenizer's own (100)", "WordPiece: a longer word (in characters) is one unknown token (TokenizerOptions.MaxInputCharsPerWord)", Tokenizing),
        new("IDRAK_TOKENIZER_ALPHA", Sources, "not set (sampling off)", "Unigram: subword regularization, each encode samples a segmentation with probability by exp(alpha x its score) (TokenizerOptions.SamplingAlpha)", Tokenizing),
        new("IDRAK_TOKENIZER_NBEST", Sources, "-1 (the whole lattice)", "Unigram sampling: draw from this many best segmentations; 1: the best; 0 or less: the whole lattice (TokenizerOptions.SamplingBest)", Tokenizing),
        new("IDRAK_TOKENIZER_SEED", Sources, "not set (unseeded)", "Unigram sampling: the seed of the tokenizer's draws, so the same encodes sample the same segmentations (TokenizerOptions.SamplingSeed)", Tokenizing),
        new("IDRAK_TOKENIZER_WORKERS", Sources, "0 (every core)", "Threads a batch encode spreads over (TokenizerOptions.Workers)", Tokenizing),
        new("HF_TOKEN", Sources, "the saved login", "The Hugging Face access token for gated and private models and datasets", [.. Models, .. Data, .. Logins], Secret: true),
        new("HUGGING_FACE_HUB_TOKEN", Sources, "not set", "The older name of HF_TOKEN", [.. Models, .. Data, "doctor"], Secret: true),
        new("HF_TOKEN_PATH", Sources, "<HF_HOME>/token", "The file holding the saved Hugging Face token", [.. Models, .. Data, .. Logins]),
        new("HF_HOME", Sources, "~/.cache/huggingface", "The Hugging Face folder (its hub cache is searched for models; its token file is read)", [.. Models, .. Data, .. Logins]),
        new("HF_HUB_CACHE", Sources, "<HF_HOME>/hub", "The Hugging Face hub cache searched for already downloaded models", Models),
        new("HF_ENDPOINT", Sources, "https://huggingface.co", "The Hugging Face hub address (a mirror)", [.. Models, .. Data, "doctor"]),
        new("OLLAMA_MODELS", Sources, "the store's own folder in the home folder", "The local model store whose GGUF models are read by name", Models),
        new("GITHUB_TOKEN", Sources, "not set", "A token for private repositories and higher rate limits (github: data sources)", [.. Data, .. Logins], Secret: true),
        new("GH_TOKEN", Sources, "not set", "Read when GITHUB_TOKEN is not set", Data, Secret: true),
        new("GITHUB_API_URL", Sources, "https://api.github.com", "The repository API root (an enterprise server)", [.. Data, "doctor"]),
        new("KAGGLE_USERNAME", Sources, "from kaggle.json", "The Kaggle account name (kaggle: data sources)", [.. Data, .. Logins]),
        new("KAGGLE_KEY", Sources, "from kaggle.json", "The Kaggle API key", [.. Data, .. Logins], Secret: true),
        new("KAGGLE_CONFIG_DIR", Sources, "~/.kaggle", "The folder holding kaggle.json", [.. Data, .. Logins]),
        new("ZENODO_TOKEN", Sources, "not set", "A token for restricted Zenodo records (zenodo: data sources)", Data, Secret: true),

        new("IDRAK_CONFIG", Tool, "~/.idrak/config.json", "The config file (--config wins)", [Every]),
        new("HOME", Tool, "the user's home folder", "The folder ~ stands for (the config file, the shell's history); an app with none sets its own", ["config get", "config set", "shell"]),
        new("IDRAK_CONFIG_PROFILE", Tool, "the config's \"profile\"", "The config profile to use (a name under \"profiles\" in the config)", [Every]),
        new("IDRAK_PORT", Tool, "the config's serve.port, else 7317", "The port serve and ui listen on and the client commands call when --port is not given", ["serve", "ui", "api", "ping", "server ps", "server stop", "server load", "server unload"]),
        new("IDRAK_MCP_TRANSPORT", Tool, "stdio", "MCP's transport without --transport: stdio or http (streamable HTTP, local)", ["mcp serve", "serve"]),
        new("IDRAK_MCP_ADDRESS", Tool, "127.0.0.1:0 (the system picks a port, printed)", "The http transport's host:port without --mcp-address; a remote host needs --mcp-allow-remote", ["mcp serve", "serve"]),
        new("IDRAK_MCP_TOKEN", Tool, "a random token, printed", "The bearer token the http MCP transport requires when --mcp-token is not given; none: no token", ["mcp serve", "serve"], Secret: true),
        new("IDRAK_MCP_MAX_SESSIONS", Tool, "1024", "Most open http MCP sessions without --mcp-max-sessions (0: no limit); over it 503, Retry-After", ["mcp serve", "serve"]),
        new("IDRAK_MCP_REPLACE_IDLE", Tool, "0", "1: at the limit a new http session closes the longest-idle one (--mcp-replace-idle); 0: 503", ["mcp serve", "serve"]),
        new("IDRAK_API_KEY", Tool, "not set", "The key serve requires and the client commands (api, ping, server ...) send when --api-key is not given", ["serve", "ui", "api", "ping", "server ps", "server stop", "server load", "server unload", "cluster ui", "cluster sim"], Secret: true),
        new("IDRAK_SERVE_REQUIRE_KEY", Tool, "0", "1, true, on or yes: serve and ui refuse to listen on an address other machines reach (0.0.0.0, a LAN address) without a key (--require-key); 0: they print a warning first", ["serve", "ui"]),
        new("IDRAK_SERVE_CONTROL_ORIGINS", Tool, "none", "Browser origins (comma-separated, * for any) whose pages may call serve's control endpoints (POST /idrak/load, /idrak/unload, /idrak/stop) when --control-origins is not given; the server's own page and the origins --cors names may always", ["serve", "ui"]),
        new("IDRAK_SERVE_REFUSE_PROXIED_IMAGE_URLS", Tool, "0", "1, true, on or yes: serve and ui refuse every image URL a proxy would carry (--refuse-proxied-image-urls); 0: an https one goes through a tunnel to the address checked, a plain http one through a proxy is refused", ["serve", "ui"]),
        new("IDRAK_SERVE_PRIVATE_IMAGE_URLS", Tool, "0", "1, true, on or yes: with --allow-image-urls, image downloads may reach loopback, link-local, private, multicast and reserved addresses (--allow-private-image-urls); 0: refused, a 400 naming the URL", ["serve", "ui"]),
        new("IDRAK_SERVE_ANY_CONTENT_TYPE", Tool, "0", "1, true, on or yes: serve's JSON routes read a body whatever its Content-Type says (--any-content-type); 0: another declared type is a 415", ["serve", "ui"]),
        new("IDRAK_PROGRESS", Tool, "console on a terminal, else none", "The progress reporter: console (one line redrawn in place), plain (a line at intervals), json (a JSON object a line) or quiet; also read by ProgressReporters.Start in the library (an app's choice wins)", [Every]),

        new("IDRAK_TRACE", Tool, "not set", "1 or true: errors print the stack as well", [Every]),
        new("IDRAK_LANG", Tool, "en", "The language of the tool's messages: en or ar (--lang and the config's \"lang\" win); JSON stays English", [Every]),
        new("IDRAK_LANG_RENDER", Tool, "auto", "How Arabic reaches the terminal: auto, visual (shaped and reordered by the tool), visual-right or logical (--lang-render and the config's \"lang-render\" win)", [Every]),
        new("NO_COLOR", Tool, "not set", "Set and not empty: no colour in the output", [Every]),
        new("TERM", Tool, "as the terminal sets it", "dumb: no colour in the output; mlterm...: the terminal shows Arabic itself (--lang-render auto)", [Every]),
        new("TERM_PROGRAM", Tool, "as the terminal sets it", "mintty or Apple_Terminal: the terminal shows Arabic right to left itself; vscode, iTerm.app, WezTerm: it does not (--lang-render auto)", [Every]),
        new("VTE_VERSION", Tool, "as the terminal sets it", "5800 or above (VTE 0.58, GNOME Terminal and others): the terminal shows Arabic right to left itself (--lang-render auto)", [Every]),
        new("KONSOLE_VERSION", Tool, "as the terminal sets it", "Set (Konsole): the terminal shows Arabic right to left itself (--lang-render auto)", [Every]),
        new("MLTERM", Tool, "as the terminal sets it", "Set (mlterm): the terminal shows Arabic right to left itself (--lang-render auto)", [Every]),
        new("WT_SESSION", Tool, "as the terminal sets it", "Set (Windows Terminal): Arabic is shaped and reordered by the tool (--lang-render auto)", [Every]),
        new("IDRAK_UPDATE_INDEX", Tool, "the package feed", "Where idrak update reads the published versions (a URL or a local file; mirrors and tests)", ["update"]),

        new("IDRAK_BENCH_WARMUP", Tests, "2s", "The longest warm-up of one kernel benchmark measurement before its timed calls (a duration: 500ms, 2s; 0: none beyond the first, cold call); --warmup wins", ["bench"]),
        new("IDRAK_BENCH_WARMUP_CALLS", Tests, "100000", "The most warm-up calls of one kernel benchmark measurement; --warmup-calls wins", ["bench"]),
        new("IDRAK_BENCH_SETTLE", Tests, "5", "Percent: a kernel benchmark's warm-up stops once its last rounds' medians agree within it and the last round compiled no method; --settle wins", ["bench"]),
        new("IDRAK_BENCH_SETTLE_ROUNDS", Tests, "3", "How many warm-up rounds in a row must agree before a kernel benchmark's timed calls; --settle-rounds wins", ["bench"]),
        new("IDRAK_BENCH_WARMUP_ROUND", Tests, "100ms", "The shortest warm-up round of a kernel benchmark (at least one call); --warmup-round wins", ["bench"]),
        new("IDRAK_BENCH_FILL_ROUNDS", Tests, "1000", "The most warm-up runs a model benchmark adds while the device re-times its measured choices' ties in the real step or pass (0: none); --fill-rounds wins", ["bench"]),
        new("IDRAK_BENCH_FILL_FULL_EVERY", Tests, "32", "While only a prompt's ties are open, a model benchmark's fill run is the prompt alone and every Nth in a row a whole generation (1: every run whole); --fill-full-every wins", ["bench"]),
        new("IDRAK_BENCH_FILL_STALL", Tests, "3", "The runs in a row that leave every open choice as it was after which a model benchmark's fill stops (a tie the run never reaches); 0: never; --fill-stall wins", ["bench"]),
        new("IDRAK_BENCH_DOCUMENTS_CASES", Tests, "all", "The cases idrak bench documents runs, comma-separated (open, text-lines, text-content, text-parallel, images, draw, write-image, write-vector, edit-incremental, edit-rewrite, fill, sign, check) or all; --cases wins", DocumentBenchCommands),
        new("IDRAK_BENCH_DOCUMENTS_SETS", Tests, "samples,large", "The sets idrak bench documents runs on: samples, large (the sample generator's, under test-output/documents), or folders and PDF files, comma-separated; --sets wins", DocumentBenchCommands),
        new("IDRAK_BENCH_DOCUMENTS_DPI", Tests, "150,300", "The resolutions idrak bench documents draws pages at, in dots per inch, comma-separated; --dpi wins", DocumentBenchCommands),
        new("IDRAK_BENCH_DOCUMENTS_REPEAT", Tests, "3", "The warm runs of each idrak bench documents case after its cold one (the median is kept); --repeat wins", DocumentBenchCommands),
        new("IDRAK_BENCH_DOCUMENTS_DRAW_FILES", Tests, "50", "The most files an idrak bench documents drawing case takes from a set, spread evenly (0: all); --draw-files wins", DocumentBenchCommands),
        new("IDRAK_BENCH_DOCUMENTS_DRAW_PAGES", Tests, "10", "The most pages an idrak bench documents drawing case draws of a file (0: all); --draw-pages wins", DocumentBenchCommands),
        new("IDRAK_BENCH_DOCUMENTS_FONT", Tests, "none (such text is left out and counted)", "A font file idrak bench documents' write-vector case writes text in whose font a file does not embed; --font wins", DocumentBenchCommands),
        new("IDRAK_DEVICES", Tests, "every listed device", "Devices the test runner uses, comma-separated (cpu, cuda:0, vulkan:0, ...)", ["test", "report"]),
        new("IDRAK_FILTER", Tests, "every test", "Run only tests whose names contain this text", ["test", "report"]),
        new("IDRAK_TIMEOUT", Tests, "300", "Seconds a running test may go without progress (since its start or its last step done) before it is reported as HANG and the run stops", ["test", "report"]),
        new("IDRAK_SPIRV_VAL", Tests, "spirv-val on PATH", "The SPIR-V validator the kernel tests use", ["test"]),
        new("IDRAK_PROFILE", Tests, "0", "1, true, on or yes: profile every command as --profile does (a report of its time, memory, kernel choices measured, host fallbacks and inference stages when it ends); 0, false, off or no: only with --profile", [Every]),
        new("IDRAK_VERBOSE", Tests, "0", "1, true, on or yes: every command verbose as --verbose makes it (its own extra lines, and the library's work as it happens on the error stream: prompt passes, decoding, kernel choices measured, host fallbacks, device failures, graph recordings that failed); 0, false, off or no: only with --verbose (the test runner takes --verbose and --profile as flags only)", [Every]),
        new("IDRAK_PROFILE_COLD", Tests, "1", "1 or 0: a repeated profile (ProfileOptions.FromEnvironment, as the test runner reads it) runs its workload once cold first; not for --profile, which watches the one run", ["test"]),
        new("IDRAK_PROFILE_WARM", Tests, "3", "The warm runs a repeated profile measures (the test runner's); not for --profile", ["test"]),
        new("IDRAK_PROFILE_PROBES", Tests, "all", "The probes a profile runs, separated by commas (all, none, or names such as cpu,heap,jit,memory,tuning,fallbacks,graphs,inference); for --profile the default is every probe that does not change the run, and a named intrusive one (operations, kernels, stages, timings) measures the run itself, its cost in the times", [Every]),
        new("IDRAK_PROFILE_STATISTIC", Tests, "median", "median, mean, min or max: the warm runs' figure a repeated profile reports; not for --profile", ["test"]),
        new("IDRAK_PROFILE_FORMAT", Tests, "table", "The writer a profile is written with (table, markdown, csv or json), --profile's included", [Every]),
        new("IDRAK_PROFILE_OUT", Tests, "the console (--profile: the error stream)", "A file a profile is appended to (--profile's report too; its folder is made)", [Every]),

        new("IDRAK_RL_ALGORITHM", Reinforcement, "ppo", "The algorithm: reinforce, ppo, grpo or distill (a language model's), or dqn (off-policy, an environment of numbers)", ReinforcementRun),
        new("IDRAK_RL_ESTIMATOR", Reinforcement, "the algorithm's (grpo: group; ppo: gae, returns without a critic; else returns)", "The advantage estimator: gae, group, leave-one-out or returns", ReinforcementRun),
        new("IDRAK_RL_GROUP", Reinforcement, "auto (8, 4 or 2 dividing the episodes for group and leave-one-out, else 1)", "The episodes of a group: reset with the same seed and compared with each other", ReinforcementRun),
        new("IDRAK_RL_EPISODES", Reinforcement, "16", "The episodes of each iteration's rollout, played at once (a multiple of the group)", ReinforcementRun),
        new("IDRAK_RL_ENVIRONMENTS", Reinforcement, "every CPU thread (IDRAK_CPU_THREADS)", "The most environments stepped at once; results do not depend on it", ReinforcementRun),
        new("IDRAK_RL_PARALLEL_STEPS", Reinforcement, "auto (measured on the first rounds)", "on, off or auto: whether environments step in parallel", ReinforcementRun),
        new("IDRAK_RL_ITERATIONS", Reinforcement, "100", "The iterations of a run (a rollout, its advantages, the updates)", ReinforcementRun),
        new("IDRAK_RL_EPOCHS", Reinforcement, "the algorithm's (ppo 4, else 1)", "Passes over each rollout's episodes", ReinforcementRun),
        new("IDRAK_RL_MINIBATCH", Reinforcement, "0 (the whole rollout)", "Episodes per update (optimizer step)", ReinforcementRun),
        new("IDRAK_RL_GAMMA", Reinforcement, "0.99", "The discount γ of gae and returns", ReinforcementRun),
        new("IDRAK_RL_LAMBDA", Reinforcement, "0.95", "GAE's λ", ReinforcementRun),
        new("IDRAK_RL_GROUP_SCALE", Reinforcement, "the estimator's (true)", "true or false: the group estimator divides by the group's deviation", ReinforcementRun),
        new("IDRAK_RL_NORMALIZE_ADVANTAGES", Reinforcement, "the estimator's (false)", "true or false: gae and returns normalize the batch's advantages", ReinforcementRun),
        new("IDRAK_RL_CLIP", Reinforcement, "0.2", "The ratio's clip ε of ppo and grpo", ReinforcementRun),
        new("IDRAK_RL_KL", Reinforcement, "0", "The weight β of the KL penalty to the reference (above 0 needs a reference policy)", ReinforcementRun),
        new("IDRAK_RL_KL_ESTIMATOR", Reinforcement, "k3", "The KL estimator: k1, k2 or k3", ReinforcementRun),
        new("IDRAK_RL_ENTROPY", Reinforcement, "0", "The weight of the entropy bonus", ReinforcementRun),
        new("IDRAK_RL_VALUE", Reinforcement, "0.5", "The weight of the value head's squared error", ReinforcementRun),
        new("IDRAK_RL_NORMALIZE", Reinforcement, "the loss's (ppo, reinforce: token; grpo: sequence)", "How a policy loss divides the step's sum: token, sequence or constant", ReinforcementRun),
        new("IDRAK_RL_MAX_GRAD_NORM", Reinforcement, "1", "The largest gradient norm an update applies (0: no clip)", ReinforcementRun),
        new("IDRAK_RL_SCHEDULE", Reinforcement, "constant", "The learning-rate schedule over the run's updates: cosine, linear, constant or wsd", ReinforcementRun),
        new("IDRAK_RL_WARMUP", Reinforcement, "0", "The schedule's warm-up share of the updates", ReinforcementRun),
        new("IDRAK_RL_TEMPERATURE", Reinforcement, "1", "The temperature rollouts sample at (and idrak distill --on-policy's student)", OnPolicyRun),
        new("IDRAK_RL_MAX_STEPS", Reinforcement, "0 (the environment's own limit)", "The most steps of an episode before the trainer cuts it", ReinforcementRun),
        new("IDRAK_RL_SEED", Reinforcement, "0", "The run's seed: every episode, draw and shuffle derives from it", ReinforcementRun),
        new("IDRAK_RL_EVALUATE_EVERY", Reinforcement, "0 (no evaluation)", "Greedy evaluation episodes after every this many iterations", ReinforcementRun),
        new("IDRAK_RL_EVALUATION_EPISODES", Reinforcement, "8", "The episodes of an evaluation", ReinforcementRun),
        new("IDRAK_RL_SAVE_EVERY", Reinforcement, "0 (at the end only)", "A checkpoint after every this many iterations", ReinforcementRun),
        new("IDRAK_RL_CHECKPOINTS", Reinforcement, "none", "The folder checkpoints are written to (iteration-N folders)", ReinforcementRun),
        new("IDRAK_RL_RESUME", Reinforcement, "none", "A checkpoint to resume from: an iteration-N folder, or a checkpoint folder (its latest)", ReinforcementRun),
        new("IDRAK_RL_LOG", Reinforcement, "none (idrak reinforce: DIR/log.jsonl)", "A file each iteration is appended to as a JSON line (the cluster dashboard shows a reinforce run from it)", ReinforcementRun),
        new("IDRAK_RL_PASS_RETURN", Reinforcement, "1", "The return an episode passes at: an iteration's pass rate is the share of its episodes that reach it (none: no pass rate)", ReinforcementRun),
        new("IDRAK_RL_PAIRS", Reinforcement, "none (a policy loss)", "Preference rounds: the PreferencePairSources name whose pairs each iteration trains on (group: the best and worst answer of a group by reward; verdict: a rejected answer against the text kept)", ReinforcementRun),
        new("IDRAK_RL_PREFERENCE_LOSS", Reinforcement, "dpo", "The preference loss of IDRAK_RL_PAIRS: dpo, orpo or simpo", ReinforcementRun),
        new("IDRAK_RL_PREFERENCE_REFERENCE", Reinforcement, "previous", "What the preference loss trains against: previous (the adapter as the iteration began) or base (adapters off)", ReinforcementRun),
        new("IDRAK_RL_PAIR_OPTIONS", Reinforcement, "none", "The pair source's options as key=value pairs separated by commas (group: margin; verdict: verdicts)", ReinforcementRun),
        new("IDRAK_RL_PREFERENCE_LOSS_OPTIONS", Reinforcement, "none", "The preference loss's options as key=value pairs separated by commas (dpo: beta, label-smoothing; orpo: lambda; simpo: beta, gamma)", ReinforcementRun),
        new("IDRAK_RL_OPTIMIZER", Reinforcement, "adam", "A module policy's optimizer: adamw, adam or sgd", ReinforcementRun),
        new("IDRAK_RL_LEARNING_RATE", Reinforcement, "0.0003", "A module policy's learning rate (the schedule's base)", ReinforcementRun),
        new("IDRAK_RL_HIDDEN", Reinforcement, "64,64", "The hidden widths of the networks idrak reinforce builds for an environment of numbers (none: one linear layer)", ReinforcementRun),
        new("IDRAK_RL_ACTIVATION", Reinforcement, "tanh", "The activation between those networks' layers: tanh, relu, gelu or sigmoid", ReinforcementRun),
        new("IDRAK_RL_VALUE_HEAD", Reinforcement, "auto (ppo, gae or a value baseline: on; else off)", "on, off or auto: a module policy built from settings has a critic beside its actor", ReinforcementRun),
        new("IDRAK_RL_SHARDS", Reinforcement, "0 (one per rank; 1 in one process)", "The shards a rollout (or an on-policy distillation step's prompts) is cut into: a shard's episodes act together (one call of the policy a round), and on a cluster each rank plays its shards' episodes; a seeded run gives the same episodes on any rank count that shares it", OnPolicyRun),
        new("IDRAK_RL_SPREAD", Reinforcement, "blocks", "How a rollout's episodes (or a distillation step's prompts) are cut into shards: blocks (runs in number order, a group's together) or interleaved (episode k in shard k mod the shards)", OnPolicyRun),
        new("IDRAK_RL_SPREAD_PASSES", Reinforcement, "on", "on or off: on a cluster, a language-model policy's behaviour and reference passes are spread over the ranks (each a run of the batch's sequences, gathered) rather than run whole on every rank", ReinforcementRun),
        new("IDRAK_RL_DQN_LOSS", Reinforcement, "dqn", "The off-policy trainer's algorithm: dqn", OffPolicyRun),
        new("IDRAK_RL_DQN_DOUBLE", Reinforcement, "the loss's (off)", "on or off: double Q-learning (van Hasselt et al. 2016), the next action chosen by the online network and valued by the target one", OffPolicyRun),
        new("IDRAK_RL_DQN_HUBER", Reinforcement, "the loss's (1)", "The Huber loss's δ of DQN's temporal-difference error (0: the squared error)", OffPolicyRun),
        new("IDRAK_RL_DQN_STEPS", Reinforcement, "100000", "The environment steps of an off-policy run (every environment's together)", OffPolicyRun),
        new("IDRAK_RL_DQN_ENVIRONMENTS", Reinforcement, "1", "The environments an off-policy run plays side by side (a round steps each once)", OffPolicyRun),
        new("IDRAK_RL_DQN_REPLAY", Reinforcement, "100000", "The transitions the replay buffer keeps (fixed when the trainer is made; the oldest overwritten)", OffPolicyRun),
        new("IDRAK_RL_DQN_BATCH", Reinforcement, "32", "The transitions of each off-policy update's mini-batch", OffPolicyRun),
        new("IDRAK_RL_DQN_LEARNING_STARTS", Reinforcement, "100", "The steps taken with random actions, and before any update, to fill the replay buffer", OffPolicyRun),
        new("IDRAK_RL_DQN_TRAIN_EVERY", Reinforcement, "4", "The rounds between two off-policy trainings", OffPolicyRun),
        new("IDRAK_RL_DQN_GRADIENT_STEPS", Reinforcement, "1", "The updates of each off-policy training", OffPolicyRun),
        new("IDRAK_RL_DQN_TARGET_EVERY", Reinforcement, "10000", "The environment steps between two updates of DQN's target network", OffPolicyRun),
        new("IDRAK_RL_DQN_TAU", Reinforcement, "1", "How far each target update moves the target network to the online one (1: a copy; below 1: Polyak averaging)", OffPolicyRun),
        new("IDRAK_RL_DQN_EPSILON_START", Reinforcement, "1", "ε of the ε-greedy actions at the start of an off-policy run", OffPolicyRun),
        new("IDRAK_RL_DQN_EPSILON_END", Reinforcement, "0.05", "ε once its linear decay is over", OffPolicyRun),
        new("IDRAK_RL_DQN_EPSILON_FRACTION", Reinforcement, "0.1", "The share of the run's steps over which ε falls from its start to its end", OffPolicyRun),
        new("IDRAK_RL_DQN_LEARNING_RATE", Reinforcement, "0.0001", "The off-policy trainer's learning rate (the schedule's base)", OffPolicyRun),
        new("IDRAK_RL_DQN_MAX_GRAD_NORM", Reinforcement, "10", "The largest gradient norm an off-policy update applies (0: no clip)", OffPolicyRun),
        new("IDRAK_RL_DQN_REPORT_EVERY", Reinforcement, "1000", "The environment steps between two reports of an off-policy run (progress, telemetry, the log's line)", OffPolicyRun),
        new("IDRAK_RL_DQN_EVALUATE_EVERY", Reinforcement, "0 (no evaluation)", "Greedy evaluation episodes of an off-policy run after every this many steps", OffPolicyRun),
        new("IDRAK_RL_DQN_SAVE_EVERY", Reinforcement, "0 (at the end only)", "A checkpoint of an off-policy run (networks, optimizer, replay buffer, episodes under way) after every this many steps", OffPolicyRun),

        new("IDRAK_CLUSTER_TOPOLOGY", Cluster, "none: one node with the devices given", "The topology file of a cluster run (idrak cluster init writes it)", ClusterRun),
        new("IDRAK_CLUSTER_NODE", Cluster, "the node named after this host", "Which node of the topology file this machine is", ClusterRun),
        new("IDRAK_RANK", Cluster, "from the topology file", "This process's rank; needed only on a node with several ranks when a process is started by hand", ClusterRun),
        new("IDRAK_WORLD_SIZE", Cluster, "the topology file's device count", "The number of ranks; with a file, only checked against it", ClusterRun),
        new("IDRAK_COORDINATOR", Cluster, "the topology's first node's address", "host:port where rank 0 listens", ClusterRun),
        new("IDRAK_CLUSTER_TRANSPORT", Cluster, "auto", "The transport (sim, shared-memory, pcie-host, nvlink, direct-link or tcp), or auto for the fastest available per pair", ClusterRun),
        new("IDRAK_CLUSTER_SELECTOR", Cluster, "fastest", "The transport selector", ClusterRun),
        new("IDRAK_CLUSTER_COLLECTIVE", Cluster, "hierarchical with several nodes, else ring", "The collective algorithm (naive, ring or hierarchical)", ClusterRun),
        new("IDRAK_CLUSTER_KEY", Cluster, "not set: nothing listens beyond this machine", "The shared secret every rank proves in its first message (at least 16 characters); never an option, never written", ClusterRun, Secret: true),
        new("IDRAK_CLUSTER_PORT", Cluster, "0 (the system picks)", "The port this rank listens on for its peers", ClusterRun),
        new("IDRAK_CLUSTER_TIMEOUT", Cluster, "120", "Seconds any wait for a peer lasts", ClusterRun),
        new("IDRAK_CLUSTER_RETRIES", Cluster, "3", "Connection attempts at the rendezvous", ClusterRun),
        new("IDRAK_CLUSTER_STOP", Cluster, "auto: shared for in-process simulated ranks, else all-reduce", "How the ranks agree on a stop one of them asks for (Ctrl+C, a timeout): all-reduce, shared, or an app's; every rank then stops at the same step", ClusterRun),
        new("IDRAK_CLUSTER_STOP_EVERY", Cluster, "1", "Step boundaries between the stop agreement's own one-value all-reduces when no collective of the step carried the flag", ClusterRun),
        new("IDRAK_CLUSTER_STOP_WAIT", Cluster, "0 (as long as the step takes)", "Seconds a rank that asked to stop waits for the ranks to agree before it leaves its step on its own, saying why", ClusterRun),
        new("IDRAK_CLUSTER_CHUNK_BYTES", Cluster, "measured at the first collective over a real transport, kept in the tuning cache", "The bytes of a chunk in flight (B, KB, MB, GB); on the simulator unset is one message a piece", ClusterRun),
        new("IDRAK_CLUSTER_CHUNK_PROBE", Cluster, "4 MiB", "The all-reduce each candidate chunk size is timed with when the chunk is measured (B, KB, MB, GB)", ClusterRun),
        new("IDRAK_CLUSTER_TUNING_FILE", Cluster, "the tuning cache's cluster/tuning.txt", "The file the measured chunk and bucket sizes are kept in (empty: none kept)", ClusterRun),
        new("IDRAK_CLUSTER_IN_FLIGHT", Cluster, "2", "Chunks in flight each way: messages a peer has not taken yet, per peer and tag", ClusterRun),
        new("IDRAK_CLUSTER_RECEIVE_BYTES", Cluster, "none (IDRAK_CLUSTER_IN_FLIGHT bounds it)", "The most bytes received from one peer under one tag and not yet taken; a larger message travels alone (B, KB, MB, GB)", ClusterRun),
        new("IDRAK_CLUSTER_ASYNC_STAGING", Cluster, "1", "1 or 0: a finished gradient bucket is copied to the host in the background (pinned slots), not on the training thread", ClusterRun),
        new("IDRAK_CLUSTER_DEVICE_COLLECTIVES", Cluster, "1", "1 or 0: collectives over pcie-host or nvlink keep chunks on the device and sum them there (the same sums)", ClusterRun),
        new("IDRAK_CLUSTER_DEVICE_ACTIVATIONS", Cluster, "1", "1 or 0: a pipeline's activations cross between stages device to device over pcie-host or nvlink (the same values)", ClusterRun),
        new("IDRAK_CLUSTER_DIRECT_WAKE", Cluster, "1", "1 or 0: a waiting receive on a real transport is woken by the thread that queued its message, not through the thread pool", ClusterRun),
        new("IDRAK_CLUSTER_OWN_TENSORS", Cluster, "1", "1 or 0: a pipeline stage or a parameters shard reads only its own tensors from the checkpoint (0: every rank loads the whole model first)", ClusterRun),
        new("IDRAK_CLUSTER_STREAMED_SAVE", Cluster, "1", "1 or 0: a pipeline's or a sharded run's checkpoint is streamed to rank 0 a tensor at a time (0: every share gathered whole first)", ClusterRun),
        new("IDRAK_CLUSTER_SHARE_TUNING", Cluster, "1", "1 or 0: every rank runs rank 0's measured kernel choices (variants, splits, the width, the attention path) instead of measuring its own, so a seeded run on N ranks runs one process's kernels; a rank on another device or driver keeps its own", ClusterRun),
        new("IDRAK_CLUSTER_SOCKET_BUFFER", Cluster, "the system's", "The socket buffers' size (B, KB, MB, GB)", ClusterRun),
        new("IDRAK_CLUSTER_BUCKET_BYTES", Cluster, "measured on the first step (kept in the tuning cache over a real transport)", "The size of a gradient bucket: gradients are reduced a bucket at a time, each sent once the backward pass finished it (B, KB, MB, GB)", ClusterRun),
        new("IDRAK_CLUSTER_MESSAGE_COST", Cluster, "measured on this machine", "Seconds one collective's messages cost beyond their bytes, which the measured bucket size counts", ClusterRun),
        new("IDRAK_CLUSTER_OVERLAP", Cluster, "1", "1 or 0: gradient buckets are reduced while the backward pass continues (the same result either way)", ClusterRun),
        new("IDRAK_CLUSTER_COMPRESSION", Cluster, "top-k with IDRAK_CLUSTER_TOPK, else none", "How gradient buckets are compressed on their way: none or top-k", ClusterRun),
        new("IDRAK_CLUSTER_TOPK", Cluster, "0 (every value)", "The share of gradient values sent, largest first, from 0 to 1", ClusterRun),
        new("IDRAK_CLUSTER_ERROR_FEEDBACK", Cluster, "1", "1 or 0: what a compression did not send (values top-k leaves out) is added to the next step's values", ClusterRun),
        new("IDRAK_CLUSTER_LOCAL_SGD", Cluster, "0 (every step)", "Local SGD: each rank steps on its own gradients and the weights are averaged every this many steps", ClusterRun),
        new("IDRAK_CLUSTER_SYNC_WEIGHTS", Cluster, "0 (never)", "Rank 0 sends its weights every this many steps (ranks of different device kinds round apart)", ClusterRun),
        new("IDRAK_CLUSTER_REBALANCE_EVERY", Cluster, "0 (the first warm steps only)", "Re-measure each rank's speed and re-split the batch every this many steps", ClusterRun),
        new("IDRAK_CLUSTER_REBALANCE_STEPS", Cluster, "3", "Warm steps each rank times before a step's rows are split by the ranks' measured speeds; 0 keeps equal splits", ClusterRun),
        new("IDRAK_CLUSTER_REBALANCE_TOLERANCE", Cluster, "0.1", "How far apart the ranks' measured speeds may be (fastest over slowest, minus 1) and still split equally", ClusterRun),
        new("IDRAK_CLUSTER_ROW_SHARES", Cluster, "measured (IDRAK_CLUSTER_REBALANCE_STEPS)", "Each rank's share of a step's rows set by hand (\"3,2,2,1\", scaled to sum to 1); with IDRAK_CLUSTER_SHARD=parameters every pass's rows split so", ClusterRun),
        new("IDRAK_CLUSTER_GRADIENT_SYNC", Cluster, "local-sgd with IDRAK_CLUSTER_LOCAL_SGD, else all-reduce", "How gradients are kept in step across the ranks (all-reduce or local-sgd)", ClusterRun),
        new("IDRAK_CLUSTER_START", Cluster, "broadcast", "broadcast or check: rank 0's starting values sent to every rank, or every rank's hash compared", ClusterRun),
        new("IDRAK_CLUSTER_SHARD", Cluster, "none", "none, optimizer, gradients or parameters: the state split across ranks (ZeRO-style)", ClusterRun),
        new("IDRAK_CLUSTER_GATHER_BYTES", Cluster, "each rank's share of the trained parameters", "With IDRAK_CLUSTER_SHARD=parameters: the most bytes of weights one layer gathers whole before its forward (B, KB, MB, GB)", ClusterRun),
        new("IDRAK_CLUSTER_PLACEMENT", Cluster, "single", "single or pipeline: how the model is placed", ClusterRun),
        new("IDRAK_CLUSTER_MICROBATCHES", Cluster, "the gradient accumulation", "A pipeline's micro-batches in flight in a step (the step's sequences shared out among them)", ClusterRun),
        new("IDRAK_CLUSTER_SCHEDULE", Cluster, "gpipe", "A pipeline's schedule: the order of each stage's forward and backward passes", ClusterRun),
        new("IDRAK_CLUSTER_STAGES", Cluster, "one per rank", "A pipeline's stages, dividing the ranks; each stage's ranks are data-parallel replicas", ClusterRun),
        new("IDRAK_CLUSTER_PIPELINE_BALANCE", Cluster, "auto", "auto, bytes or memory: cut a pipeline's stages to equal bytes or by the ranks' memory, measured on each rank as the ranks join (else declared in the topology); auto: by memory when it differs", ClusterRun),
        new("IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE", Cluster, "0.1", "How far apart the ranks' measured memory may be (most over least, minus 1) and an automatic cut still gives the stages equal bytes", ClusterRun),
        new("IDRAK_CLUSTER_STAGE_LAYERS", Cluster, "sized by measured memory", "The top-level modules (layers) each pipeline stage holds, in stage order (\"3,5,2\"); overrides the measured memory", ClusterRun),
        new("IDRAK_CLUSTER_PIPELINE_CUTS", Cluster, "measured", "A pipeline's cuts by hand: the first top-level module of each stage after the first (\"3,6\")", ClusterRun),
        new("IDRAK_CLUSTER_SUGGEST_SHARE", Cluster, "0.2", "The share of a step spent on the network above which the advisor suggests sending less", ClusterRun),
        new("IDRAK_CLUSTER_SUGGEST", Cluster, "while someone listens", "Whether a run measures its first warm steps for the cluster advisor's suggestions (1 or 0)", ClusterRun),
        new("IDRAK_CLUSTER_SUGGEST_STEPS", Cluster, "3", "The warm steps the cluster advisor measures before it suggests (the first, cold step and steps that ran a tuning aside)", ClusterRun),
        new("IDRAK_CLUSTER_SUGGEST_MAX_STEPS", Cluster, "20", "The steps the cluster advisor measures at most, warm and cold, before it suggests from the warm ones it has", ClusterRun),
        new("IDRAK_CLUSTER_PROFILES_FILE", Cluster, "a file per link in the tuning cache's cluster folder", "The one file every calibrated link profile is kept in and read from (empty: none kept)", ClusterRun),
        new("IDRAK_CLUSTER_SEED", Cluster, "the topology file's", "The seed of a simulation's jitter and faults", ClusterRun),
        new("IDRAK_CLUSTER_MODE", Cluster, "in-process", "in-process or localhost: where a simulation's ranks run", ClusterRun),
        new("IDRAK_CLUSTER_THROTTLE", Cluster, "1", "1 or 0: localhost transfers are paced to the topology's links", ClusterRun),
        new("IDRAK_CLUSTER_FAILURES", Cluster, "the topology file's", "The failure model of a simulation (none, slow-worker, dropped-worker, link-loss, partition, late-join, mixed)", ClusterRun),
        new("IDRAK_CLUSTER_REPLAY_STEP", Cluster, "not set: the whole run", "The step a replay reruns", ClusterRun),
        new("IDRAK_CLUSTER_CLOCK", Cluster, "wall", "wall or simulated: the clock throughput figures use", ClusterRun),
        new("IDRAK_CLUSTER_CARVE_FROM", Cluster, "each topology entry's own device", "The device on this machine every fake device of a simulation is carved from (cuda:0, cpu), so a topology written for other machines runs here", ClusterRun),
        new("IDRAK_CLUSTER_EVENT_LOG", Cluster, "the run folder's (cluster sim), else kept in memory", "The file a simulation's event log (faults, each rank's clock per step, state changes, transfers) is written to", ClusterRun),
        new("IDRAK_CLUSTER_EVENT_LOG_FLUSH", Cluster, "1", "Steps between the event log's writes to its file while a simulation runs (0: at the end only)", ClusterRun),
        new("IDRAK_CLUSTER_RELEASE_DEVICES", Cluster, "1", "1 or 0: an in-process run gives its carved devices back when it ends (and a failed rank's at once: their separate backends disposed, the device's memory as before the run), or keeps them for the next run that carves alike", ClusterRun),
        new("IDRAK_CLUSTER_LOG_TRANSFERS", Cluster, "1", "1 or 0: a simulation's event log, and a run's log (transfers over real transports), record every transfer", ClusterRun),
        new("IDRAK_CLUSTER_FAULT_RATE", Cluster, "0.1", "The chance a simulated step draws a fault (the built-in failure models), from 0 to 1", ClusterRun),
        new("IDRAK_CLUSTER_SLOW_FACTOR", Cluster, "4", "How many times as long a slow worker's transfers take, 1 or more", ClusterRun),
        new("IDRAK_CLUSTER_FAULT_DURATION", Cluster, "0 (the rest of the run)", "Seconds of simulated time a slow worker, a lossy link or a partition lasts; a partition for the rest of the run, or the timeout or longer, times out", ClusterRun),
        new("IDRAK_CLUSTER_LOSS_SHARE", Cluster, "0.2", "The share of messages a lossy link loses on top of its profile's, from 0 to 1", ClusterRun),
        new("IDRAK_CLUSTER_LATE_STEPS", Cluster, "2", "How many steps late a late joiner connects", ClusterRun),
        new("IDRAK_CLUSTER_DEVICE", Cluster, "the rank's topology entry", "The device this rank runs on (cluster start sets it for each rank it starts)", ClusterRun),
        new("IDRAK_CLUSTER_RUN", Cluster, "derived from the coordinator", "A name the ranks of one run share, so two runs on one machine never meet (the launchers set a new one per run)", ClusterRun),
        new("IDRAK_CLUSTER_PARENT", Cluster, "not set", "The launcher's process id: a rank ends when its launcher is gone (the launchers set it)", ClusterRun),
        new("IDRAK_CLUSTER_RETRY_DELAY", Cluster, "1", "Seconds before the first retry at the rendezvous, doubled at each later one", ClusterRun),
        new("IDRAK_CLUSTER_SHM_BYTES", Cluster, "4 MiB", "The size of each shared-memory ring (one per pair of ranks and direction on a machine; B, KB, MB, GB)", ClusterRun),
        new("IDRAK_CLUSTER_SHM_FOLDER", Cluster, "the system's temporary folder", "The folder the shared-memory rings are mapped from", ClusterRun),
        new("IDRAK_CLUSTER_SHM_SPIN", Cluster, "one doorbell wake, measured", "Seconds a shared-memory reader or writer spins before it blocks on its doorbell", ClusterRun),
        new("IDRAK_CLUSTER_SHM_CHECK", Cluster, "1", "Seconds between an idle shared-memory reader's checks that its writers' processes still run", ClusterRun),
        new("IDRAK_CLUSTER_CONTROL", Cluster, "not set (the dashboard sets it for a localhost run it starts)", "The control file a launcher pauses, resumes and stops a run's processes through: rank 0 reads it as each step begins, reinforce's at each iteration (run, pause or stop; a one-process reinforce reads it too)", ClusterRun),
        new("IDRAK_CLUSTER_CONTROL_POLL", Cluster, "0.2", "Seconds between rank 0's reads of the control file while the run is paused", ClusterRun),
        new("IDRAK_CLUSTER_UI_PORT", Cluster, "0 (the system picks, printed)", "The port the cluster dashboard listens on when --port is not given", ClusterUi),
        new("IDRAK_CLUSTER_UI_HOST", Cluster, "127.0.0.1", "The address the cluster dashboard listens on; off this machine, requests need an API key (idrak server keys add, IDRAK_API_KEY)", ClusterUi),
        new("IDRAK_CLUSTER_UI_HISTORY", Cluster, "20000", "Records the dashboard keeps per run for a page that connects late", ClusterUi),
        new("IDRAK_CLUSTER_UI_POLL", Cluster, "0.5", "Seconds between the dashboard's reads of a followed run folder while a page listens", ClusterUi),
        new("IDRAK_CLUSTER_PROBE_BYTES", Cluster, "32 MiB (at most an eighth of the free memory)", "The bytes a link measurement copies (same-device, shared-memory, pcie)", ["cluster init", "cluster inspect", "cluster ui", "test"]),
        // Plan 27, R3: read by Idrak.Text's language-model policy (LanguageModelPolicyOptions) and on-policy distillation
        // (OnPolicyDistillationOptions); idrak reinforce (R5) carries them.
        new("IDRAK_RL_TURNS", Reinforcement, "auto", "How a multi-turn episode of a language model trains: auto (one sequence when its ids are prefix-stable, else a sequence per turn), episode or turn", OnPolicyRun),
        new("IDRAK_RL_BEHAVIOR", Reinforcement, "recompute", "Where a language-model policy's behaviour log-probabilities come from: recompute (the training forward, once per rollout batch) or sampler (as sampled)", OnPolicyRun),
        new("IDRAK_RL_TEACHER_WEIGHT", Reinforcement, "0 (idrak reinforce: 1 with a teacher)", "The weight of the on-policy distillation term beside a policy loss (0: none)", OnPolicyRun),
        new("IDRAK_RL_DIVERGENCE", Reinforcement, "reverse", "The on-policy distillation divergence: forward, reverse or jsd (TeacherDivergences)", OnPolicyRun),
        new("IDRAK_RL_WORKSPACES", Reinforcement, "the CPU threads, fewer when the free disk holds fewer than two copies of a task's workspace each", "The most coding episodes running tools, builds and tests at once (the coding environment's workspaces)", ReinforcementRun),
        new("IDRAK_RL_KEEP_WORKSPACES", Reinforcement, "false", "true: the coding environment keeps every episode's workspace (and the prepared copies) for inspection instead of deleting them", ReinforcementRun),
        new("IDRAK_SANDBOX", Sandbox, "process", "The sandbox the coding tools run commands in: process (a plain process: programs allowed, time, output and memory limits) or container (IDRAK_SANDBOX_PROGRAM, IDRAK_SANDBOX_IMAGE)", SandboxRun),
        new("IDRAK_SANDBOX_PROGRAM", Sandbox, "docker, else podman, found on the PATH", "The container sandbox's program (a path, or a name on the PATH)", SandboxRun),
        new("IDRAK_SANDBOX_IMAGE", Sandbox, "none: the container sandbox refuses", "The image the container sandbox runs every command in (it holds the programs the commands start)", SandboxRun),
        new("IDRAK_SANDBOX_NETWORK", Sandbox, "off", "The container sandbox's network: off (none), on (the program's default network), or a network's name", SandboxRun),
        new("IDRAK_RL_DISTILL_MIX", Reinforcement, "0", "λ of on-policy distillation: the share of a step's prompts trained on the data's answers instead of the student's samples, in [0, 1]", OnPolicyRun),
        new("IDRAK_RL_ENV", Reinforcement, "prompts", "The environment kind idrak reinforce trains in: prompts, coding, csharp, or one of numbers (bandit, cartpole, pendulum, mountain-car)", ReinforcementRun),
        new("IDRAK_RL_REWARD", Reinforcement, "the environment's (prompts: exact; coding: tests-passed)", "The reward expression of idrak reinforce's environment: a reward or metric name, or weighted terms such as exact:1,length:0.1", ReinforcementRun),
        new("IDRAK_RL_KV", Reinforcement, "auto (float32)", "The key/value cache format a language-model policy generates its replies with: auto or float32 (idrak reinforce's --kv)", ReinforcementRun),
        new("IDRAK_RL_MAX_NEW", Reinforcement, "256", "The longest reply a language-model policy samples, in tokens (idrak reinforce's --max-new)", ReinforcementRun),
        new("IDRAK_RL_TEACHER", Reinforcement, "none", "A teacher model for idrak reinforce: its distributions on the model's own replies, a term beside the reward (or alone with --algorithm distill)", ReinforcementRun),
        new("IDRAK_RL_TEACHER_DEVICE", Reinforcement, "the model's device", "The device idrak reinforce loads the teacher on (cpu, cuda:N, vulkan:N)", ReinforcementRun),
        new("IDRAK_CODING_LANGUAGES", Sandbox, "all", "The coding languages the coding tools and agent work with (programs, folders skipped, prompt lines): all, detected in the workspace, none, or names such as csharp,typescript", SandboxRun),
        new("IDRAK_OOM_POLICY", Memory, "split", "What a training step that runs out of memory does (OutOfMemoryPolicies): split (cut into twice as many parts after each failure, their gradients added up) or none (the failure is thrown)", OnDevice),
        new("IDRAK_FONT_MAPS", Fonts, "on", "0, off, false or no: the library's font maps are not matched against fonts read, so a legacy font is used as it is (--font-maps builtin=off)", FontCommands),
        new("IDRAK_FONT_MAP_SIDECARS", Fonts, "on", "0, off, false or no: a map beside a font (FONT.map.json) is not applied (--font-maps sidecars=off)", FontCommands),
        new("IDRAK_FONT_MAP_DIGITS", Fonts, "on", "0, off, false or no: Latin digits are not drawn into mapped fonts that lack them (--font-maps digits=off)", FontCommands),
        new("IDRAK_FONT_MAP_MARKS", Fonts, "on", "0, off, false or no: combining marks are not drawn into mapped fonts that lack them (--font-maps marks=off)", FontCommands),
        new("IDRAK_FONT_MAP_PAIRS", Fonts, "0.5", "The chance (0 to 1) a page drawn in a mapped font joins the font's letter pairs (drawn per page from its seed; 0 or off: never) (--font-maps pairs=0.3)", FontCommands),
        new("IDRAK_FONT_MAP_STYLE2", Fonts, "0.5", "The chance (0 to 1) a page drawn in a mapped font writes its second style of letter pairs (drawn per page from its seed; 0 or off: never; --font-maps style2=)", FontCommands),
        new("IDRAK_FONT_MAP_WORDS", Fonts, "0.5", "The chance (0 to 1) a page drawn in a mapped font writes the words the font draws whole as one glyph (drawn per page from its seed; 0 or off: never; --font-maps words=)", FontCommands),
        new("IDRAK_FONT_MAP_ALTERNATES", Fonts, "1", "The chance (0 to 1) a page drawn in a font with a hand's alternates (a made font's several fills of a glyph, its ALTS feature) picks among them, one per glyph from the page's seed (0 or off: never; --font-maps alternates=)", FontCommands),
        new("IDRAK_FONT_MAP_SHORT_MARKS", Fonts, "auto", "Which bases take a mapped font's lower marks drawn for short letters: auto (bases under the height the font's own lower marks clear), a share (0 to 1) of the tall letters' height, or 0 or off: never (--font-maps short-marks=off)", FontCommands),
        new("IDRAK_FONT_MAP_LETTERS", Fonts, "on", "0, off, false or no: letters mapped fonts lack are not composed from their own glyphs (--font-maps letters=off)", FontCommands),
        new("IDRAK_WOFF_MAX_BYTES", Fonts, "a quarter of the memory free when a WOFF font is read", "The most bytes the font inside a WOFF file may take once unpacked (bytes, or with k, m or g); a file whose tables claim more is refused before anything is inflated, naming the limit (Idrak.Imaging.Plugins' WoffFormat.MaxFontBytes)", FontCommands),
        new("IDRAK_WOFF_COMPRESSION", Fonts, "9", "The zlib level, 0 to 9, the woff font writer compresses each table at (0: every table stored); a table stays stored when compressing does not make it smaller (Idrak.Imaging.Plugins' WoffWriter.CompressionLevel)", DocumentCommands),
        new("IDRAK_FONT_CURVE_TOLERANCE", Fonts, "1", "How far a curve a font writer converts to another kind (cubic to quadratic) may stray from the original, in font units (FontWriteOptions.CurveTolerance)", DocumentCommands),
        new("IDRAK_DOCUMENT_MAX_OBJECTS", Documents, "one per KiB of the memory free when a document is opened", "The most objects a document file may hold; a file that claims more fails naming the limit (DocumentOptions.MaxObjects)", DocumentCommands),
        new("IDRAK_DOCUMENT_MAX_DEPTH", Documents, "64 (and no deeper than the reading thread's stack holds, checked at each level)", "The deepest nesting a document file may hold: containers within containers, content drawn within content (DocumentOptions.MaxDepth)", DocumentCommands),

        new("IDRAK_DOCUMENT_LAYOUT", Documents, "lines", "The layout that arranges a document page's text runs into lines and text: lines, content or tagged (the order a tagged file gives; DocumentOptions.Layout)", DocumentCommands),
        new("IDRAK_DOCUMENT_MAX_STREAM_BYTES", Documents, "a quarter of the memory free when a document is opened", "The most bytes one decoded part of a document file may take (bytes, or with k, m or g); a file that passes it fails naming the limit (DocumentOptions.MaxStreamBytes)", DocumentCommands),
        new("IDRAK_DOCUMENT_CACHE_BYTES", Documents, "an eighth of the memory free when a document is opened", "The most bytes a document keeps decoded for reuse (fonts and other shared parts; bytes, or with k, m or g; 0: nothing kept; DocumentOptions.CacheBytes)", DocumentCommands),
        new("IDRAK_DOCUMENT_IMAGE_ENCODING", Documents, "auto", "How a document writer stores page images: auto (JPEG for photographs and scans, exact for line art and few levels, measured per image), flate (exact) or jpeg (DocumentWriteOptions.ImageEncoding; data synth --pdf-images wins)", DocumentWriteCommands),
        new("IDRAK_DOCUMENT_JPEG_QUALITY", Documents, "90", "The quality of the JPEG images a document writer stores, 1 to 100 (DocumentWriteOptions.JpegQuality; data synth --quality wins)", DocumentWriteCommands),
        new("IDRAK_DOCUMENT_EMBED_FONTS", Documents, "subset", "How a document writer embeds fonts: subset (only the glyphs used) or whole (DocumentWriteOptions.EmbedFonts; data synth --pdf-fonts wins)", DocumentWriteCommands),
        new("IDRAK_DOCUMENT_SAVE_MODE", Documents, "incremental", "How an edited document is saved: incremental (the source's bytes kept, changes appended, earlier signatures stay valid) or rewrite (one clean file; DocumentWriteOptions.SaveMode)", DocumentCommands),
        new("IDRAK_DOCUMENT_DPI", Documents, "150", "The resolution a document page is drawn at, in dots per inch (DocumentDrawOptions.Dpi); data synth's pages are drawn at it, so a page's pixels at it give its size in a PDF (--dpi wins)", DocumentWriteCommands),
        new("IDRAK_DOCUMENT_BAND_PIXELS", Documents, "131072 (128 Ki)", "About how many pixels a band of a document page being drawn holds, 1 to 67108864: the page is drawn a band of rows at a time, the bands spread over the cores, each band in work about 40 bytes a pixel (DocumentDrawOptions.BandPixels, its rows within MinBandRows and MaxBandRows)", DocumentCommands),
        new("IDRAK_DOCUMENT_SHADING_STEPS", Documents, "1024", "The steps of the table a document page's axial and radial shadings are drawn through, read between them, 2 to 1048576: fewer are quicker to make and coarser (DocumentDrawOptions.ShadingSteps)", DocumentCommands),
        new("IDRAK_DOCUMENT_MAX_TILE_PIXELS", Documents, "1048576 (1 Mi)", "The most pixels the tile a document page's tiling pattern is drawn into may hold, 1 to 67108864: an upright tiling whose cell is larger, and any turned one, is drawn into a smaller tile and read back from it (DocumentDrawOptions.MaxTilePixels)", DocumentCommands),
        new("IDRAK_DOCUMENT_FILL_FLATNESS", Documents, "0.03125 (1/32)", "How far, in pixels (0.001 to 16), the lines a curve of a document page's fills, glyphs and clips is flattened into may stray from it (DocumentDrawOptions.FillFlatness)", DocumentCommands),
        new("IDRAK_DOCUMENT_STROKE_FLATNESS", Documents, "0.1", "How far, in pixels (0.001 to 16), the lines a stroked curve of a document page is flattened into, and a round join's, cap's or dot's polygon, may stray from the true curve (DocumentDrawOptions.StrokeFlatness)", DocumentCommands),
        new("IDRAK_DOCUMENT_FONTS", Documents, "none (text whose font is not embedded is left out and counted)", "A folder of fonts for document text whose font the file does not embed, matched by name and then by the characters they cover (DocumentDrawOptions.Fonts)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_ONLINE", Documents, "off", "on: a signature check may fetch revocation data the document lacks online; off, nothing is fetched (SignatureCheckOptions.Online)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_RSA_BITS", Documents, "2048", "The fewest bits an RSA key of a signer's path may have, 0 (any size) to 16384: a path with a shorter key fails a signature check's chain step, naming its size (SignatureCheckOptions.MinimumRsaKeyBits)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_CHAIN", Documents, "12", "The most certificates a signer's path may hold, its own and the trusted one's included, 1 to 64: a longer path fails a signature check's chain step (SignatureCheckOptions.MaxChainLength)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_POLICIES", Documents, "any", "The certificate policies a signer's path must be valid for, object identifiers separated by commas (RFC 5280's initial policy set; any: every policy); a path for none fails a signature check's chain step when an explicit policy is required (SignatureCheckOptions.InitialPolicies)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_EXPLICIT_POLICY", Documents, "off", "on: a signer's path must be valid for one of the initial policies, else a signature check's chain step fails (SignatureCheckOptions.RequireExplicitPolicy)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_INHIBIT_MAPPING", Documents, "off", "on: the policy mappings of a signer's path's CAs are refused, so a mapped policy leaves the path (SignatureCheckOptions.InhibitPolicyMapping)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_INHIBIT_ANY_POLICY", Documents, "off", "on: anyPolicy in a signer's path's certificates is not taken as every policy (SignatureCheckOptions.InhibitAnyPolicy)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_GRACE", Documents, "0", "How long past its next update a revocation list or an OCSP response is still fresh, seconds or a number with s, m, h or d (0 to 3650 days); stale data is fetched again online, else a signature check's revocation step says not checked (stale) (SignatureCheckOptions.FreshnessGrace)", DocumentCommands),
        new("IDRAK_DOCUMENT_SIGNATURE_NAME_CHECKS", Documents, "1048576", "The most name comparisons a signer's path's name constraints may ask for, 1 to 1073741824: a path asking for more fails a signature check's chain step (SignatureCheckOptions.MaxNameConstraintChecks)", DocumentCommands),
        new("IDRAK_CODE_FAMILIES", Code, "all", "The task families a code extraction runs (their names, separated by commas, or all)", CodeData),
        new("IDRAK_CODE_SKIPPED_FOLDERS", Code, ".git, .vs, .idea and the coding languages' build folders", "The folders a code extraction never reads (names separated by commas)", CodeData),
        new("IDRAK_CODE_MAX_FILE_BYTES", Code, "1048576", "The largest file a code extraction reads, in bytes (larger ones are often generated)", CodeData),
        new("IDRAK_CODE_DEDUPE", Code, "0.85", "The similarity in (0, 1] above which two rows of a code extraction are near duplicates (1: exact copies only)", CodeData),
        new("IDRAK_CODE_SEED", Code, "0", "The seed of a code extraction's split (the same seed gives the same split)", CodeData),
        new("IDRAK_CODE_SPLIT_BY", Code, "project", "What a code extraction's split groups by (splits are by group, never by random row)", CodeData),
        new("IDRAK_CODE_EVAL_FRACTION", Code, "0.1", "The share of groups a code extraction holds out for evaluation, in [0, 1)", CodeData),
        new("IDRAK_CODE_EVAL_GROUPS", Code, "none (the fraction)", "The groups a code extraction holds out for evaluation, by name (separated by commas)", CodeData),
        new("IDRAK_CODE_MAX_TASKS", Code, "no limit", "The most tasks a code extraction keeps (0: no limit)", CodeData),
        new("IDRAK_CODE_MAX_TIME", Code, "no limit", "The longest a code extraction runs, in seconds, before it writes what it has (0: no limit)", CodeData),
        new("IDRAK_CODE_FORMATS", Code, "JsonLines", "The formats a code extraction writes rows in (data format names, such as JsonLines,Parquet)", CodeData),
        new("IDRAK_CODE_CONCURRENCY", Code, "the CPU threads (ComputeResources)", "How many files or tasks a code extraction works on at once (0: the CPU threads)", CodeData),
        new("IDRAK_CODE_VERIFIER", Code, "coding", "The verifier that proves a code extraction's drafts (its name), or none to write them unproven", CodeData),
        new("IDRAK_CODE_MOVE_WAIT", Code, "5", "How long, in seconds, a code extraction tries again to move a task folder into its place while another process holds a file in it (a scanner; 0: one attempt)", CodeData),
        new("IDRAK_FLAC_VERIFY_MD5", Audio, "off", "1: a FLAC file's samples are checked against the MD5 its stream info holds (FlacOptions.VerifyMd5); off by default, as it costs more than the decode", OnDevice),
        new("IDRAK_TEMPLATE_MAX_STEPS", Sources, "10000000", "The most steps a chat template's render takes (each statement and expression is one); more stops it with an error naming the template (JinjaOptions.MaxSteps)", Models),
        new("IDRAK_TEMPLATE_MAX_OUTPUT", Sources, "67108864", "The most characters a chat template's render writes or builds in one string; more stops it with an error naming the template (JinjaOptions.MaxOutputChars)", Models),
        new("IDRAK_AGENT_COMMANDS", Sandbox, "the languages' build and test runners, then git", "The programs the coding tools' run_command may start, separated by commas (they replace the languages' defaults; name node, npx or ng here to allow them)", SandboxRun),
        new("IDRAK_AGENT_TOOLS_OFF", Sandbox, "none", "Coding tools left out, each on its own, separated by commas (list_files, read_file, search, edit_file, write_file, run_command); the agent's system prompt names only what the tools offered can do (CodingToolOptions.LeftOut)", SandboxRun),
        new("IDRAK_AGENT_REASONING_CALLS", Sandbox, "on", "0, false, off or no: complete tool calls a coding agent's reply writes inside its reasoning, in its template's own call format, are not read when the reply has no call outside it (AgentOptions.CallsInReasoning)", SandboxRun),
        new("IDRAK_AGENT_REPEAT_WINDOW", Sandbox, "8", "The recent replies a coding agent compares to find a repeating cycle of calls (periods up to half of it: the same calls as just before, build then test then build then test): a repeating reply is not run and the model is told; 2 compares the reply just before only, 0 none (AgentOptions.RepeatWindow)", SandboxRun),
        new("IDRAK_AGENT_REPEAT_NUDGES", Sandbox, "2", "Repeating replies in a row a coding agent answers with a note; one more ends the run as repeating (AgentOptions.RepeatNudges)", SandboxRun),
        new("IDRAK_AGENT_MAX_CALLS", Sandbox, "16", "The tool calls one coding agent reply may make; the rest are not run and the model is told (identical calls in a reply run once); 0 for no cap (AgentOptions.MaxCallsPerReply)", SandboxRun),
        new("IDRAK_AGENT_REPLY_SHARE", Sandbox, "0.25", "The share of the context window one coding agent reply may fill when no reply length is set; 0 for none (AgentOptions.ReplyShare)", SandboxRun),
        new("IDRAK_AGENT_CUT_NUDGES", Sandbox, "1", "Turns a coding agent gives a reply cut at its length limit with no call (to continue in a shorter reply or call a tool) before such a reply ends the run (AgentOptions.CutNudges)", SandboxRun),
        new("IDRAK_WRITE_POLICY", Sandbox, "allow (idrak agent: ask, unless --yes)", "The write policy the coding tools' write_file and edit_file ask first: allow or ask", SandboxRun),
        new("IDRAK_CSHARP_PACKAGES", Reinforcement, "the machine's NuGet folder", "The csharp environment's package folder every episode restores from (NUGET_PACKAGES for its commands; Idrak.Reinforcement.Plugins)", ReinforcementRun),
        new("IDRAK_CSHARP_PROTECT", Reinforcement, "Directory.Build.props/.targets, Directory.Packages.props, global.json, *Tests and *Test projects", "The csharp environment's protected files: globs (separated by commas) whose edits count as test edits", ReinforcementRun),
        new("PATH", Tests, "as the system sets it", "Where the coding tools and the tests look for programs", ["agent", "tools test", "test"]),
        new("PATHEXT", Tests, "as the system sets it", "Program extensions on Windows (the coding tools' program search)", ["agent", "tools test"]),
        new("PROCESSOR_IDENTIFIER", Devices, "as the system sets it", "The processor's name on Windows (device listings, tuning keys)", OnDevice),

        new("HTTPS_PROXY", DotNet, "none", "The proxy for https downloads (read by .NET's HTTP client; also https_proxy)", Network),
        new("HTTP_PROXY", DotNet, "none", "The proxy for http downloads (read by .NET's HTTP client)", Network),
        new("NO_PROXY", DotNet, "none", "Hosts reached without the proxy (read by .NET's HTTP client)", Network),
        new("DOTNET_GCHeapHardLimit", DotNet, "not set", "Caps the .NET heap reservation; needed on Android, whose address space is too small for the default", [Every]),
        new("DOTNET_CLI_TELEMETRY_OPTOUT", Child, "1", "Set for the commands the coding tools run (no telemetry prompt)", ChildCommands),
        new("DOTNET_NOLOGO", Child, "1", "Set for the commands the coding tools run (no logo)", ChildCommands),
        new("DOTNET_SKIP_FIRST_TIME_EXPERIENCE", Child, "1", "Set for the commands the coding tools run (no first-run text)", ChildCommands),
        new("CI", Child, "1", "Set for the commands the coding tools run (non-interactive tools)", ChildCommands),
        new("FORCE_COLOR", Child, "0", "Set for the commands the coding tools run (no colour)", ChildCommands),
        new("NG_CLI_ANALYTICS", Child, "false", "Set for the commands the coding tools run (no analytics prompt)", ChildCommands),
        new("npm_config_yes", Child, "true", "Set for the commands the coding tools run (no npm questions)", ChildCommands),
        new("npm_config_fund", Child, "false", "Set for the commands the coding tools run (no funding messages)", ChildCommands),
        new("npm_config_audit", Child, "false", "Set for the commands the coding tools run (no audit)", ChildCommands),
        new("NUGET_PACKAGES", Child, "the csharp environment's package folder", "Set for the csharp environment's commands when it has a package folder (IDRAK_CSHARP_PACKAGES)", ReinforcementRun),
        new("MSBUILDDISABLENODEREUSE", Child, "1", "Set for the csharp environment's commands unless node-reuse=true (build nodes end with their build)", ReinforcementRun),
        new("UseSharedCompilation", Child, "unset", "Set to false for the csharp environment's commands with build-server=false (each build compiles in its own process)", ReinforcementRun),
        new("DOTNET_EnableEventPipe", Child, "1", "Set for the run idrak trace --stacks traces: the .NET runtime's own tracing on from its start", ["trace"]),
        new("DOTNET_EventPipeOutputPath", Child, "the trace file", "Set for the run idrak trace --stacks traces: where the runtime writes its .nettrace", ["trace"]),
        new("DOTNET_EventPipeConfig", Child, "the sample profiler, GC and JIT events", "Set for the run idrak trace --stacks traces: the providers the runtime traces", ["trace"]),
        new("DOTNET_EventPipeOutputStreaming", Child, "1", "Set for the run idrak trace --stacks traces: the trace written as it comes, so a run stopped early keeps it", ["trace"]),
    ];

    /// <summary>What a listing shows for the variable's value: null when not set, "set" for a secret.</summary>
    public static string? Value(Variable variable) => Environment.GetEnvironmentVariable(variable.Name) is { Length: > 0 } value ? variable.Secret ? "set" : value : null;

    /// <summary>The variables that affect the command named <paramref name="command"/> (not those affecting every command).</summary>
    public static IEnumerable<Variable> For(string command) => All.Where(v => v.Commands.Contains(command) && !v.Commands.Contains(Every));

    /// <summary>
    /// The help section listing the variables that affect a command (the end of <c>idrak help COMMAND</c>); "" when none
    /// beyond those every command reads. Groups may call it for extra names too.
    /// </summary>
    public static string HelpSection(string command, params string[] extra)
    {
        // The extra names matched where they come in: the list walked for each, each variable's own name compared.
        var variables = For(command).Concat(extra.Select(n => All.FirstOrDefault(v => v.Name == n)).OfType<Variable>()).DistinctBy(v => v.Name).ToList();
        var text = new StringBuilder("\n").Append(Messages.T("Environment (idrak help env for all):")).Append('\n');
        if (variables.Count > 8)
        {
            // Long lists (the device and tuning variables) by group, names only.
            foreach (var group in variables.GroupBy(v => v.Group))
            {
                Names(text, group.Key, group.Select(v => v.Name));
            }
        }
        else
        {
            int width = variables.Count == 0 ? 0 : variables.Max(v => v.Name.Length);
            foreach (var v in variables)
            {
                Row(text, v.Name.PadRight(width), v.Meaning);
            }
        }

        Names(text, Messages.T("Every command"), All.Where(v => v.Commands.Contains(Every)).Select(v => v.Name));
        return text.ToString();
    }

    // "  NAME  meaning" wrapped at the help's width (118, as Names), continuation lines indented under the meaning.
    private static void Row(StringBuilder text, string name, string meaning)
    {
        const int Width = 118;
        string indent = new(' ', name.Length + 4);
        var line = new StringBuilder("  ").Append(name).Append("  ");
        int start = line.Length;
        foreach (string word in meaning.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            if (line.Length > start && line.Length + 1 + word.Length > Width)
            {
                text.Append(line).Append('\n');
                line.Clear().Append(indent).Append(word);
                start = line.Length - word.Length;
                continue;
            }

            line.Append(line.Length > start ? " " : "").Append(word);
        }

        text.Append(line).Append('\n');
    }

    // "  Label: A, B, C" wrapped at the help's width, continuation lines indented under the first name.
    private static void Names(StringBuilder text, string label, IEnumerable<string> names)
    {
        const int Width = 118;
        string indent = new(' ', label.Length + 4);
        var line = new StringBuilder("  ").Append(label).Append(": ");
        bool first = true;
        foreach (string name in names)
        {
            string piece = first ? name : ", " + name;
            if (!first && line.Length + piece.Length > Width)
            {
                text.Append(line.Append(',')).Append('\n');
                line.Clear().Append(indent).Append(name);
            }
            else
            {
                line.Append(piece);
            }

            first = false;
        }

        text.Append(line).Append('\n');
    }

    /// <summary>The whole reference without values (<c>idrak help env</c>): every variable by group, its default and meaning.</summary>
    public static string Reference()
    {
        var text = new StringBuilder();
        int width = All.Max(v => v.Name.Length);
        foreach (var group in All.GroupBy(v => v.Group))
        {
            text.Append('\n').Append(group.Key).Append(":\n");
            foreach (var v in group)
            {
                text.Append("  ").Append(v.Name.PadRight(width)).Append("  ").Append(v.Meaning).Append(" (default: ").Append(v.Default).Append(")\n");
            }
        }

        return text.Append("\nTokens and keys are shown as set or not set, never their values.\n").ToString();
    }
}
