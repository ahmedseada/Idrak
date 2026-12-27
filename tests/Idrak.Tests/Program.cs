// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

// Self-contained test runner (no test framework dependency). Runs on the CPU and every CUDA device;
//   IDRAK_DEVICES=cpu,cuda:0,vulkan:1 …   only these devices (… -- --list-devices shows them all, as a table)
//   dotnet run --project tests/Idrak.Tests                  run every test on every available device
//   dotnet run --project tests/Idrak.Tests -- --dump-ptx f  write the generated CUDA kernels to f
//   … -- --dump-spirv folder                                                     write the generated Vulkan kernels (.spv) and their contracts to folder
//   … -- --bench-cpu                                                             time the CPU decoding kernels (cached attention, sampling)
//   … -- --bench-vulkan [sections]                                               time every Vulkan device (or those IDRAK_DEVICES names): dispatches, copies, products, attention, decoders
//   … -- --bench-hip [launch|copies|fill]                                        time every HIP device (or those IDRAK_DEVICES names): GCN launch cost (code object load cold and warm, tiny and large fill_f32), copies, fill bandwidth; see BenchHip.cs
//   … -- --bench-text [text] [tokenizers] [trainers]                             time the text paths (default all): text: tokenizer, chat template, parsing, chunking, BM25 on the README; tokenizers: each fixture tokenizer's load, encodes and batches on the fixture corpus (IDRAK_BENCH_TEXT_CHARACTERS, _SECONDS, _LOADS, _WORKERS, _TOKENIZERS, _REFERENCE); trainers: bpe, unigram, wordpiece (IDRAK_BENCH_TEXT_TRAIN_FILES, _TRAIN_MB, _TRAIN_VOCAB, _WORKERS); see BenchText.cs
//   … -- --bench-fim                                                             time the editor's fill-in-the-middle pattern (a request per pause, each cancelled by the next): cold and warm, the prefill reused, cancel latency, memory over IDRAK_BENCH_FIM_REQUESTS (1000); a tiny random decoder per IDRAK_BENCH_FIM_FORMATS (qwen,mistral) or a real model (IDRAK_BENCH_FIM_MODEL); see FillInMiddleTests.cs
//   … -- --bench-preference                                                      time preference learning from episodes: pairs a second for each source (group, verdict; cold and warm, bytes a round) and preference rounds on a tiny random decoder or a real model (IDRAK_BENCH_PREFERENCE_MODEL): each round's update and rollout cold and warm, memory after each (IDRAK_BENCH_PREFERENCE_*); see PreferenceTests.cs
//   … -- --bench-window                                                          time windowed and soft-capped attention, kernels against the composed path (IDRAK_DEVICES, default every CUDA, Vulkan and HIP device)
//   … -- --bench-spans [spans|composed|fastest] [train]                          time a 4,096-token bidirectional attention pass: tiled, composed, the measured choice (default all); train: forward and backward (IDRAK_DEVICES, default the CPU)
//   … -- --bench-conv                                                            time convolutions (forward, both gradients) per path: host fallback, composed, implicit tiles, depthwise, the measured choice (IDRAK_DEVICES, default every CUDA, Vulkan and HIP device)
//   … -- --bench-vision                                                         time Gemma 3 4B's image encoder and projector (random weights, one 896 x 896 image; IDRAK_DEVICES, default the CPU)
//   … -- --bench-image                                                         time the CPU side of reading a page (decoders, every image transform, the preprocessor, the preview PNG): cold, warm, bytes, output hashes
//   … -- --bench-jpeg [cases]                                                    time the JPEG encoder (a grey page, colour images; inputs 8-bit and float): cold, warm, bytes allocated a call, file size and hash; cases: the SHA-256 of every case of the encoder's byte-identity test instead
//   … -- --bench-dispatch                                                        time a million tiny operations through the dispatcher and straight to the CPU's kernel
//   IDRAK_FILTER=retrieval dotnet run --project tests/Idrak.Tests   only tests whose name contains the text ("a|b": any of several)
//   … -- --list                                    the names of the tests IDRAK_FILTER keeps, one a line, in the order they run (nothing run)
//   IDRAK_TIMEOUT=60 …    a test still running after this many seconds (default 300) without progress (since its start or the last step it
//                         reported done: TestRunner.Progressed) is reported as HANG and the run stops
//   … -- --progress (IDRAK_TEST_PROGRESS=1)        the library's progress line on the error output: a bar, the share done, tests a second, the
//                                                   time left, passed and failed so far and the test running (in place on a terminal, a line a
//                                                   minute when redirected; IDRAK_PROGRESS picks the reporter)
//   … -- --failures-only (IDRAK_TEST_FAILURES_ONLY=1)  only the device headers, the FAIL, HANG and SKIP lines and the summary on the standard output
//                                                   (the tests' own lines dropped)
//   a test whose data is not here (Tests.Skip: the owner's references, written by a tool's run) is a SKIP line naming the run
//   that writes it, counted apart from passed and failed ("…, 2 skipped") and not written to the failures file
//   … -- --failures-file test-output/fails.txt (IDRAK_TEST_FAILURES_FILE)  the runner also writes those lines to the file as they
//                                                   happen (its folder made; test-output/ is where runs write, CLAUDE.md):
//                                                   … -- --progress --failures-only --failures-file test-output/fails.txt
//   IDRAK_TEST_MEMORY=1 …  after each test a line with the CPU tensors in use and how much more than at its start (a test that
//                                                   holds tensors past its scope leaves them counted in use for the tests after it),
//                                                   what the CPU pool keeps cached for reuse (freed storages, given back after its idle
//                                                   time, IDRAK_CPU_POOL_IDLE_MS),
//                                                   then the managed heap after a full compacting collection (its size and committed
//                                                   bytes), the process's private bytes and working set, and each GPU device of the run
//                                                   opened by then as its backend reports it (in use, cached): native memory is the
//                                                   private bytes the heap and the devices do not account for
//   IDRAK_TEST_REPOSITORY=folder (default: the checkout above this program)  where the tests read the repository's files (api/,
//                                                   plans/, src/); IDRAK_TEST_DATA=folder (default: its tests/Idrak.Tests/data) the test data.
//                                                   Where there is no repository, a test that needs it is a NOT RUN line ("not run here: needs the
//                                                   repository (what)"), counted apart ("…, 3 not run here") and written to the failures file
//   The groups any process can run (an app's too) are tests/Idrak.Tests.Library's, run by its TestRunner; this program adds
//   the groups that need the desktop (Idrak.Cli, ASP.NET Core, the native ONNX Runtime, a child process or an outside program).

using Idrak.Gpu.Cuda;
using Idrak.Tests.Runner;

// The device kinds the runner walks for IDRAK_DEVICES and --list-devices: the library's (cpu, cuda, vulkan, hip), then the
// test kinds (minimal, staging), reached by name only. Each name is found by comparing each kind's own name.
// The tests never write into the real cache's converted copies (a load whose weights are written as another type keeps
// one there): none kept, in this process and in the children it starts (IDRAK_CONVERTED_CACHE_MB=0), and a folder of the
// run's own where a test asks for them (GgufConvertedCopies sets its own); the measured weight plans likewise (WeightMixMeasured).
Environment.SetEnvironmentVariable("IDRAK_CONVERTED_CACHE_MB", "0");
Idrak.Abstraction.ComputeResources.ConvertedCacheBytes = 0;
Idrak.Models.ConvertedCopies.Folder = Path.Combine(Path.GetTempPath(), $"idrak-tests-converted-{Environment.ProcessId}");
Idrak.Models.WeightProbe.Folder = Path.Combine(Path.GetTempPath(), $"idrak-tests-weight-plans-{Environment.ProcessId}");   // and the measured weight plans

IDeviceKind[] kinds = [.. Idrak.Gpu.BuiltInDevices.All.Kinds, Tests.MinimalKind, DesktopTests.StagingKind];

if (args is ["--sandbox-child", var sandboxScenario])
{
    return DesktopTests.SandboxChild(sandboxScenario);                                  // a child of the interactive sandbox test (plan 1 of Craft, X part 6b)
}

// The idrak tool's servers (serve, ui, the cluster dashboard: ASP.NET Core), named its Program does, since the tests
// run its commands in this process (CommandLine.Run).
Idrak.Cli.Commands.Serve.CommandServers.Register(new Idrak.Cli.AspNetCoreServers());

// The tests never read this machine's calibrated link profiles (plan 23, C8: idrak cluster calibrate keeps them in the
// tuning cache, where every topology would pick them up): a file nobody writes, unless a run names one. Child processes inherit it.
if (Environment.GetEnvironmentVariable("IDRAK_CLUSTER_PROFILES_FILE") is null)
{
    Environment.SetEnvironmentVariable("IDRAK_CLUSTER_PROFILES_FILE", Path.Combine(Path.GetTempPath(), "idrak-tests-no-calibration", "profiles.txt"));
}

if (args is ["--cli-child", .. var cliArguments])
{
    return Idrak.Cli.CommandLine.Run(cliArguments, Console.Out, Console.Error);          // a child of trace --stacks' tests: the idrak tool's commands
}

if (args is ["--stacks-child", var stacksScenario])
{
    return DesktopTests.StacksChild(stacksScenario);                                     // a traced child of trace --stacks' tests: a run with a known answer
}

if (args is ["--cluster-child", var clusterScenario, .. var clusterArguments])
{
    return DesktopTests.ClusterChild(clusterScenario, clusterArguments);                   // a rank process of the cluster tests (plan 23, C5)
}

if (args is ["--list-devices"])
{
    return Tests.ListDevices(kinds);
}

if (args is ["--bench-cpu"])
{
    return Tests.BenchCpu();
}

if (args is ["--bench-vulkan", .. var benchSections])
{
    return Tests.BenchVulkan(benchSections);
}

if (args is ["--bench-hip", .. var hipSections])
{
    return DesktopTests.BenchHip(hipSections);
}

if (args is ["--bench-text", .. var textSections])
{
    return DesktopTests.BenchText(textSections);
}

if (args is ["--bench-fim"])
{
    return DesktopTests.BenchFillInMiddle();
}

if (args is ["--bench-preference"])
{
    return DesktopTests.BenchPreference();
}

if (args is ["--bench-window"])
{
    return Tests.BenchWindow();
}

if (args is ["--bench-spans", .. var spanPath])
{
    bool spanTraining = spanPath.Contains("train");
    string[] spanPaths = [.. spanPath.Where(a => a != "train")];
    return Tests.BenchSpans(spanPaths is [var chosenPath] ? chosenPath : "all", spanTraining);
}

if (args is ["--bench-conv"])
{
    return Tests.BenchConv();
}

if (args is ["--bench-vision"])
{
    return Tests.BenchVision();
}

if (args is ["--bench-image"])
{
    return Tests.BenchImage();
}

if (args is ["--bench-jpeg", .. var jpegArguments] && jpegArguments.Length <= 1)
{
    return Tests.BenchJpeg(jpegArguments.FirstOrDefault());
}

if (args is ["--bench-alloc"])
{
    return Tests.BenchAlloc();
}

if (args is ["--bench-dispatch"])
{
    return Tests.BenchDispatch();
}

if (args is ["--dump-ptx", var ptxPath])
{
    File.WriteAllText(ptxPath, PtxKernels.Source);
    for (int d = 8; d <= PtxKernels.SpanMaxDim; d += d < PtxKernels.FlashMaxDim ? 8 : 16)   // the span modules, one per padded head size
    {
        File.WriteAllText(Path.ChangeExtension(ptxPath, $".spans_f32_d{d}.ptx"), PtxKernels.SpanFloatModule(PtxKernels.PtxHeader.Written(), d).Source);
    }

    File.WriteAllText(Path.ChangeExtension(ptxPath, ".spans_bwd_wide.ptx"), PtxKernels.SpanBackwardWideModule(PtxKernels.PtxHeader.Written()).Source);
    Console.WriteLine($"Wrote {PtxKernels.Source.Length} characters of PTX to {ptxPath}");
    return 0;
}

if (args is ["--dump-spirv", var spirvFolder])
{
    return Tests.DumpSpirv(spirvFolder);
}

// IDRAK_FILTER: one text, or several separated by "|" (a test runs when its name contains any of them, ignoring case), so
// every group a change touches runs in one invocation.
var filters = TestRunner.ParseFilters(Environment.GetEnvironmentVariable("IDRAK_FILTER"));

// --list: the names of the tests the filter keeps, one a line, in the order they run (nothing is run).
if (args is ["--list"])
{
    foreach (string name in TestRunner.List(DesktopTests.All, filters))
    {
        Console.WriteLine(name);
    }

    return 0;
}

// What the run is on, so a pasted result says where it passed (each CUDA device's line adds its compute capability and driver).
string runHeader = $"Idrak tests: {System.Runtime.InteropServices.RuntimeInformation.OSDescription} "
                   + $"({System.Runtime.InteropServices.RuntimeInformation.OSArchitecture}), {System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription}";

// Every listed device of the kinds (the CPU, each CUDA device, each Vulkan device CUDA does not drive, each HIP device), unless
// IDRAK_DEVICES names its own: each name found by walking the kinds, comparing each kind's own name.
List<Device>? devices = Environment.GetEnvironmentVariable("IDRAK_DEVICES") is { Length: > 0 } chosen
    ? [.. chosen.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(name => Tests.DeviceNamed(name, kinds)).Distinct()]
    : null;

// --progress and --failures-only (or their variables): the runner's lines go to the standard output as it was; the tests'
// own lines go through a writer that takes the progress line off the screen first, or nowhere when only failures show.
bool progress = args.Contains("--progress") || Tests.RunnerFlag("IDRAK_TEST_PROGRESS");
bool failuresOnly = args.Contains("--failures-only") || Tests.RunnerFlag("IDRAK_TEST_FAILURES_ONLY");

// --verbose and --profile, as the CLI's: the library's work as it happens (kernel choices measured, host fallbacks, graph
// recordings that failed, prompt passes, decoding) and one profile report per test (IDRAK_PROFILE_PROBES and the other
// IDRAK_PROFILE_* settings apply), both written as the runner's own lines after a "test:" line naming the test, so they
// reach the failures file beside its result. Flags only: IDRAK_VERBOSE and IDRAK_PROFILE would also turn on the CLI
// commands the tests run, whose output they check.
bool verbose = args.Contains("--verbose");
var profileOptions = args.Contains("--profile") ? ProfileOptions.FromEnvironment() : null;

// --failures-file PATH (IDRAK_TEST_FAILURES_FILE): the header, the device headers, the failures and the summary written by
// the runner itself as they happen, so the console keeps the progress line and the lines in order (a pipe to another
// program prints them late, onto the progress line).
string? failuresPath = Array.IndexOf(args, "--failures-file") is var at and >= 0
    ? (at + 1 < args.Length ? args[at + 1] : throw new InvalidOperationException("--failures-file needs a path."))
    : Environment.GetEnvironmentVariable("IDRAK_TEST_FAILURES_FILE") is { Length: > 0 } named ? named : null;

// The progress line on the error output (its writer is the lock both share). Only a line drawn in place is taken off the
// screen for the tests' own lines; a redirected one ("plain") is a line of its own at its interval, so other output goes
// around it as it is.
var screen = Console.Error;
var bar = progress ? ProgressReporters.Start(Tests.ProgressLabel(0, 0)) : null;                     // the runner sets its total
var inPlace = bar is not null && ProgressReporters.Choose() == ProgressReporters.ConsoleReporter ? bar : null;
var summary = TestRunner.Run(DesktopTests.All, new TestRunOptions
{
    Filters = filters,
    Devices = devices,
    TimeoutSeconds = int.TryParse(Environment.GetEnvironmentVariable("IDRAK_TIMEOUT"), out int t) ? t : 300,
    RepositoryRoot = Environment.GetEnvironmentVariable("IDRAK_TEST_REPOSITORY") is { Length: > 0 } repository ? repository : null,
    DataFolder = Environment.GetEnvironmentVariable("IDRAK_TEST_DATA") is { Length: > 0 } data ? data : null,
    Output = Console.Out,
    OutputLock = screen,
    FailuresOnly = failuresOnly,
    FailuresFile = failuresPath,
    Progress = bar,
    TestOutput = inPlace is null ? null : new Tests.ProgressAwareWriter(Console.Out, screen, inPlace),
    Header = runHeader,
    FullErrors = Environment.GetEnvironmentVariable("IDRAK_TRACE") == "1",
    MemoryReport = Environment.GetEnvironmentVariable("IDRAK_TEST_MEMORY") is "1",
    Verbose = verbose ? lines => new Idrak.Cli.Shared.VerboseLines(lines) : null,
    Profile = profileOptions,
    Hung = _ => Environment.Exit(3),
});
return summary.ExitCode;

internal abstract partial class DesktopTests : Tests
{
    public static new (string Name, Action<Device> Run)[] All => [.. Basic, .. Advanced, .. TensorOpsGroup, .. DeviceStateGroup, .. HostileInputGroup, .. AutogradStateGroup, .. BackendDisposeGroup, .. Decoding, .. Generation, .. SpeculativeGroup, .. CacheGrowthGroup, .. Simplified, .. Callbacks, .. AspNetCore, .. Retrieval, .. Onnx, .. Decoder, .. Pretrained, .. ChatTemplates, .. FineTuning, .. TuningMetricsGroup, .. CodingToolsGroup, .. AgentLoopGroup, .. DatasetsGroup, .. GgufGroup, .. TypeGroup, .. NamingGroup, .. StreamingText, .. OffloadingGroup, .. TuningGroup, .. CpuTuningGroup, .. LaneBitsGroup, .. TypedOperandGroup, .. StoredLayerGroup, .. AppHostingGroup, .. AbstractionGroup, .. OperationGroup, .. DeviceContractGroup, .. TrainingContractGroup, .. DomainContractGroup, .. LayerContractGroup, .. ConformanceKitGroup, .. DatasetPluginGroup, .. MinimalBackendGroup, .. KeyValuePluginGroup, .. KeyValueStoredGroup, .. OutsidePluginGroup, .. VulkanGroup, .. VulkanRuntimeGroup, .. SpirvGroup, .. VulkanCnnGroup, .. VulkanPromptGroup, .. VulkanMatrixGroup, .. VulkanTrainingGroup, .. VulkanLimitsGroup, .. VulkanDescribedGroup, .. VulkanPlacementGroup, .. VulkanPromptPairGroup, .. VulkanReductionGroup, .. VulkanGraphGroup, .. VulkanOperandGroup, .. HipGroup, .. HipBenchGroup, .. GcnGroup, .. GcnInterpreterGroup, .. GcnPointwiseGroup, .. GcnRowsGroup, .. GcnProductsGroup, .. GcnAttentionGroup, .. GcnDecodingGroup, .. GcnTrainingGroup, .. GcnConvolutionGroup, .. GcnRoutingGroup, .. GcnLinearGroup, .. GcnDescribedGroup, .. HipProductChoiceGroup, .. CudaPromptPairGroup, .. CudaLinearAttentionGroup, .. CudaWideTiledGroup, .. CudaStagingGroup, .. HipTuningGroup, .. GcnStoredOperandGroup, .. GcnPluginGroup, .. ModelFamilyGroup, .. MixtureOfExpertsGroup, .. MoePlacementGroup, .. CliRunGroup, .. CliDeveloperGroup, .. TraceStacksGroup, .. CliServeGroup, .. CliModelsGroup, .. CliDesignGroup, .. CliMeasureGroup, .. CliRetrievalGroup, .. CliTrainDataGroup, .. CliHealthGroup, .. CliPolishGroup, .. DataLoaderGroup, .. ImageDecodingGroup, .. WindowKernelGroup, .. SpanAttentionGroup, .. DistillationGroup, .. CliArabicGroup, .. CliRedactGroup, .. VisionGroup, .. ToolContractGroup, .. McpHostGroup, .. ChatPartGroup, .. VisionEncoderGroup, .. CliImageGroup, .. ImagePrefillGroup, .. VisionTuningReferenceGroup, .. VisionContractGroup, .. QwenVisionGroup, .. VisionFamilyLoadGroup, .. PanAndScanGroup, .. ImageTransformGroup, .. FontGroup, .. FontWriteGroup, .. FontWoffGroup, .. ShapingGroup, .. PageGroup, .. ShapeGroup, .. GlyphPoseGroup, .. OutlineTracerGroup, .. GlyphSourceGroup, .. MadeFontGroup, .. FontMakerGroup, .. ComposedPageGroup, .. ScanGroup, .. ScanPipelineGroup, .. DocumentContractGroup, .. DocumentLayoutGroup, .. DocumentPdfFileGroup, .. DocumentPdfEncryptionGroup, .. DocumentPdfTextGroup, .. DocumentPdfImagesGroup, .. DocumentPdfWriteGroup, .. DocumentPdfEditGroup, .. DocumentPdfVectorGroup, .. DocumentDrawerGroup, .. DocumentPdfSignaturesGroup, .. DocumentPdfFormsGroup, .. DocumentPdfAnnotationsGroup, .. DocumentRealGroup, .. DocumentWorkloadGroup, .. DocumentBenchGroup, .. SyntheticDataGroup, .. SyntheticPdfGroup, .. RandomTextGroup, .. TokenizerTrainingGroup, .. TokenizerGroup, .. TokenizerReaderGroup, .. TokenizerPipelineGroup, .. TokenizerWordPieceGroup, .. TokenizerUnigramGroup, .. TokenizerGgufGroup, .. TokenizerEncodingGroup, .. UnicodeNormalizationGroup, .. BidiConformanceGroup, .. DataCodeContractsGroup, .. DataCodeGroup, .. TrainerRecoveryGroup, .. OffloadTelemetryGroup, .. WeightPlacementGroup, .. TensorLayoutGroup, .. TensorViewGroup, .. HiddenBoxingGroup, .. PretrainGroup, .. CliPretrainGroup, .. PretrainVisionGroup, .. VlmScratchGroup, .. DistillVisionGroup, .. VisionTuningContractGroup, .. VisionTuningPhase6Group, .. VisionSequenceGroup, .. RecurrentGroup, .. LinearAttentionGroup, .. LinearMixerGroup, .. QwenHybridGroup, .. VisionDetectionGroup, .. VisionAugmentationGroup, .. VisionLayersGroup, .. ImageFamilyGroup, .. VisionKernelsGroup, .. CliVisionGroup, .. StructuredAnswerGroup, .. ConversationTuningGroup, .. FillInMiddleGroup, .. ProfilerGroup, .. AudioCodecGroup, .. AudioFlacGroup, .. AudioMp3Group, .. AudioMp3EncodeGroup, .. AudioFeatureGroup, .. AudioTtsGroup, .. AudioChatGroup, .. AudioAsrGroup, .. AudioVoiceGroup, .. AudioSpeakersGroup, .. PyTorchCheckpointGroup, .. AudioTrainGroup, .. AudioCleaningGroup, .. AudioSeq2SeqGroup, .. AudioLanguageGroup, .. AudioLanguageFamilyGroup, .. AudioTtsTrainGroup, .. AudioCliGroup, .. AudioCliTrainGroup, .. AudioVoiceTrainGroup, .. AudioWhisperTrainGroup, .. AudioLiveGroup, .. AudioPlaybackGroup, .. AudioProcessingGroup, .. AudioFilterGroup, .. AudioDynamicsGroup, .. AudioRepairGroup, .. AudioProcessingCliGroup, .. AudioRnNoiseGroup, .. LayerLibraryGroup, .. ClusterGroup, .. ClusterSimGroup, .. ClusterTrainingGroup, .. ClusterTopologyGroup, .. ClusterOverlapGroup, .. ClusterTransportGroup, .. ClusterShardingGroup, .. ClusterPipelineGroup, .. ClusterCliGroup, .. ClusterDashboardGroup, .. ClusterMemoryGroup, .. ClusterStopGroup, .. ClusterControlGroup, .. ClusterAdvisorGroup, .. ClusterTuningGroup, .. EngineGroup, .. GenericComponentGroup, .. BertGroup, .. GenericVisionComponentGroup, .. T5Group, .. VisionPluginGroup, .. GemmaGroup, .. PreferenceGroup, .. ReinforcementContractGroup, .. ReinforcementTextGroup, .. ReinforcementClusterGroup, .. DistillationClusterGroup, .. ReinforcementGroup, .. CodingPluginGroup, .. CodingLanguageGroup, .. CSharpCodingGroup, .. CliReinforceGroup, .. ClassicControlGroup, .. OffPolicyGroup, .. PolicyNetworkGroup, .. CliReinforceNumericGroup, .. TestRunnerGroup, .. DesktopRunnerGroup];
}
