// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;

// The HIP backend (the graphics driver's runtime on Windows, ROCm's on Linux; no part of the HIP SDK): found at run time
// or absent without harm, its devices named hip:N, its block size from the reported limits, its kernels (Idrak's own GCN
// code, plan 35) kept on disk per architecture and driver. Most tests here run anywhere (no runtime needed); the last
// runs on HIP devices, which a plain run includes when present.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] HipGroup =
    [
        ("hip runtime: library names per system; the system's search (the driver's runtime) first, ROCm's folders on Linux only, no SDK's folder anywhere; a missing runtime gives a reason and no exception", HipMissingRuntime),
        ("hip devices: named hip:N, parsed like the others, listed in --list-devices (with the reason when there are none)", HipDeviceNames),
        ("hip limits: the block size and the limits' plausibility come from what the device reports", HipBlockSize),
        ("hip architecture: the target string is read from the device properties by content; runtime versions read as major.minor.patch", HipArchitecture),
        ("hip kernel cache: the key changes with every input (a kernel set's with any kernel's text, the target, the device, the format and the versions); a stored code object comes back; IDRAK_HIP_KERNEL_CACHE moves or disables it", HipKernelCacheKeys),
        ("hip kernel cache: the kernels a load writes (HipBackend.LoadGcn of a source: a stored type's described lanes, gains, fused tiles and operands) are kept one code object a kernel keyed by its GCN text (HipKernelCache.ForWritten: the folder's written/): q4_k's and q8_0's kernels of a load for gfx90c and gfx1100 come back byte for byte as assembled, their metadata read back as assembled (HipBackend.KeptLayout), far faster than assembling them; the interpreter gives the same bits from the kept object; a changed file is refused and deleted, an object of another kernel or of two gives no layout; past its limit the least recently written files go", HipWrittenKernelCache),
        ("hip kernels: GcnKernels.All (fill_f32, the element-wise, row, product, attention, shape, decoding, training, convolution, CTC, recurrent, parity and routing kernels) assembles into one code object for gfx900, gfx906, gfx908 and gfx90c (formats 5 and 4), whose metadata, read back by the library, declares every kernel once with the arguments, kernel argument bytes and block it was written with; malformed objects are refused", HipKernelSet),
        ("hip kernels: every kernel an operation launches is a reference resolved once to its index in GcnKernels.All (the set's slot an operation reads), each naming its kernel there, the computed ones (the gate/up pairs, the samplers, the tiled attention) too; a name GcnKernels.All does not hold fails as not registered", HipKernelRefs),
        ("hip kernel layouts: the load's check (HipBackend.Layouts) passes every kernel of GcnKernels.All for gfx906, gfx90c, gfx1010, gfx1030, gfx1100, ISA 11.5's gfx1150 to gfx1153 and ISA 12's gfx1200 and gfx1201 (formats 5 and 4) within IDRAK_HIP_ARGUMENT_BYTES's default and a block of 1,024; a lower bound, a smaller block or a kernel missing from the metadata leaves out only those kernels, each named with its reason; a kernel the set does not hold refuses the object; IDRAK_HIP_ARGUMENT_BYTES reads a whole number of bytes", HipKernelLayouts),
        ("hip kernels: IDRAK_HIP_KERNELS=0 turns the kernels off with that reason; a target Idrak does not read or no family handles gives a reason naming it; every kernel has its profile cost; IDRAK_HIP_ATTENTION_SPLIT and attention's splits; the element-wise grid's blocks per compute unit come from IDRAK_HIP_POINTWISE_BLOCKS; IDRAK_HIP_FINISH chooses the last block's finish or a second launch; IDRAK_HIP_ATTENTION_ROWS and the device's LDS the tiled attention's rows a block", HipKernelSettings),
        ("hip measured choices: HIP's choice files under the cache folder's tuning/hip/ (CUDA's in tuning/cuda/); IDRAK_TUNING_CACHE=0 keeps none", HipMeasuredChoicesWithoutDevice),
        ("hip telemetry: KernelsLoaded (a device's kernel set, from the cache or assembled, its time, kernels and bytes) reaches the hooks at the Devices level, the console logger's line and the JSON lines' kernels_loaded", HipKernelsLoadedEvent),
        ("hip: no vendor ids or card names in the code of src/Idrak.Gpu/Hip, and GPU targets (gfx names) only in its instruction-set tables, GcnTargets*.cs (comments may name them)", HipNoVendorNames),
        ("hip profiler and telemetry: HipBackend times its kernels (IKernelProfiler) as CUDA does; a runtime without the event functions times nothing and says why; on HIP devices fill_f32's launches are timed under its name or a label with its floating-point operations, a refused code object reaches the telemetry, and a host fallback carries why the kernels are unavailable", HipProfilerAndTelemetry),
        ("hip device: memory, uploads, downloads, copies and fills on the device, and every operation matches the CPU: the row, element-wise, attention, shape and product operations (float32, few-row) and the decoding ones (attention over rows and packed sequences, penalties, rotary embeddings, the element-wise operations with parameters, the float32 products of one input, the norm and rotation of queries and keys and of the attention heads into a cache with NormRopeHeads true, the sampler's three paths with the CPU's tokens), the training ones, and the convolutions (composed and depthwise), pooling, resampling, CTC and recurrent steps on the GCN kernels (kernels loaded: none of them through the host fallback; on HIP devices)", HipDeviceMatchesCpu),
        ("hip device: offload: with ComputeResources.OffloadToHostMemory on and the device at its limit (ComputeResources.GpuMemoryLimit), new storages go to pinned system memory the device reads and writes in place: uploads, downloads, copies, fills, element-wise, row and product kernels over them give the CPU's values; the completion counters and the grid barrier never go there (device memory, or a failure naming them); IDRAK_HIP_HIDE's offload keeps the hard cap (an allocation past the limit fails); on HIP devices", HipOffloadSpills),
        ("hip device: offload moves (IMemoryOffload, HipBackend.Moves.cs): a storage moved to pinned system memory and back keeps its values and kernels read it in place there; one moved with keep stays at a Rebalance; after an allocation spilled past the limit, a cold storage (optimizer state) moves out first at the next Rebalance, its values kept; device-only storages never move; on HIP devices", HipOffloadMoves),
        ("hip device: offloaded blocks' kinds (HipBackend.HostMemory.cs): the kind chosen at the first new block (measured, or read from the device's tuning; IDRAK_HIP_HOST_MEMORY overrides), every later block of it; a storage in a coherent and in a non-coherent block keeps its values out and back, and kernels read, reduce and write it in place there", HipHostBlockKindsOnDevice),
        ("hip device: offload staging (HipBackend.Staging.cs): offloaded storages staged get device copies a kernel reads, still offloaded, and go back to their pinned blocks when the token is disposed, the copies given back; prefetched ones are staged from the background copies; a prefetch never staged is dropped at the next Rebalance; IDRAK_HIP_HIDE's stage stages nothing; a storage released while staged gives both blocks back; on HIP devices", HipOffloadStaging),
        ("hip device: offload lookup tables (HipBackend.LookupTables.cs): an allocation past the limit with a marked lookup table on the device places the table in pinned system memory for good, its values kept, and then fits in device memory; a placed table never comes back on its own and is never staged; PlaceOnHost places one at once; on HIP devices", HipLookupTables),
        ("hip device: every address read inside an operation or a move (HipBackend.CheckAddressReads, the move guard offloading turns on) while the device test, the offload test, the moves, the staging and the lookup tables run; on HIP devices", HipAddressReads),
        ("hip device: parity with CUDA (plan 35): UploadRange, the pinned host staging (at a slot's start and anywhere in it), the token cross-entropy rows, the convolution's composed path and both implicit products (these two the same bits), the measured attention path kept; none of it through the host fallback (on HIP devices)", HipDeviceParity),
        ("hip decoding splits: decoding's split count over a float32 and a float16 cache measured once a shape on the device among HIP's counts (TuneOp.DecodeSplits), then read without measuring; every count forced (HipBackend.DecodeSplits) and the measured one within float32 arithmetic of the float64 reference; on HIP devices", HipDecodeSplitsMeasured),
        ("hip attention lanes: a prompt's lane (the tiled kernel at 2, 4 or 8 rows a block against the decoding kernel, with and without the log-sum-exp; over a float16 cache attention_tiled_r2/r4/r8_h and, for heads up to 128, attention_tiled_r2/r4/r8_hs against attention_decode_h, the split-rows form forced the _h form's bits, none with IDRAK_HIP_HIDE's attention.tiled.h, no split-rows lane with attention.tiled.hs) and the split over a table of ranges measured once a shape on the device (TuneOp.AttentionPath 200, TuneOp.DecodeSplits over tables), then read without measuring; every lane and count forced and the measured ones within float32 arithmetic of the float64 reference; on HIP devices", HipAttentionLanesMeasured),
        ("hip graphs: the block a recorded launch keeps its arguments in holds hipModuleLaunchKernel's extra array (its markers, the arguments' address and size) and the arguments as given; IDRAK_HIP_GRAPHS turns recording off", HipGraphArgumentsBlock),
        ("hip graphs: a step of kernels recorded and replayed gives the direct step's bits (twice); a decoding step's replays give its tokens and its logits within float32 arithmetic; a step that reads device memory on the host is not recorded (the reason named) and gives its memory back, as a destroyed graph does; IDRAK_HIP_GRAPHS=0 records none; on HIP devices", HipGraphRecording),
        ("hip graphs: the stream gate (one a device, as CUDA's): while one thread records, another thread's work and a second recording wait; the recording thread's own work passes; the recording's end lets them go on", HipStreamGateLogic),
        ("hip graphs: a second thread decodes on the same HIP device while the first records and replays its decoding steps; both give their direct tokens (three rounds); on HIP devices", HipGraphTwoThreads),
        ("hip graphs: the stream gate's host copy lock lets one copy between device and pageable host memory through at a time (three threads' copies never overlap), and a replay holds the stream to itself: it waits for another thread's work and holds theirs off, under a read hold where its own thread reads already", HipStreamGateHolds),
        ("hip capabilities: HIP's own, not the CPU's: no strided inputs (no view made on HIP), the few-row products' rows its gemv kernels take, the attention head sizes its kernels take on the LDS the device reports (none where a block has too little); on HIP devices a permutation, a slice and a broadcast copied on the device, equal to the CPU's", HipCapabilities),
    ];

    // HIP's choice files without a device: the cache folder they are kept in.
    internal static void HipMeasuredChoicesWithoutDevice(Device device)
    {
        _ = device;
        string folder = Directory.CreateTempSubdirectory("idrak-hip-tuning-").FullName;
        try
        {
            Check(TuningCache.Folder(name => name == "IDRAK_CACHE" ? folder : null, "hip") == Path.Combine(folder, "tuning", "hip")
                  && TuningCache.Folder(name => name == "IDRAK_CACHE" ? folder : null) == Path.Combine(folder, "tuning", "cuda")
                  && TuningCache.Folder(name => name == "IDRAK_TUNING_CACHE" ? "0" : null, "hip") is null,
                "HIP's choice files under the cache folder's tuning/hip/ (CUDA's stay in tuning/cuda/); IDRAK_TUNING_CACHE=0 keeps none");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void HipMissingRuntime(Device device)
    {
        _ = device;
        Check(HipRuntime.CandidateNames("linux").Contains("libamdhip64.so") && HipRuntime.CandidateNames("linux").Contains("libamdhip64.so.6"),
            "Linux: ROCm's runtime names");
        Check(HipRuntime.CandidateNames("windows").Contains("amdhip64_6.dll") && HipRuntime.CandidateNames("windows").Contains("amdhip64.dll"),
            "Windows: the graphics driver's runtime names");
        Check(HipRuntime.CandidateNames("macos").Length == 0, "no names elsewhere");
        Check(!HipRuntime.SearchFolders("windows", v => v is "HIP_PATH" or "ROCM_PATH" ? @"C:\HIP" : null).Any(),
            "Windows: only the system's search (the driver's runtime), never an SDK's folder");
        Check(HipRuntime.SearchFolders("linux", _ => null).SequenceEqual(["/opt/rocm/lib"]), "Linux: ROCm's default folder");
        Check(HipRuntime.SearchFolders("linux", v => v == "ROCM_PATH" ? "/r" : null).SequenceEqual([Path.Combine("/r", "lib"), "/opt/rocm/lib"]),
            "Linux: ROCM_PATH's lib folder first");

        // A runtime that is not there: no handle, no exception, a reason naming what was looked for.
        bool opened = HipRuntime.TryOpen(["libidrak-no-such-hip-runtime.so"], [Path.GetTempPath()], out var handle, out string reason, out string from);
        Check(!opened && handle == IntPtr.Zero && from.Length == 0 && reason.Contains("libidrak-no-such-hip-runtime.so", StringComparison.Ordinal), $"missing library: {reason}");

        // A library found opens and says from where (the system's search first, then the install's folders).
        string folder = System.Runtime.InteropServices.RuntimeEnvironment.GetRuntimeDirectory();
        string file = OperatingSystem.IsWindows() ? "clrjit.dll" : OperatingSystem.IsMacOS() ? "libclrjit.dylib" : "libclrjit.so";
        bool found = HipRuntime.TryOpen([file], [folder], out var both, out _, out string where);
        Check(found && where.EndsWith(file, StringComparison.Ordinal), $"opened from: {where}");
        if (found)
        {
            System.Runtime.InteropServices.NativeLibrary.Free(both);
        }
    }

    // Device limits as a runtime might report them (no card in mind: the values vary independently).
    internal static HipDeviceLimits HipLimits(int warp, int threads, int shared, int gridX = int.MaxValue) => new()
    {
        Name = "test device",
        Architecture = "",
        TotalMemory = 1L << 30,
        ComputeUnits = 8,
        WarpSize = warp,
        MaxThreadsPerBlock = threads,
        MaxBlockDimX = threads,
        MaxGridDimX = gridX,
        MaxGridDimY = 65535,
        SharedMemoryPerBlock = shared,
        L2CacheBytes = 0,
        MemoryBusWidth = 0,
        Major = 0,
        Minor = 0,
        Integrated = false,
        PciAddress = "",
    };

    internal static void HipDeviceNames(Device device)
    {
        _ = device;
        var kind = HipDevices.Kind;
        var all = Idrak.Gpu.BuiltInDevices.All.Kinds;
        int count = kind.Devices.Count;
        Check(kind.Name == "hip" && kind.Display == "HIP" && kind.Type == DeviceType.Hip && count == HipBackend.DeviceCount && all.Contains(kind), "the HIP kind, walked with the built-in kinds");
        Check(count > 0 ? kind.UnavailableReason is null : kind.UnavailableReason is { Length: > 0 }, $"none found: {kind.UnavailableReason}");
        for (int i = 0; i < count; i++)
        {
            var hip = DeviceNamed($"hip:{i}", all);
            Check(hip.Type == DeviceType.Hip && hip.Kind == "hip" && hip.Ordinal == i && hip.ToString() == $"hip:{i}" && hip.IsGpu, $"hip:{i}");
            Check(DeviceNamed($"HIP:{i}", all) == hip && hip.Found.Listed && ReferenceEquals(kind.Devices[i], hip), $"hip:{i} is case-insensitive and listed (tested in plain runs)");
        }

        try
        {
            DeviceNamed($"hip:{count}", all);
            Check(false, $"hip:{count} does not exist");
        }
        catch (InvalidOperationException e)
        {
            Check(count == 0 ? e.Message.StartsWith($"HIP is not available: {kind.UnavailableReason}", StringComparison.Ordinal)
                    : e.Message.Contains($"HIP device {count} does not exist", StringComparison.Ordinal),
                $"hip:{count} refused naming why: {e.Message}");
            Console.WriteLine($"    hip:{count}: {e.Message}");
        }

        // The device listing (DeviceListing, as --list-devices prints it) has a HIP row: each device, or why there is none.
        var saved = Console.Out;
        var text = new StringWriter();
        Console.SetOut(text);
        try
        {
            ListDevices(all);
        }
        finally
        {
            Console.SetOut(saved);
        }

        string listing = text.ToString();
        Check(count == 0 ? listing.Contains("| hip:-", StringComparison.Ordinal) && listing.Contains("none found:", StringComparison.Ordinal)
                : listing.Contains("| hip:0", StringComparison.Ordinal),
            $"--list-devices shows HIP: {listing}");
    }

    internal static void HipBlockSize(Device device)
    {
        _ = device;

        // A quarter of the largest block, a power of two rounded down, whole wavefronts.
        Check(HipLimits(64, 1024, 65536).BlockSize == 256, "64 lanes, 1024 threads: 256");
        Check(HipLimits(32, 1024, 65536).BlockSize == 256, "32 lanes, 1024 threads: 256");
        Check(HipLimits(64, 256, 65536).BlockSize == 64, "256 threads: one 64-lane wavefront");
        Check(HipLimits(32, 200, 65536).BlockSize == 32, "200 threads: rounded down to a power of two");
        foreach (int warp in new[] { 16, 32, 64 })
        {
            foreach (int threads in new[] { 64, 128, 256, 512, 1024, 2048 })
            {
                int block = HipLimits(warp, threads, 65536).BlockSize;
                Check(block % warp == 0 && block <= threads && (block & (block - 1)) == 0, $"warp {warp}, {threads} threads: {block}");
            }
        }

        Check(HipLimits(64, 1024, 65536).Problem() is null && HipLimits(32, 1024, 65536).Problem() is null, "plausible limits are used");
        Check(HipLimits(48, 1024, 65536).Problem() is not null && HipLimits(0, 1024, 65536).Problem() is not null
              && HipLimits(64, 32, 65536).Problem() is not null && HipLimits(64, 1024, 0).Problem() is not null
              && HipLimits(64, 1024, 65536, gridX: 0).Problem() is not null,
            "implausible limits (a runtime numbering its attributes differently) turn the kernels off");
    }

    internal static void HipArchitecture(Device device)
    {
        _ = device;
        byte[] properties = new byte[4096];
        "Some GPU gfx9000"u8.CopyTo(properties);                                // in the name: not the target
        "gfx90a:sramecc+:xnack-"u8.CopyTo(properties.AsSpan(1200));
        Check(HipDeviceLimits.ArchitectureFrom(properties) == "gfx90a:sramecc+:xnack-", "the target string after the name, with its features");
        Check(HipDeviceLimits.ArchitectureFrom(new byte[4096]) == "", "none found: empty");
        byte[] other = new byte[4096];
        "gfx 12"u8.CopyTo(other.AsSpan(800));
        Check(HipDeviceLimits.ArchitectureFrom(other) == "", "a prefix without a target is not one");

        Check(HipBackend.FormatVersion(60241134) == "6.2.41134", "runtime versions read as major.minor.patch");
    }

    internal static void HipKernelCacheKeys(Device device)
    {
        _ = device;
        string[] options = ["block=256", "target=gfx1100"];
        string key = HipKernelCache.Key("source", options, "gfx1100", "device", "runtime 1");
        Check(key.Length == 32 && key == HipKernelCache.Key("source", options, "gfx1100", "device", "runtime 1"), "the same inputs, the same key");
        Check(key != HipKernelCache.Key("source2", options, "gfx1100", "device", "runtime 1")
              && key != HipKernelCache.Key("source", ["block=128", "target=gfx1100"], "gfx1100", "device", "runtime 1")
              && key != HipKernelCache.Key("source", options, "gfx1101", "device", "runtime 1")
              && key != HipKernelCache.Key("source", options, "gfx1100", "device 2", "runtime 1")
              && key != HipKernelCache.Key("source", options, "gfx1100", "device", "runtime 2"),
            "source, options, architecture, device and versions each change the key");

        // A kernel set's key: every kernel's text, the options (the format), the target, the device and the versions.
        GcnKernelSource[] set = [new("a", "s_endpgm\n"u8.ToArray()), new("b", "s_nop 0\n"u8.ToArray())];
        string setKey = HipKernelCache.KeyOf(set, ["format=5"], "gfx90c", "device", "runtime 1");
        Check(setKey.Length == 32 && setKey == HipKernelCache.KeyOf([.. set], ["format=5"], "gfx90c", "device", "runtime 1"), "a kernel set: the same inputs, the same key");
        Check(setKey != HipKernelCache.KeyOf([set[0], new("b", "s_nop 1\n"u8.ToArray())], ["format=5"], "gfx90c", "device", "runtime 1")
              && setKey != HipKernelCache.KeyOf([set[0], new("c", set[1].Text)], ["format=5"], "gfx90c", "device", "runtime 1")
              && setKey != HipKernelCache.KeyOf([set[0]], ["format=5"], "gfx90c", "device", "runtime 1")
              && setKey != HipKernelCache.KeyOf(set, ["format=4"], "gfx90c", "device", "runtime 1")
              && setKey != HipKernelCache.KeyOf(set, ["format=5"], "gfx908", "device", "runtime 1")
              && setKey != HipKernelCache.KeyOf(set, ["format=5"], "gfx90c", "device 2", "runtime 1")
              && setKey != HipKernelCache.KeyOf(set, ["format=5"], "gfx90c", "device", "runtime 2"),
            "a kernel set: any kernel's text or name, the kernel count, the format, the target, the device and the versions each change the key");
        Check(HipKernelCache.KeyOf(GcnKernels.All, ["format=5"], "gfx90c", "d", "v") is { Length: 32 }, "HIP's own kernel set has a key");

        string folder = Path.Combine(Path.GetTempPath(), $"idrak-hip-cache-{Environment.ProcessId}");
        try
        {
            var cache = new HipKernelCache(folder);
            Check(cache.Load(key, "gfx1100") is null, "nothing kept yet");
            byte[] code = [1, 2, 3, 4, 5];
            cache.Store(key, "gfx90a:sramecc+:xnack-", code);
            Check(cache.Load(key, "gfx90a:sramecc+:xnack-") is { } back && back.SequenceEqual(code), "a stored code object comes back");
            Check(Path.GetFileName(cache.PathOf(key, "gfx90a:sramecc+:xnack-"))!.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '.' or '_'),
                "file names are safe on every system");
            cache.Delete(key, "gfx90a:sramecc+:xnack-");
            Check(cache.Load(key, "gfx90a:sramecc+:xnack-") is null, "a refused code object is forgotten");
            Check(new HipKernelCache(null).PathOf(key, "gfx1100") is null && new HipKernelCache(null).Load(key, "gfx1100") is null, "no folder: nothing kept");
        }
        finally
        {
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, recursive: true);
            }
        }

        Check(HipKernelCache.DefaultFolder(v => v == "IDRAK_HIP_KERNEL_CACHE" ? "0" : null) is null, "IDRAK_HIP_KERNEL_CACHE=0 keeps nothing");
        Check(HipKernelCache.DefaultFolder(v => v == "IDRAK_HIP_KERNEL_CACHE" ? "/tmp/k" : null) == "/tmp/k", "IDRAK_HIP_KERNEL_CACHE=folder moves it");
        Check(HipKernelCache.DefaultFolder(v => v == "IDRAK_CACHE" ? "/c" : null) == Path.Combine("/c", "hip", "kernels"), "under IDRAK_CACHE");
    }

    // The kernels a load writes, kept one code object a kernel (HipKernelCache.ForWritten, HipBackend.LoadGcn of a source):
    // what the backend keeps and reads back, without a device (the runtime's load is the backend's alone).
    internal static void HipWrittenKernelCache(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HipWrittenKernelCache)))
        {
            return;
        }

        string folder = Path.Combine(Path.GetTempPath(), $"idrak-hip-written-{Environment.ProcessId}");
        try
        {
            Check(HipKernelCache.ForWritten(null).Folder is null && HipKernelCache.ForWritten(folder).Folder == Path.Combine(folder, "written"),
                "the kernels a load writes: the kernel cache's written/, none where nothing is kept");
            var cache = HipKernelCache.ForWritten(folder);
            var (slots, gatedFirst, gatedEnd) = HipBackend.DescribedSlotsForTests;
            int[] picks = [16, 17, 18, 34, 50, 114, 0, 5, 10, 15, gatedFirst - 1, gatedFirst - 2, gatedFirst - 3, gatedFirst - 4, gatedFirst - 5, gatedFirst - 6,
                gatedEnd, gatedEnd + 40, gatedEnd + 80, gatedEnd + 130, slots - 1, slots - 2, slots - 40, slots - 90];
            foreach (string name in (string[])["q4_k", "q8_0"])
            {
                var plan = HipTypePlan.Of(BuiltInTypes.All.Types.First(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase)).Description);
                var sources = new List<GcnKernelSource>();
                foreach (int lane in picks)
                {
                    try
                    {
                        sources.Add(HipBackend.DescribedSource(plan, lane));
                    }
                    catch (Exception e) when (e is ArgumentException or NotSupportedException or FormatException or InvalidOperationException)
                    {
                    }
                }

                sources.Add(GcnKernels.DescribedTileGatedKernel(plan, 0));
                foreach (string processor in (string[])["gfx90c", "gfx1100"])
                {
                    var isa = GcnIsaVersion.Parse(processor);
                    var target = GcnTargets.For(isa);
                    long assembling = 0, reading = 0;
                    int kept = 0;
                    var keys = new List<(string Key, string Name)>();
                    foreach (var source in sources)
                    {
                        string key = HipKernelCache.KeyOf([source], ["format=5"], isa.ToString(), "device", "runtime 1, driver 1");
                        Check(cache.Load(key, processor) is null, $"{name}, {processor}, {source.Name}: nothing kept before it is assembled");
                        long at = System.Diagnostics.Stopwatch.GetTimestamp();
                        GcnKernelCode code;
                        try
                        {
                            using var asm = new GcnAssembler(target, isa);
                            code = asm.AssembleKernel(source.Text);
                        }
                        catch (Exception e) when (e is GcnSyntaxException or GcnAllocationException or ArgumentException)
                        {
                            continue;                                                // (a lane the target does not take: refused at a load too)
                        }

                        byte[] image = GcnCodeObject.Write(target, isa, 5, [code]);
                        assembling += System.Diagnostics.Stopwatch.GetTimestamp() - at;
                        cache.Store(key, processor, image);
                        at = System.Diagnostics.Stopwatch.GetTimestamp();
                        byte[]? back = cache.Load(key, processor);
                        var layout = back is null ? null : HipBackend.KeptLayout(back, source.Name);
                        reading += System.Diagnostics.Stopwatch.GetTimestamp() - at;
                        Check(back is not null && back.AsSpan().SequenceEqual(image), $"{name}, {processor}, {source.Name}: the kept code object is the assembled one, byte for byte");
                        Check(layout is not null && layout.Name == code.Name && layout.Arguments.SequenceEqual(code.Arguments) && layout.ArgumentBytes == GcnCodeObject.KernargBytes(code)
                              && layout.Block == (code.RequiredWorkgroupSize?.X ?? code.MaxFlatWorkgroupSize),
                            $"{name}, {processor}, {source.Name}: its metadata read back as assembled (arguments, their bytes, the block)");
                        keys.Add((key, source.Name));
                        kept++;
                    }

                    // A later load's: every kept object read again (files written before it), its file and its metadata timed apart.
                    long files = 0, metadata = 0;
                    foreach (var (key, kernel) in keys)
                    {
                        long at = System.Diagnostics.Stopwatch.GetTimestamp();
                        byte[]? back = cache.Load(key, processor);
                        long read = System.Diagnostics.Stopwatch.GetTimestamp();
                        Check(back is not null && HipBackend.KeptLayout(back, kernel) is not null, $"{name}, {processor}, {kernel}: read again");
                        (files, metadata) = (files + read - at, metadata + System.Diagnostics.Stopwatch.GetTimestamp() - read);
                    }

                    double cold = System.Diagnostics.Stopwatch.GetElapsedTime(0, assembling).TotalMilliseconds, first = System.Diagnostics.Stopwatch.GetElapsedTime(0, reading).TotalMilliseconds,
                        warm = System.Diagnostics.Stopwatch.GetElapsedTime(0, files + metadata).TotalMilliseconds;
                    Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"  {name}, {processor}: {kept} kernels of a load assembled in {cold:F1} ms; read back right after writing in {first:F1} ms, again in {warm:F1} ms (files {System.Diagnostics.Stopwatch.GetElapsedTime(0, files).TotalMilliseconds:F1}, metadata {System.Diagnostics.Stopwatch.GetElapsedTime(0, metadata).TotalMilliseconds:F1})"));
                    Check(kept >= 10 && warm < cold, $"{name}, {processor}: {kept} kernels kept, read back ({warm:F1} ms) faster than assembled ({cold:F1} ms)");
                }
            }

            // The interpreter runs the kept code object as the assembled one: q4_k's gather of 9 rows, the same bits.
            {
                var type = BuiltInTypes.All.Types.First(t => string.Equals(t.Name, "q4_k", StringComparison.OrdinalIgnoreCase));
                var plan = HipTypePlan.Of(type.Description);
                var isa = GcnIsaVersion.Parse("gfx90c");
                var target = GcnTargets.For(isa);
                var source = GcnKernels.DescribedGatherKernel(plan);
                GcnKernelCode code;
                using (var asm = new GcnAssembler(target, isa))
                {
                    code = asm.AssembleKernel(source.Text);
                }

                byte[] image = GcnCodeObject.Write(target, isa, 5, [code]);
                string key = HipKernelCache.KeyOf([source], ["format=5"], isa.ToString(), "device", "runtime 1, driver 1");
                cache.Store(key, "gfx90c", image);
                byte[] kept = cache.Load(key, "gfx90c")!;
                const int Rows = 12, Dim = 512;
                var random = new Random(23);
                var stored = new byte[type.ByteCount((long)Rows * Dim)];
                type.Write([.. Enumerable.Range(0, Rows * Dim).Select(_ => random.NextSingle() * 2 - 1)], stored);
                int[] ids = [3, 0, 11, 7, 7, 1, 9, Rows + 2, -1];
                int patterns = Dim / plan.PatternValues, items = ids.Length * patterns;
                float[] Run(byte[] codeObject)
                {
                    var memory = new Idrak.Tests.Gcn.GcnMemory();
                    float[] idWords = System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(ids.AsSpan()).ToArray();
                    ulong table = memory.Map<byte>("table", stored), indices = memory.Map<float>("indices", idWords), y = memory.Map<float>("y", new float[ids.Length * Dim]);
                    ulong tables = memory.Map<float>("tables", plan.Tables.Length == 0 ? [0f] : plan.Tables);
                    var arguments = new byte[GcnCodeObject.KernargBytes(code)];
                    GcnKernels.PackArguments(code.Arguments, arguments, table, indices, y, tables, (uint)ids.Length, (uint)patterns, (uint)plan.RowBytes(Dim), (uint)(Rows - 1),
                        (uint)items);
                    Idrak.Tests.Gcn.GcnInterpreter.Run(Idrak.Tests.Gcn.GcnCodeObjectReader.Read(codeObject, source.Name), memory, new Idrak.Tests.Gcn.GcnDispatch
                    {
                        Workgroups = ((items + GcnKernels.DescribedThreads - 1) / GcnKernels.DescribedThreads, 1, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1),
                        Arguments = arguments, Seed = 1,
                    });
                    return memory.Read<float>(y, ids.Length * Dim);
                }

                float[] fromAssembly = Run(image), fromCache = Run(kept);
                Check(System.Runtime.InteropServices.MemoryMarshal.AsBytes(fromAssembly.AsSpan()).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(fromCache.AsSpan()))
                      && fromAssembly.Any(v => v != 0), "q4_k's gather from the kept code object: the assembled one's bits");

                // A changed file is refused and deleted; an object of another kernel's name, or of two kernels, gives no layout.
                string path = cache.PathOf(key, "gfx90c")!;
                byte[] onDisk = File.ReadAllBytes(path);
                onDisk[^1] ^= 1;
                File.WriteAllBytes(path, onDisk);
                Check(cache.Load(key, "gfx90c") is null && cache.LastRefusal is not null && !File.Exists(path), $"a changed file is refused and deleted ({cache.LastRefusal})");
                Check(HipBackend.KeptLayout(image, "another") is null, "a kept object of another kernel: no layout (assembled again)");
                var codes = GcnKernels.AssembleAll(target, isa);
                Check(HipBackend.KeptLayout(GcnCodeObject.Write(target, isa, 5, codes[..2]), codes[0].Name) is null, "a kept object of two kernels: no layout");
                Check(HipBackend.KeptLayout([1, 2, 3], source.Name) is null, "bytes that are no code object: no layout");
            }

            // Past its limit the least recently written files go.
            {
                var small = new HipKernelCache(Path.Combine(folder, "small"), 3000);
                for (int i = 0; i < 6; i++)
                {
                    small.Store($"k{i}", "gfx90c", new byte[1000]);
                    File.SetLastWriteTimeUtc(small.PathOf($"k{i}", "gfx90c")!, new DateTime(2026, 1, 1, 0, 0, i, DateTimeKind.Utc));
                }

                long left = small.Trim(3000);
                Check(left <= 3000 && small.Load("k0", "gfx90c") is null && small.Load("k5", "gfx90c") is not null,
                    $"trimmed to its limit, the least recently written gone first ({left} bytes left)");
            }
        }
        finally
        {
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, recursive: true);
            }
        }
    }

    internal static void HipKernelSet(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HipKernelSet)))
        {
            return;
        }

        var all = GcnKernels.All;
        Check(all.Select(k => k.Name).Distinct().Count() == all.Count
              && all.Count == 1 + GcnKernels.Pointwise.Count + GcnKernels.Rows.Count + GcnKernels.Products.Count + GcnKernels.Attention.Count + GcnKernels.Shapes.Count
                 + GcnKernels.StoredCache.Count + GcnKernels.Conversions.Count + GcnKernels.Decoding.Count + GcnKernels.Training.Count + GcnKernels.Convolution.Count + GcnKernels.Ctc.Count
                 + GcnKernels.Recurrent.Count + GcnKernels.Parity.Count + GcnKernels.Routing.Count
              && all[0].Name == "fill_f32",
            $"GcnKernels.All: fill_f32, then the element-wise, row, product, attention, shape, stored-cache, conversion, decoding, training, convolution, CTC, recurrent, parity and routing kernels, each once ({all.Count})");
        foreach (string processor in new[] { "gfx900", "gfx906", "gfx908", "gfx90c" })
        {
            var isa = GcnIsaVersion.Parse(processor);
            var target = GcnTargets.For(isa);
            var codes = GcnKernels.AssembleAll(target, isa);
            Check(codes.Length == all.Count && codes.Select(c => c.Name).SequenceEqual(all.Select(k => k.Name)), $"{processor}: every kernel assembled, in order");
            foreach (int format in new[] { 5, 4 })
            {
                byte[] image = GcnCodeObject.Write(target, isa, format, codes);
                var layouts = GcnCodeObject.ReadKernels(image);
                Check(layouts.Select(l => l.Name).SequenceEqual(all.Select(k => k.Name)), $"{processor}, format {format}: the metadata declares every kernel once, in order");
                for (int i = 0; i < codes.Length; i++)
                {
                    var (code, layout) = (codes[i], layouts[i]);
                    Check(layout.Arguments.SequenceEqual(code.Arguments) && layout.ArgumentBytes == GcnCodeObject.KernargBytes(code)
                          && layout.Block == (code.RequiredWorkgroupSize?.X ?? code.MaxFlatWorkgroupSize) && (layout.Block == 256 || code.Name == "softmax_ce_rows_f32" && layout.Block == GcnKernels.CrossEntropyThreads),
                        $"{processor}, format {format}, {code.Name}: arguments, bytes and block as assembled ({layout.ArgumentBytes} bytes, block {layout.Block})");
                }

                // The test runner's own reader (tests/Gcn) finds every kernel's code too.
                Check(Idrak.Tests.Gcn.GcnCodeObjectReader.Read(image, "layernorm_bwd_params_f32") is not null, $"{processor}, format {format}: the reader of the tests finds a row kernel");
            }

            Check(GcnKernels.CodeObject(isa, 5).Length > 0, $"{processor}: GcnKernels.CodeObject writes the set");
        }

        // Malformed code objects are refused, never read past.
        bool Refused(byte[] bytes)
        {
            try
            {
                GcnCodeObject.ReadKernels(bytes);
                return false;
            }
            catch (InvalidDataException)
            {
                return true;
            }
        }

        byte[] good = GcnKernels.CodeObject(GcnIsaVersion.Parse("gfx90c"), 5);
        Check(Refused([]) && Refused(new byte[64]) && Refused(good[..(good.Length / 3)]), "an empty, a zeroed and a cut code object are refused");
        int note = good.AsSpan().IndexOf("amdhsa.kernels"u8);
        byte[] broken = (byte[])good.Clone();
        broken[note - 1] = 0xC1;                                                  // a MessagePack type that does not exist, before the key
        Check(note > 0 && Refused(broken), "a metadata note that does not parse is refused");
    }

    // The check a device's load runs over the set's metadata, without a device: every kernel of every family passes it
    // as written, and one kernel out of bounds is left out alone (the check that once refused the whole set on a device).
    internal static void HipKernelRefs(Device device)
    {
        _ = device;
        var all = GcnKernels.All;
        var refs = new List<(string Where, GcnKernelRef Ref)>();
        var flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic;
        var named = typeof(HipBackend).GetNestedType("Kernel", flags) ?? throw new InvalidOperationException("HipBackend.Kernel is gone");
        foreach (var field in named.GetFields(flags).Where(f => f.FieldType == typeof(GcnKernelRef)))
        {
            refs.Add((field.Name, (GcnKernelRef)field.GetValue(null)!));
        }

        foreach (var field in typeof(HipBackend).GetFields(flags).Where(f => f.FieldType == typeof(GcnKernelRef[])))
        {
            var table = (GcnKernelRef[])field.GetValue(null)!;
            refs.AddRange(table.Select((r, i) => ($"{field.Name}[{i}]", r)));
        }

        var wrong = refs.Where(r => r.Ref.Index < 0 || r.Ref.Index >= all.Count || all[r.Ref.Index].Name != r.Ref.Name).Select(r => r.Where).ToList();
        Check(refs.Count > 150 && wrong.Count == 0, $"{refs.Count} kernel references, these not at their kernel: {string.Join(", ", wrong)}");
        ThrowsNaming<InvalidOperationException>(() => _ = new GcnKernelRef("no_such_kernel_f32").Index, "an unknown kernel", "no_such_kernel_f32", "not registered");
    }

    internal static void HipKernelLayouts(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HipKernelLayouts)))
        {
            return;
        }

        Check(HipBackend.ArgumentBytesSetting(null) == HipBackend.DefaultArgumentBytes && HipBackend.ArgumentBytesSetting("") == HipBackend.DefaultArgumentBytes
              && HipBackend.ArgumentBytesSetting("0") == HipBackend.DefaultArgumentBytes && HipBackend.ArgumentBytesSetting("-5") == HipBackend.DefaultArgumentBytes
              && HipBackend.ArgumentBytesSetting("x") == HipBackend.DefaultArgumentBytes && HipBackend.ArgumentBytesSetting("2048") == 2048,
            $"IDRAK_HIP_ARGUMENT_BYTES: a whole number of bytes from 1, else {HipBackend.DefaultArgumentBytes}");

        const int Block = 1024;                                                   // the most work-items a block HIP takes
        var all = GcnKernels.All;
        foreach (string processor in new[] { "gfx906", "gfx90c", "gfx1010", "gfx1030", "gfx1100", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201" })
        {
            var isa = GcnIsaVersion.Parse(processor);
            var target = GcnTargets.For(isa);
            var codes = GcnKernels.AssembleAll(target, isa);
            foreach (int format in new[] { 5, 4 })
            {
                string where = $"{processor}, format {format}";
                byte[] image = GcnCodeObject.Write(target, isa, format, codes);
                string? problem = HipBackend.Layouts(image, all, HipBackend.DefaultArgumentBytes, Block, out var layouts, out string withheld);
                var most = layouts.Count > 0 ? layouts.MaxBy(l => l.ArgumentBytes)! : null;
                Check(problem is null && withheld.Length == 0 && layouts.Select(l => l.Name).SequenceEqual(all.Select(k => k.Name)),
                    $"{where}: every kernel passes the load's check, in order ({problem ?? withheld}; the most argument bytes {most?.ArgumentBytes} in {most?.Name})");

                // A lower bound leaves out exactly the kernels past it, each named with its bytes and the setting.
                const int Low = 256;
                var past = layouts.Where(l => l.ArgumentBytes > Low).Select(l => l.Name).ToList();
                problem = HipBackend.Layouts(image, all, Low, Block, out var kept, out withheld);
                Check(problem is null && past.Count > 0 && kept.Count == all.Count - past.Count && kept.All(l => l.ArgumentBytes <= Low)
                      && past.All(name => withheld.Contains($"{name} declares ", StringComparison.Ordinal)) && withheld.Contains("IDRAK_HIP_ARGUMENT_BYTES", StringComparison.Ordinal)
                      && withheld.Split("; ").Length == past.Count,
                    $"{where}: a bound of {Low} bytes leaves out only {string.Join(", ", past)}: {withheld}");

                // A smaller block leaves out the kernels whose declared block passes it.
                int small = layouts.Min(l => l.Block) - 1;
                var wide = layouts.Where(l => l.Block > small).Select(l => l.Name).ToList();
                problem = HipBackend.Layouts(image, all, HipBackend.DefaultArgumentBytes, small, out kept, out withheld);
                Check(problem is null && kept.Count == all.Count - wide.Count && withheld.Contains("outside the device's 1 to", StringComparison.Ordinal),
                    $"{where}: a device block of {small} leaves out the {wide.Count} kernels of larger blocks: {(withheld.Length > 200 ? withheld[..200] : withheld)}");
            }
        }

        // A kernel the metadata lacks is left out alone; one the set does not hold refuses the object.
        var gfx = GcnIsaVersion.Parse("gfx90c");
        byte[] written = GcnKernels.CodeObject(gfx, 5);
        GcnKernelSource extra = new("not_written_f32", "s_endpgm"u8.ToArray());
        string? lacking = HipBackend.Layouts(written, [.. all, extra], HipBackend.DefaultArgumentBytes, Block, out var lackingKept, out string lackingWithheld);
        Check(lacking is null && lackingKept.Count == all.Count && lackingWithheld == "not_written_f32 is missing from its metadata",
            $"a kernel missing from the metadata is left out alone: {lacking ?? lackingWithheld}");
        string? foreign = HipBackend.Layouts(written, all.Skip(1).ToList(), HipBackend.DefaultArgumentBytes, Block, out _, out _);
        Check(foreign is not null && foreign.Contains(all[0].Name, StringComparison.Ordinal), $"a kernel the set does not hold refuses the object: {foreign}");
        Check(HipBackend.Layouts([1, 2, 3], all, HipBackend.DefaultArgumentBytes, Block, out _, out _) is not null, "a code object that does not read refuses the object");
    }

    internal static void HipKernelSettings(Device device)
    {
        _ = device;
        Check(HipBackend.KernelsSettingReason("0") == "turned off by IDRAK_HIP_KERNELS=0" && HipBackend.KernelsSettingReason("false") == "turned off by IDRAK_HIP_KERNELS=false",
            $"IDRAK_HIP_KERNELS=0: {HipBackend.KernelsSettingReason("0")}");
        Check(HipBackend.KernelsSettingReason(null) is null && HipBackend.KernelsSettingReason("") is null && HipBackend.KernelsSettingReason("1") is null, "unset or 1: on");
        Check(HipBackend.TargetUnavailable("hip:0", "gfx90c:xnack-", out var isa, out var target) is null && target is { Family: "gfx9" } && isa.Minor == 0 && isa.Stepping == 12,
            "a target gfx9 handles: no reason, its family");
        string? unregistered = HipBackend.TargetUnavailable("hip:0", "gfx942", out _, out var none);
        Check(none is null && unregistered is not null && unregistered.Contains("gfx942", StringComparison.Ordinal) && unregistered.Contains("No GCN target family handles", StringComparison.Ordinal)
              && unregistered.Contains("hip:0", StringComparison.Ordinal), $"a target no family handles: {unregistered}");
        string? unread = HipBackend.TargetUnavailable("hip:0", "sm_80", out _, out _);
        Check(unread is not null && unread.Contains("'sm_80'", StringComparison.Ordinal) && unread.Contains("not a target string", StringComparison.Ordinal), $"a target Idrak does not read: {unread}");

        var missing = GcnKernels.All.Where(k => HipBackend.Cost(k.Name).Bytes <= 0 && HipBackend.ProductCost(k.Name, 2, 3, 4).Bytes <= 0).Select(k => k.Name).ToList();
        Check(missing.Count == 0, $"every kernel has its profile cost (the tables of GcnKernels.Rows.cs, .Pointwise.cs, .Products.cs, .Attention.cs and .Shapes.cs): {string.Join(", ", missing)}");
        Check(HipBackend.AttentionSplitPositions(null) == 512 && HipBackend.AttentionSplitPositions("0") == 0 && HipBackend.AttentionSplitPositions("300") == 512
              && HipBackend.AttentionSplitPositions("1024") == 1024 && HipBackend.AttentionSplitPositions("x") == 512,
            "IDRAK_HIP_ATTENTION_SPLIT: positions a split, a multiple of the 256-key tile (512 unless given), 0 for none");
        Check(HipBackend.AttentionSplits(32, 4096, 128, 512) == (8, 512) && HipBackend.AttentionSplits(32, 400, 128, 512) == (1, 400)
              && HipBackend.AttentionSplits(32, 4096, 128, 0) == (1, 4096) && HipBackend.AttentionSplits(8192, 4096, 128, 512) == (1, 4096)
              && HipBackend.AttentionSplits(4, 1 << 20, 64, 512) == (64, 16384),
            "attention's splits follow the shapes alone: the positions a split takes, at most 64 splits and 4,096 blocks, chunks of whole tiles");
        Check(HipBackend.AttentionSplitSetting(null) is null && HipBackend.AttentionSplitSetting("x") is null && HipBackend.AttentionSplitSetting("0") == 0
              && HipBackend.AttentionSplitSetting("300") == 512 && HipBackend.AttentionSplitSetting("1024") == 1024,
            "IDRAK_HIP_ATTENTION_SPLIT given: its positions a split (decoding's then not measured); unset or unread: none (decoding measures its splits)");
        Check(HipBackend.AttentionSplitsOf(4, 4096, 128, 3) == (3, 1536) && HipBackend.AttentionSplitsOf(4, 1024, 64, 3) == (2, 512)
              && HipBackend.AttentionSplitsOf(4, 200, 64, 8) == (1, 200) && HipBackend.AttentionSplitsOf(4, 4096, 128, 1) == (1, 4096)
              && HipBackend.AttentionSplitsOf(4, 1 << 20, 64, 100) == (64, 16384) && HipBackend.AttentionSplitsOf(2048, 4096, 128, 8) == (2, 2048),
            "a split count as the shape gives it: chunks of whole tiles (fewer splits where they round so), at most 64 and 4,096 blocks");
        Span<int> splitCounts = stackalloc int[16];
        Check(splitCounts[..HipBackend.DecodeSplitCandidates(4, 4096, 128, 8, 65535, splitCounts)].SequenceEqual([1, 2, 3, 4, 6, 8, 16])
              && splitCounts[..HipBackend.DecodeSplitCandidates(4, 4096, 128, 8, 4, splitCounts)].SequenceEqual([1, 2, 3, 4])
              && splitCounts[..HipBackend.DecodeSplitCandidates(4, 1792, 64, 4, 65535, splitCounts)].SequenceEqual([1, 2, 3, 4, 7])
              && HipBackend.DecodeSplitCandidates(4, 256, 64, 1, 65535, splitCounts) == 1
              && HipBackend.DecodeSplitVariant("attention_spans_f32", default, 100, logSumExp: true, tables: true) == 6 + 16 + 32
              && HipBackend.DecodeSplitVariant("attention_decode_f32", new AttentionVariant(50, 0f), 100, logSumExp: false) == 8
              && HipBackend.SplitKey(38, 6, 1500, 64) == new TuneKey(TuneOp.DecodeSplits, 38, Idrak.Gpu.TuneSizes.Class(6), Idrak.Gpu.TuneSizes.Class(1500), 64)
              && HipBackend.SplitKey(0, 4, 1792, 64).B == 1792 && HipBackend.SplitKey(0, 4, 1800, 64).B == 2048,
            "the split counts measured among: the ladder's and the formula's as the shape gives them, each once, ascending, within the device's grid; a split's key: its kernel's variant (a window, the log-sum-exp, tables), the positions' class (decoding's capacity and the key rows over tables alike)");
        Span<int> withDeep = stackalloc int[16];
        int plainCounts = HipBackend.DecodeSplitCandidates(4, 1792, 64, 4, 65535, withDeep);
        Check(withDeep[..HipBackend.DeepSplitCandidates(withDeep, plainCounts)].SequenceEqual([1, 2, 3, 4, 7, 65, 66, 67, 68, 71])
              && HipBackend.HideNames("tile.piped,attention.deep", "attention.deep") && !HipBackend.HideNames("tile.piped", "attention.deep"),
            "a float16 cache's decoding measures its deep form beside the plain one: each split count again past 64 (attention_decode_h_deep at that count), IDRAK_HIP_HIDE's attention.deep a known name");
        Check(Enum.GetValues<UnaryOp>().Count(op => HipBackend.UnaryKernelName(op) is { } name && GcnKernels.All.Any(k => k.Name == name)) == 14
              && Enum.GetValues<BinaryOp>().All(op => HipBackend.BinaryKernelName(op) is { } name && GcnKernels.All.Any(k => k.Name == name)),
            "the activations and binary operations CUDA runs on kernels name kernels of the set");
        Check(HipBackend.PointwiseBlocksPerUnit(null) == 8 && HipBackend.PointwiseBlocksPerUnit("12") == 12 && HipBackend.PointwiseBlocksPerUnit("0") == 8
              && HipBackend.PointwiseBlocksPerUnit("x") == 8, "IDRAK_HIP_POINTWISE_BLOCKS: blocks per compute unit, 8 unless a positive number is given");
        Check(HipBackend.FinishByLastBlockSetting(null) && HipBackend.FinishByLastBlockSetting("block") && !HipBackend.FinishByLastBlockSetting("launch")
              && !HipBackend.FinishByLastBlockSetting(" Launch ") && HipBackend.FinishByLastBlockSetting("x"),
            "IDRAK_HIP_FINISH: the last block finishes split sums and the fused kernels' tails (one launch) unless it is launch");
        Check(HipBackend.AttentionRowsSetting(null) is null && HipBackend.AttentionRowsSetting("4") == 4 && HipBackend.AttentionRowsSetting("x") is null
              && HipBackend.AttentionTiledRowsFor(512, 65536, null) == 8 && HipBackend.AttentionTiledRowsFor(512, 65536, 5) == 4
              && HipBackend.AttentionTiledRowsFor(3, 65536, null) == 2 && HipBackend.AttentionTiledRowsFor(1, 65536, null) == 1
              && HipBackend.AttentionTiledRowsFor(512, 65536, 1) == 1 && HipBackend.AttentionTiledRowsFor(512, GcnKernels.AttentionTiledLdsBytes(4), null) == 4
              && HipBackend.AttentionTiledRowsFor(512, 1024, null) == 1,
            "IDRAK_HIP_ATTENTION_ROWS: the tiled attention's rows a block, the most of 2, 4 and 8 within the setting, the rows of a head and the device's LDS; 1 for a block a row");
    }

    internal static void HipKernelsLoadedEvent(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HipKernelsLoadedEvent)))
        {
            return;
        }

        var seen = new List<KernelsLoaded>();
        var text = new StringWriter();
        var loaded = new KernelsLoaded("hip:0", "hip", 34, FromCache: false, TimeSpan.FromMilliseconds(123.4), 98_304, "gfx90c, code object format 5");
        using (Telemetry.Subscribe(new KernelsLoadedHook(seen)))
        using (Telemetry.Subscribe(new ConsoleLogger(TelemetryLevel.Devices, output: text)))
        {
            Telemetry.KernelsLoaded(loaded);
            Telemetry.KernelsLoaded(loaded with { FromCache = true, Duration = TimeSpan.FromMilliseconds(2.5) });
        }

        Check(seen.Count == 2 && seen[0] == loaded && seen[1].FromCache, $"the hooks at the Devices level get each load: {seen.Count}");
        string[] lines = text.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        Check(lines.Length == 2 && lines[0] == "Device hip:0 loaded 34 hip kernels made and loaded (cold) in 123.4 ms, 98,304 bytes (gfx90c, code object format 5)"
              && lines[1].Contains("from the kernel cache (warm) in 2.5 ms", StringComparison.Ordinal), $"the console logger's lines: {text}");

        var json = new MemoryStream();
        using (var writer = new Utf8JsonWriter(json))
        {
            TelemetryJson.Write(writer, new TelemetryRecord(DateTimeOffset.UnixEpoch, loaded));
        }

        using var parsed = JsonDocument.Parse(json.ToArray());
        var root = parsed.RootElement;
        Check(root.GetProperty("event").GetString() == "kernels_loaded" && root.GetProperty("device").GetString() == "hip:0" && root.GetProperty("backend").GetString() == "hip"
              && root.GetProperty("kernels").GetInt32() == 34 && !root.GetProperty("from_cache").GetBoolean() && root.GetProperty("bytes").GetInt64() == 98_304
              && Math.Abs(root.GetProperty("duration_ms").GetDouble() - 123.4) < 1e-9 && root.GetProperty("detail").GetString() == "gfx90c, code object format 5",
            $"the JSON lines' record: {Encoding.UTF8.GetString(json.ToArray())}");
    }

    private sealed class KernelsLoadedHook(List<KernelsLoaded> seen) : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public void OnKernelsLoaded(in KernelsLoaded e)
        {
            lock (seen)
            {
                seen.Add(e);
            }
        }
    }

    internal static void HipNoVendorNames(Device device)
    {
        _ = device;
        string folder = RepositoryPath("src", "Idrak.Gpu", "Hip");
        var vendorIds = new Regex(@"0x0*(10DE|1002|1022|8086|13B5|5143|106B)\b", RegexOptions.IgnoreCase);
        var names = new Regex(@"\b(NVIDIA|AMD|ATI|Intel|Radeon|Instinct|MI\d{2,3}X?|RDNA\d?|CDNA\d?|Vega|Navi|GeForce|RTX|GTX|Arc|Iris)\b", RegexOptions.IgnoreCase);
        var targets = new Regex(@"\bgfx\d", RegexOptions.IgnoreCase);
        var found = new List<string>();
        foreach (string path in Directory.EnumerateFiles(folder, "*.cs", SearchOption.AllDirectories))
        {
            // AMD targets (gfx9, gfx90c) are instruction-set families and the ELF machine values a code object's format
            // requires: the instruction-set tables (GcnTargets*.cs, in this folder itself) may hold them in code, and the
            // target triple (amdgcn-amd-amdhsa) the format names. Vendor ids and other vendor or card names stay out of
            // every file, those tables included.
            string relative = Path.GetRelativePath(folder, path);
            bool targetTable = Path.GetFileName(relative) == relative && relative.StartsWith("GcnTargets", StringComparison.Ordinal);
            string[] lines = File.ReadAllLines(path);
            for (int n = 0; n < lines.Length; n++)
            {
                string line = lines[n].TrimStart();
                if (line.StartsWith("//", StringComparison.Ordinal) || line.StartsWith("///", StringComparison.Ordinal) || line.StartsWith('*'))
                {
                    continue;                                                    // comments may say where something was measured
                }

                int comment = line.IndexOf(" // ", StringComparison.Ordinal);
                string code = comment >= 0 ? line[..comment] : line;
                if (vendorIds.Match(code) is { Success: true } id)
                {
                    found.Add($"{Path.GetFileName(path)}:{n + 1}: {id.Value}");
                }

                // The code object's target triple names the vendor as format data: allowed in the tables too.
                string named = targetTable ? code.Replace("amdgcn-amd-amdhsa", "", StringComparison.Ordinal) : code;
                if (names.Match(named) is { Success: true } name)
                {
                    found.Add($"{relative}:{n + 1}: {name.Value}");
                }

                if (!targetTable && targets.Match(code) is { Success: true } target)
                {
                    found.Add($"{relative}:{n + 1}: {target.Value} (GPU targets belong in GcnTargets*.cs)");
                }
            }
        }

        Check(found.Count == 0, $"vendor ids, names or targets in code: {string.Join("; ", found.Take(10))}");
    }

    internal static void HipCapabilities(Device device)
    {
        // Limits a device could report, the block's LDS set around the attention kernels' own needs (no card's figures).
        HipDeviceLimits Limits(int lds) => new()
        {
            Name = "a device", Architecture = "", TotalMemory = 1L << 32, ComputeUnits = 4, WarpSize = 64, MaxThreadsPerBlock = 1024, MaxBlockDimX = 1024,
            MaxGridDimX = int.MaxValue, MaxGridDimY = 65535, SharedMemoryPerBlock = lds, L2CacheBytes = 1 << 20, MemoryBusWidth = 64, Major = 9, Minor = 0,
            Integrated = false, PciAddress = "",
        };

        int both = Math.Max(GcnKernels.AttentionLdsBytes, GcnKernels.AttentionBackwardLdsBytes);
        var roomy = HipBackend.CapabilitiesFor(Limits(both));
        Check(roomy.StridedInputs.Count == 0 && !roomy.StridedInputs.Contains(Idrak.Abstraction.Operations.Ops.StridedCopy),
            $"no strided inputs (so no views), not the CPU's {Device.Cpu.Backend.Capabilities.StridedInputs.Count}: {roomy.StridedInputs.Count}");
        Check(roomy.FewRows == GcnKernels.GemvRows, $"the few-row products' rows are the gemv kernels' {GcnKernels.GemvRows}: {roomy.FewRows}");
        Check(roomy is { DecodeAttentionHeadDim: GcnKernels.AttentionMaxDim, TiledAttentionHeadDim: GcnKernels.AttentionMaxDim, SpanAttentionHeadDim: GcnKernels.AttentionMaxDim },
            $"with the LDS the kernels need, heads up to {GcnKernels.AttentionMaxDim}: {roomy}");
        var cramped = HipBackend.CapabilitiesFor(Limits(GcnKernels.AttentionLdsBytes - 4));
        Check(cramped is { DecodeAttentionHeadDim: 0, TiledAttentionHeadDim: 0, SpanAttentionHeadDim: 0 }, $"with too little LDS, no head on the kernels (the composed path): {cramped}");
        if (GcnKernels.AttentionBackwardLdsBytes > GcnKernels.AttentionLdsBytes)
        {
            var forward = HipBackend.CapabilitiesFor(Limits(GcnKernels.AttentionLdsBytes));
            Check(forward is { DecodeAttentionHeadDim: GcnKernels.AttentionMaxDim, SpanAttentionHeadDim: 0 }, $"room for the forward kernels alone: no spans (their gradient's LDS): {forward}");
        }

        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        Check(hip.Capabilities == HipBackend.CapabilitiesFor(hip.DeviceLimits),
            $"{device}: its capabilities are its limits': {hip.Capabilities}");
        var values = Enumerable.Range(0, 2 * 3 * 4).Select(i => i * 0.5f - 3f).ToArray();
        float[] Shapes(Device on, out long hostCalls)
        {
            using var x = Tensor.From(values, [2, 3, 4], on);
            using var column = Tensor.From(values[..3], [3, 1], on);
            long before = Idrak.Abstraction.Operations.Kernels.HostCalls(on.Backend);
            using var permuted = x.Permute([2, 0, 1]);
            using var narrowed = x.Narrow(2, 1, 2);
            using var expanded = column.Expand([2, 3, 4]);
            float[] all = [.. permuted.ToArray(), .. narrowed.ToArray(), .. expanded.ToArray()];
            hostCalls = Idrak.Abstraction.Operations.Kernels.HostCalls(on.Backend) - before;
            return all;
        }

        float[] got = Shapes(device, out long calls);
        AssertClose(Shapes(Device.Cpu, out _), got, 0f, $"{device}: the permutation, the slice and the broadcast");
        Check(calls == 0, $"{device}: the permutation, the slice and the broadcast took the host fallback ({calls} host calls)");
    }

    // The two kinds of HIP's offloaded blocks (HipBackend.HostMemory.cs): the auto choice made (and named) at the first new
    // block, then each setting's kind on blocks made after it, a storage's values kept through the moves and kernels
    // reading, reducing and writing it in place in a block of each kind. Prints the choice and the device's host access.
    internal static void HipHostBlockKindsOnDevice(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var offload = hip.Offload!;
        string? setting = HipBackend.HostMemorySetting;
        var owned = new List<Storage>();
        var random = new Random(31);
        const int N = 300_007;                                              // several sum blocks, a partial last one
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        float[] Down(Storage s, int n)
        {
            var values = new float[n];
            hip.Download(s, values);
            return values;
        }

        Storage Up(float[] values)
        {
            var s = hip.Allocate(values.Length, zeroed: false);
            owned.Add(s);
            hip.Upload(values, s);
            return s;
        }

        try
        {
            HipBackend.HostMemorySetting = null;
            hip.ForgetHostBlockKind();
            var first = Up(Values(N));
            Check(offload.MoveToHost(first, keep: true) && hip.HostBlockKind >= 0 && HipBackend.HostBlockCoherent(first) == (hip.HostBlockKind == HipBackend.CoherentHostBlocks),
                $"{device}: the first new block chose the kind ({hip.HostBlockKind}) and took it");
            var facts = hip.Hardware.Facts!;
            Console.WriteLine($"    {device}: offloaded blocks {facts.First(f => f.Key == "offloaded blocks").Value}; host memory: {facts.First(f => f.Key == "host memory").Value}");
            foreach (var (text, coherent) in new[] { ("coherent", true), ("noncoherent", false) })
            {
                HipBackend.HostMemorySetting = text;
                hip.ForgetHostBlockKind();
                float[] a = Values(N), b = Values(N);
                var s = Up(a);
                var written = Up(b);
                Check(offload.MoveToHost(s, keep: true) && offload.MoveToHost(written, keep: true) && HipBackend.HostBlockCoherent(s) == coherent && HipBackend.HostBlockCoherent(written) == coherent,
                    $"{device}: {text}: storages moved to blocks of the kind ({HipBackend.HostBlockCoherent(s)})");
                AssertClose(a, Down(s, N), 0f, $"{device}: {text}: the values kept through the move out");
                var y = hip.Allocate(N, zeroed: false);
                owned.Add(y);
                hip.Binary(BinaryOp.Add, s, s, y, N);
                AssertClose([.. a.Select(v => v + v)], Down(y, N), 0f, $"{device}: {text}: a kernel reads it in place");
                hip.Binary(BinaryOp.Mul, s, s, written, N);
                AssertClose([.. a.Select(v => v * v)], Down(written, N), 0f, $"{device}: {text}: a kernel writes a block in place");
                var sum = hip.Allocate(1, zeroed: true);
                owned.Add(sum);
                hip.Sum(s, sum, N, 1f);
                double expected = 0;
                foreach (float v in a)
                {
                    expected += v;
                }

                Check(Math.Abs(Down(sum, 1)[0] - expected) <= 1e-3 * Math.Max(1, Math.Abs(expected)) + 0.05, $"{device}: {text}: a sum over it in place ({Down(sum, 1)[0]} against {expected})");
                Check(offload.MoveToDevice(s) && !HipBackend.OnHost(s), $"{device}: {text}: moved back to device memory");
                AssertClose(a, Down(s, N), 0f, $"{device}: {text}: the values kept through the move back");
            }
        }
        finally
        {
            HipBackend.HostMemorySetting = setting;
            foreach (var s in owned)
            {
                s.Release();
            }

            hip.ForgetHostBlockKind();
        }
    }

    // With offloading on and the HIP device at its limit, storages go to pinned system memory (HipBackend.Offload.cs) and
    // every kind of work over them gives the CPU's values; device-only storages stay in device memory or fail naming themselves.
    // IMemoryOffload's moves on HIP (HipBackend.Moves.cs): out and back with the values kept, keep, cold first after a
    // spill, device-only storages staying.
    internal static void HipOffloadMoves(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        Check(device.Backend.Offload is not null, $"{device}: HIP offloads (IOffloadingBackend)");
        var offload = device.Backend.Offload!;
        long? limit = ComputeResources.GpuMemoryLimit;
        bool offloading = ComputeResources.OffloadToHostMemory, hidden = HipBackend.OffloadHidden;
        var owned = new List<Storage>();
        var random = new Random(29);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        float[] Down(Storage s, int n)
        {
            var values = new float[n];
            hip.Download(s, values);
            return values;
        }

        Storage Up(float[] values)
        {
            var s = hip.Allocate(values.Length, zeroed: false);
            owned.Add(s);
            hip.Upload(values, s);
            return s;
        }

        try
        {
            HipBackend.OffloadHidden = false;
            const int N = 4099;
            float[] a = Values(N);
            var s = Up(a);
            Check(!HipBackend.OnHost(s) && !offload.IsOffloaded(s), $"{device}: a new storage in device memory");
            long out0 = hip.MovedToHost, in0 = hip.MovedToDevice;
            Check(offload.MoveToHost(s, keep: true) && HipBackend.OnHost(s) && offload.IsOffloaded(s) && offload.OffloadedCount >= 1 && hip.MovedToHost == out0 + 1,
                $"{device}: a storage moved to pinned system memory");
            AssertClose(a, Down(s, N), 0f, $"{device}: its values kept through the move out");
            var y = hip.Allocate(N, zeroed: false);
            owned.Add(y);
            hip.Binary(BinaryOp.Add, s, s, y, N);
            AssertClose([.. a.Select(v => v + v)], Down(y, N), 0f, $"{device}: a kernel reads it in place in system memory");
            offload.Rebalance(makeRoom: false);
            Check(HipBackend.OnHost(s), $"{device}: a storage moved with keep stays in system memory at a Rebalance");
            Check(offload.MoveToDevice(s) && !HipBackend.OnHost(s) && !offload.IsOffloaded(s) && hip.MovedToDevice == in0 + 1, $"{device}: moved back to device memory");
            AssertClose(a, Down(s, N), 0f, $"{device}: its values kept through the move back");

            // Cold first: an allocation spills past the limit, and the next Rebalance moves cold data out instead (optimizer
            // state first, before any frozen weight another test left on the device).
            float[] f = Values(N);
            var frozen = Up(f);
            offload.SetPriority(frozen, OffloadPriority.OptimizerState);
            ComputeResources.OffloadToHostMemory = true;
            ComputeResources.GpuMemoryLimit = LimitPast(device, 8L << 10);
            var spilled = hip.Allocate(N, zeroed: true);
            owned.Add(spilled);
            Check(HipBackend.OnHost(spilled), $"{device}: an allocation past the limit went to system memory");
            ComputeResources.GpuMemoryLimit = limit;
            long out1 = hip.MovedToHost;
            Check(offload.Rebalance(makeRoom: true) >= 1 && HipBackend.OnHost(frozen) && hip.MovedToHost > out1,
                $"{device}: after the spill, the cold storage moved out first ({hip.MovedToHost - out1} moved)");
            AssertClose(f, Down(frozen, N), 0f, $"{device}: the cold storage's values kept");

            // Device-only storages (the kernels' atomics reach them) never move.
            var counters = hip.AllocateDeviceOnly(64, zeroed: true, "the completion counters");
            owned.Add(counters);
            Check(!offload.MoveToHost(counters, keep: true) && !HipBackend.OnHost(counters), $"{device}: a device-only storage never moves");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            ComputeResources.OffloadToHostMemory = offloading;
            HipBackend.OffloadHidden = hidden;
            foreach (var s in owned)
            {
                s.Release();
            }
        }
    }

    // Staging and prefetch on HIP (HipBackend.Staging.cs): device copies for a layer's offloaded storages, the background
    // copies, the drops, the hide switch and a release while staged.
    internal static void HipOffloadStaging(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var offload = device.Backend.Offload!;
        bool stageHidden = HipBackend.StageHidden, prefetchHidden = HipBackend.PrefetchHidden, prefetching = ComputeResources.PrefetchOffloadedWeights;
        var owned = new List<Storage>();
        var random = new Random(31);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        float[] Down(Storage s, int n)
        {
            var values = new float[n];
            hip.Download(s, values);
            return values;
        }

        Storage Up(float[] values)
        {
            var s = hip.Allocate(values.Length, zeroed: false);
            owned.Add(s);
            hip.Upload(values, s);
            return s;
        }

        try
        {
            (HipBackend.StageHidden, HipBackend.PrefetchHidden, ComputeResources.PrefetchOffloadedWeights) = (false, false, true);
            const int N = 4099;
            float[] a = Values(N), b = Values(N);
            float[] sum = [.. a.Zip(b, (x, z) => x + z)];
            Storage s = Up(a), t = Up(b), y = Up(new float[N]);
            Check(offload.MoveToHost(s, keep: true) && offload.MoveToHost(t, keep: true), $"{device}: two storages moved to system memory");
            long inUse = ComputeResources.GetMemoryUsage(device).InUse, staged0 = hip.StagedStorages;
            using (var token = offload.Stage([s, t]))
            {
                Check(token is not null && !HipBackend.OnHost(s) && !HipBackend.OnHost(t) && offload.IsOffloaded(s) && hip.StagedStorages == staged0 + 2,
                    $"{device}: staged, each on a device copy and still offloaded");
                hip.Binary(BinaryOp.Add, s, t, y, N);
                AssertClose(sum, Down(y, N), 0f, $"{device}: a kernel over the staged copies");
            }

            Check(HipBackend.OnHost(s) && HipBackend.OnHost(t), $"{device}: unstaged, back on their pinned blocks");
            Check(ComputeResources.GetMemoryUsage(device).InUse <= inUse, $"{device}: the staged copies given back");
            AssertClose(a, Down(s, N), 0f, $"{device}: the values kept through staging");

            if (HipBackend.CanPrefetch)
            {
                long prefetched0 = hip.PrefetchedStorages;
                offload.Prefetch([s, t]);
                Check(hip.PrefetchedStorages == prefetched0 + 2, $"{device}: both copied in the background ({hip.PrefetchedStorages - prefetched0})");
                using (var token = offload.Stage([s, t]))
                {
                    hip.Binary(BinaryOp.Add, s, t, y, N);
                    AssertClose(sum, Down(y, N), 0f, $"{device}: a kernel over the prefetched copies, staged");
                }

                offload.Prefetch([s]);
                offload.Rebalance(makeRoom: false);
                Check(HipBackend.OnHost(s) && ComputeResources.GetMemoryUsage(device).InUse <= inUse, $"{device}: a prefetch never staged dropped at the next Rebalance, its copy given back");
            }

            HipBackend.StageHidden = true;
            long mapped0 = Idrak.Abstraction.Devices.OffloadTraffic.MappedBytes;
            Check(offload.Stage([s]) is null && HipBackend.OnHost(s), $"{device}: IDRAK_HIP_HIDE's stage makes no device copies");
            Check(Idrak.Abstraction.Devices.OffloadTraffic.MappedBytes - mapped0 >= (long)N * sizeof(float),
                $"{device}: the weight read in place counted as mapped traffic ({Idrak.Abstraction.Devices.OffloadTraffic.MappedBytes - mapped0} B)");
            HipBackend.StageHidden = false;

            var held = offload.Stage([t]);
            owned.Remove(t);
            t.Release();
            held?.Dispose();
            Check(ComputeResources.GetMemoryUsage(device).InUse <= inUse, $"{device}: a storage released while staged gave its copy back");
        }
        finally
        {
            (HipBackend.StageHidden, HipBackend.PrefetchHidden, ComputeResources.PrefetchOffloadedWeights) = (stageHidden, prefetchHidden, prefetching);
            foreach (var s in owned)
            {
                s.Release();
            }
        }
    }

    // Lookup tables on HIP (HipBackend.LookupTables.cs): placed in system memory for good when an allocation finds the
    // device at its limit, or at once (PlaceOnHost); never brought back or staged.
    internal static void HipLookupTables(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var offload = device.Backend.Offload!;
        long? limit = ComputeResources.GpuMemoryLimit;
        bool offloading = ComputeResources.OffloadToHostMemory;
        var owned = new List<Storage>();
        var random = new Random(37);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        float[] Down(Storage s, int n)
        {
            var values = new float[n];
            hip.Download(s, values);
            return values;
        }

        Storage Up(float[] values)
        {
            var s = hip.Allocate(values.Length, zeroed: false);
            owned.Add(s);
            hip.Upload(values, s);
            return s;
        }

        try
        {
            ComputeResources.OffloadToHostMemory = false;                    // the placement alone makes the room
            const int N = 8195;
            float[] e = Values(N);
            var table = Up(e);
            offload.MarkLookupTable(table);
            long placed0 = hip.PlacedOnHost;
            ComputeResources.GpuMemoryLimit = LimitPast(device, 4L << 10);
            var next = hip.Allocate(N, zeroed: false);
            owned.Add(next);
            Check(hip.PlacedOnHost > placed0 && HipBackend.OnHost(table) && !HipBackend.OnHost(next),
                $"{device}: an allocation past the limit placed the marked lookup table in system memory for good, then fit in device memory");
            ComputeResources.GpuMemoryLimit = limit;
            AssertClose(e, Down(table, N), 0f, $"{device}: the placed table's values kept");
            offload.Rebalance(makeRoom: false);
            Check(HipBackend.OnHost(table), $"{device}: a placed table never comes back on its own");
            Check(offload.Stage([table]) is null && HipBackend.OnHost(table), $"{device}: a placed table is never staged");
            float[] o = Values(N);
            var other = Up(o);
            Check(offload.PlaceOnHost(other) && HipBackend.OnHost(other), $"{device}: PlaceOnHost places a table in system memory at once");
            AssertClose(o, Down(other, N), 0f, $"{device}: its values kept");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            ComputeResources.OffloadToHostMemory = offloading;
            foreach (var s in owned)
            {
                s.Release();
            }
        }
    }

    // The move guard's audit on HIP: every address the device test, the offload test and the moves read comes from inside
    // an operation or a move (HipBackend.CheckAddressReads throws otherwise, naming the path).
    internal static void HipAddressReads(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        bool checking = HipBackend.CheckAddressReads;
        HipBackend.CheckAddressReads = true;
        try
        {
            HipDeviceMatchesCpu(device);
            HipOffloadSpills(device);
            HipOffloadMoves(device);
            HipOffloadStaging(device);
            HipLookupTables(device);
        }
        finally
        {
            HipBackend.CheckAddressReads = checking;
        }
    }

    // A memory limit `headroom` bytes past what the device holds now, read after the finalizer has given back what earlier
    // tests let go: a storage returned between reading the bytes in use and the allocation that must pass the limit would
    // leave room the allocation then takes in device memory.
    private static long LimitPast(Device device, long headroom)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        return ComputeResources.GetMemoryUsage(device).InUse + headroom;
    }

    internal static void HipOffloadSpills(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var cpu = CpuBackend.Instance;
        long? limit = ComputeResources.GpuMemoryLimit;
        bool offloading = ComputeResources.OffloadToHostMemory, hidden = HipBackend.OffloadHidden;
        var owned = new List<Storage>();
        var random = new Random(23);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        try
        {
            ComputeResources.OffloadToHostMemory = true;
            HipBackend.OffloadHidden = false;
            // The device at its limit (no room above the bytes in use): every new storage past it, the small ones too (the
            // weights of 18 KiB, the gain of 2 KiB and the product of 1 KiB fit any room left for the kernels' counters).
            ComputeResources.GpuMemoryLimit = LimitPast(device, 0);
            const int Rows = 37, Cols = 515, N = Rows * Cols;
            Storage Spilled(float[] values)
            {
                var s = hip.Allocate(values.Length, zeroed: false);
                owned.Add(s);
                var usage = ComputeResources.GetMemoryUsage(device);
                Check(HipBackend.OnHost(s), $"{device}: a storage of {values.Length} floats past the limit lives in pinned system memory "
                                            + $"({usage.InUse:N0} bytes in use, a limit of {usage.Limit:N0})");
                hip.Upload(values, s);
                return s;
            }

            float[] a = Values(N), b = Values(N), w = Values(Cols * 9), gain = Values(Cols);
            Storage ha = Spilled(a), hb = Spilled(b), hw = Spilled(w), hg = Spilled(gain), hy = Spilled(new float[N]), hp = Spilled(new float[Rows * 9]);
            Check(ComputeResources.GetMemoryUsage(device).Offloaded > 0, $"{device}: the pinned blocks counted as offloaded");
            ComputeResources.GpuMemoryLimit = LimitPast(device, 64L << 10);   // room for the device-only counters a kernel over them may take
            float[] Down(Storage s, int n)
            {
                var values = new float[n];
                hip.Download(s, values);
                return values;
            }

            AssertClose(a, Down(ha, N), 0f, $"{device}: an upload and a download through pinned system memory");
            hip.Binary(BinaryOp.Add, ha, hb, hy, N);
            AssertClose([.. a.Zip(b, (x, y) => x + y)], Down(hy, N), 0f, $"{device}: an element-wise kernel over pinned system memory");
            hip.RmsNormAffine(ha, hg, hy, Rows, Cols, 1e-6f, 1f);
            var cy = cpu.Allocate(N, zeroed: false);
            var ca = cpu.Allocate(N, zeroed: false);
            var cg = cpu.Allocate(Cols, zeroed: false);
            var cw = cpu.Allocate(Cols * 9, zeroed: false);
            var cp = cpu.Allocate(Rows * 9, zeroed: false);
            cpu.Upload(a, ca);
            cpu.Upload(gain, cg);
            cpu.Upload(w, cw);
            cpu.RmsNormAffine(ca, cg, cy, Rows, Cols, 1e-6f, 1f);
            var expected = new float[N];
            cpu.Download(cy, expected);
            AssertClose(expected, Down(hy, N), 1e-4f, $"{device}: a row kernel over pinned system memory");
            hip.MatMul(ha, hw, hp, Rows, 9, Cols, false, false, 0f);
            cpu.MatMul(ca, cw, cp, Rows, 9, Cols, false, false, 0f);
            var product = new float[Rows * 9];
            cpu.Download(cp, product);
            AssertClose(product, Down(hp, Rows * 9), 1e-4f, $"{device}: the float32 product over pinned system memory");
            hip.Copy(ha, hy, N);
            AssertClose(a, Down(hy, N), 0f, $"{device}: a copy within pinned system memory");
            hip.Fill(hy, N, 0.5f);
            Check(Down(hy, N).All(v => v == 0.5f), $"{device}: a fill of pinned system memory");
            foreach (var s in new[] { cy, ca, cg, cw, cp })
            {
                s.Release();
            }

            // Device-only storages (the kernels' atomics reach them): device memory while the limit has room for them, and
            // a failure naming them once it has none, never pinned system memory.
            ComputeResources.GpuMemoryLimit = LimitPast(device, 64L << 10);
            var counters = hip.AllocateDeviceOnly(4096, zeroed: true, "the completion counters");
            owned.Add(counters);
            Check(!HipBackend.OnHost(counters), $"{device}: the completion counters in device memory");
            ComputeResources.GpuMemoryLimit = LimitPast(device, 0);
            string? named = null;
            try
            {
                owned.Add(hip.AllocateDeviceOnly(4096, zeroed: true, "the completion counters"));
            }
            catch (ResourceLimitExceededException e)
            {
                named = e.Message;
            }

            Check(named?.Contains("the completion counters", StringComparison.Ordinal) == true,
                $"{device}: a full device fails the completion counters naming them, never system memory (got {named ?? "an allocation"})");

            // IDRAK_HIP_HIDE's offload: the hard cap as before, an allocation past the limit fails, never system memory.
            HipBackend.OffloadHidden = true;
            string? capped = null;
            try
            {
                var past = hip.Allocate(4096, zeroed: false);
                owned.Add(past);
                capped = HipBackend.OnHost(past) ? "pinned system memory" : "device memory past the limit";
            }
            catch (ResourceLimitExceededException)
            {
            }

            Check(capped is null, $"{device}: with IDRAK_HIP_HIDE's offload an allocation past the limit fails (it went to {capped})");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            ComputeResources.OffloadToHostMemory = offloading;
            HipBackend.OffloadHidden = hidden;
            foreach (var s in owned)
            {
                s.Release();
            }
        }
    }

    internal static void HipDeviceMatchesCpu(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var cpu = CpuBackend.Instance;
        var random = new Random(11);
        var owned = new List<Storage>();
        Storage Keep(Storage s)
        {
            owned.Add(s);
            return s;
        }

        float[] Values(int n, float low = -2f, float high = 2f) => [.. Enumerable.Range(0, n).Select(_ => low + random.NextSingle() * (high - low))];
        Storage On(Backend backend, float[] values)
        {
            var s = Keep(backend.Allocate(values.Length, zeroed: false));
            backend.Upload(values, s);
            return s;
        }

        float[] Read(Backend backend, Storage s, int n)
        {
            var values = new float[n];
            backend.Download(s, values);
            return values;
        }

        try
        {
            // Memory and copies (always on the device).
            int n = 4099;
            float[] a = Values(n), b = Values(n);
            var da = On(hip, a);
            AssertClose(a, Read(hip, da, n), 0f, "upload and download");
            var part = new float[100];
            hip.DownloadRange(da, 1000, part);
            AssertClose(a[1000..1100], part, 0f, "download of a range");
            var zeros = Keep(hip.Allocate(n, zeroed: true));
            Check(Read(hip, zeros, n).All(v => v == 0f), "zeroed allocation");
            hip.Fill(zeros, n, 2.5f);
            Check(Read(hip, zeros, n).All(v => v == 2.5f), "fill");
            hip.Copy(da, zeros, n);
            AssertClose(a, Read(hip, zeros, n), 0f, "copy");
            long before = Idrak.Abstraction.Operations.Kernels.HostCalls(hip);
            var block = Keep(hip.Allocate(64 * 40, zeroed: true));
            hip.Copy2D(da, 7, 50, block, 3, 40, 30, 33, accumulate: false);
            var expected = new float[64 * 40];
            for (int r = 0; r < 30; r++)
            {
                Array.Copy(a, 7 + r * 50, expected, 3 + r * 40, 33);
            }

            AssertClose(expected, Read(hip, block, 64 * 40), 0f, "strided copy");
            Check(Idrak.Abstraction.Operations.Kernels.HostCalls(hip) == before, "memory and copies took no host fallback");

            // The kernels against the CPU (or the host fallback, when they are unavailable: same results either way). The
            // operations on GCN kernels (rows and element-wise) are counted apart: with the kernels loaded, none of them may
            // take the host fallback; the others still do until their kernels land.
            bool kernels = ((IKernelAvailability)hip).KernelsUnavailable() is null;
            Console.WriteLine($"    {device}: kernels {(kernels ? "loaded" : $"unavailable ({hip.KernelsUnavailableReason})")}");
            long wiredFallbacks = 0;
            var wiredNames = new List<string>();
            void Wired(string what, Action run)
            {
                long start = Idrak.Abstraction.Operations.Kernels.HostCalls(hip);
                run();
                long taken = Idrak.Abstraction.Operations.Kernels.HostCalls(hip) - start;
                wiredFallbacks += taken;
                if (taken > 0)
                {
                    wiredNames.Add(what);
                }
            }

            var db = On(hip, b);
            var ca = On(cpu, a);
            var cb = On(cpu, b);
            void Compare(string what, Action<Backend, Storage, Storage, Storage> op, float tolerance = 1e-5f)
            {
                var hy = On(hip, Values(n));
                var cy = On(cpu, Read(hip, hy, n));
                Wired(what, () => op(hip, da, db, hy));
                op(cpu, ca, cb, cy);
                AssertClose(Read(cpu, cy, n), Read(hip, hy, n), tolerance, what);
            }

            foreach (var op in new[] { BinaryOp.Add, BinaryOp.Sub, BinaryOp.Mul, BinaryOp.Maximum, BinaryOp.Minimum })
            {
                Compare($"{op}", (k, x, y, z) => k.Binary(op, x, y, z, n));
            }

            foreach (var op in new[] { UnaryOp.Relu, UnaryOp.Sigmoid, UnaryOp.Tanh, UnaryOp.Square, UnaryOp.Abs, UnaryOp.Exp, UnaryOp.Sign })
            {
                Compare($"{op}", (k, x, _, z) => k.Unary(op, x, z, n), 1e-4f);
            }

            Compare("axpy", (k, x, _, z) => k.Axpy(x, z, n, 0.75f));
            Compare("affine", (k, x, _, z) => k.Affine(x, z, n, -1.25f, 0.5f));
            Compare("multiply-add", (k, x, y, z) => k.MulAdd(x, y, z, n));
            Compare("row vector", (k, x, y, z) => k.AddRowVector(x, y, z, n / 17, 17));

            int rows = 5, cols = 515;
            float[] x2 = Values(rows * cols), gain = Values(cols);
            var hx = On(hip, x2);
            var hg = On(hip, gain);
            var hy2 = Keep(hip.Allocate(rows * cols, zeroed: true));
            var hinv = Keep(hip.Allocate(rows, zeroed: true));
            var cy2 = Keep(cpu.Allocate(rows * cols, zeroed: true));
            var cinv = Keep(cpu.Allocate(rows, zeroed: true));
            Wired("RMS norm", () => hip.RmsNorm(hx, hy2, hinv, rows, cols, 1e-6f));
            cpu.RmsNorm(On(cpu, x2), cy2, cinv, rows, cols, 1e-6f);
            AssertClose(Read(cpu, cy2, rows * cols), Read(hip, hy2, rows * cols), 1e-4f, "RMS norm");
            AssertClose(Read(cpu, cinv, rows), Read(hip, hinv, rows), 1e-4f, "RMS norm scales");
            Wired("RMS norm with gain", () => hip.RmsNormAffine(hx, hg, hy2, rows, cols, 1e-6f, 1f));
            cpu.RmsNormAffine(On(cpu, x2), On(cpu, gain), cy2, rows, cols, 1e-6f, 1f);
            AssertClose(Read(cpu, cy2, rows * cols), Read(hip, hy2, rows * cols), 1e-4f, "RMS norm with gain");

            // A gain stored as bf16 (its words the CPU's, the same on both): read through its type in registers by its type's
            // own kernel (HipBackend.StoredOperands.cs), never its words as float bits, on the device (no host call).
            var cpuStoredGain = Keep(cpu.Allocate(Idrak.Abstraction.Types.BF16.Type, cols, zeroed: true));
            cpu.Copy(On(cpu, gain), cpuStoredGain, cols);
            float[] storedWords = Read(cpu, cpuStoredGain, cpuStoredGain.Length);
            var hipStoredGain = Keep(hip.Allocate(Idrak.Abstraction.Types.BF16.Type, cols, zeroed: true));
            hip.Upload(storedWords, hipStoredGain);
            Wired("RMS norm with a bf16 gain", () => hip.RmsNormAffine(hx, hipStoredGain, hy2, rows, cols, 1e-6f, 1f));
            cpu.RmsNormAffine(On(cpu, x2), cpuStoredGain, cy2, rows, cols, 1e-6f, 1f);
            AssertClose(Read(cpu, cy2, rows * cols), Read(hip, hy2, rows * cols), 1e-4f, "RMS norm with a bf16 gain");

            // The residual's addition and the norm over that bf16 gain (add_rms_norm_affine_f32's copy of its type), on the device.
            float[] residual = Values(rows * cols);
            var hipSum = Keep(hip.Allocate(rows * cols, zeroed: true));
            var cpuSum = Keep(cpu.Allocate(rows * cols, zeroed: true));
            Wired("an added RMS norm with a bf16 gain", () => hip.AddRmsNormAffine(hx, On(hip, residual), hipSum, hipStoredGain, hy2, rows, cols, 1e-6f, 1f));
            cpu.AddRmsNormAffine(On(cpu, x2), On(cpu, residual), cpuSum, cpuStoredGain, cy2, rows, cols, 1e-6f, 1f);
            AssertClose(Read(cpu, cpuSum, rows * cols), Read(hip, hipSum, rows * cols), 0f, "an added RMS norm with a bf16 gain: the sum");
            AssertClose(Read(cpu, cy2, rows * cols), Read(hip, hy2, rows * cols), 1e-4f, "an added RMS norm with a bf16 gain");

            // A product by a B stored as bf16 (a recurrent layer's weights): its type's own product (matmul_stored_f32) on the
            // device, B read through its type in registers.
            const int Depth = 24, Outputs = 19;
            var cpuStoredB = Keep(cpu.Allocate(Idrak.Abstraction.Types.BF16.Type, Depth * Outputs, zeroed: true));
            cpu.Copy(On(cpu, Values(Depth * Outputs)), cpuStoredB, Depth * Outputs);
            var hipStoredB = Keep(hip.Allocate(Idrak.Abstraction.Types.BF16.Type, Depth * Outputs, zeroed: true));
            hip.Upload(Read(cpu, cpuStoredB, cpuStoredB.Length), hipStoredB);
            float[] left = Values(rows * Depth);
            var hipProduct = Keep(hip.Allocate(rows * Outputs, zeroed: true));
            var cpuProduct = Keep(cpu.Allocate(rows * Outputs, zeroed: true));
            Wired("a product by a bf16 B", () => hip.BatchedMatMul(On(hip, left), hipStoredB, hipProduct, 1, rows, Outputs, Depth, false, false, 0f));
            cpu.BatchedMatMul(On(cpu, left), cpuStoredB, cpuProduct, 1, rows, Outputs, Depth, false, false, 0f);
            AssertClose(Read(cpu, cpuProduct, rows * Outputs), Read(hip, hipProduct, rows * Outputs), 1e-4f, "a product by a bf16 B");

            // A convolution over bf16 filters with a bf16 bias: their type's implicit product on the device, the filters and
            // the bias read through the type in registers.
            var convolution = new Idrak.Abstraction.Devices.ConvGeometry(2, 4, 7, 6, 3, 3, 1, 1, 1, 1);
            const int ConvFilters = 6;
            int convWeights = ConvFilters * convolution.PatchSize, convInputs = 2 * 4 * 7 * 6, convOutputs = 2 * ConvFilters * convolution.OH * convolution.OW;
            var cpuFilters = Keep(cpu.Allocate(Idrak.Abstraction.Types.BF16.Type, convWeights, zeroed: true));
            cpu.Copy(On(cpu, Values(convWeights)), cpuFilters, convWeights);
            var hipFilters = Keep(hip.Allocate(Idrak.Abstraction.Types.BF16.Type, convWeights, zeroed: true));
            hip.Upload(Read(cpu, cpuFilters, cpuFilters.Length), hipFilters);
            var cpuConvBias = Keep(cpu.Allocate(Idrak.Abstraction.Types.BF16.Type, ConvFilters, zeroed: true));
            cpu.Copy(On(cpu, Values(ConvFilters)), cpuConvBias, ConvFilters);
            var hipConvBias = Keep(hip.Allocate(Idrak.Abstraction.Types.BF16.Type, ConvFilters, zeroed: true));
            hip.Upload(Read(cpu, cpuConvBias, cpuConvBias.Length), hipConvBias);
            float[] image = Values(convInputs);
            var hipConvolved = Keep(hip.Allocate(convOutputs, zeroed: true));
            var cpuConvolved = Keep(cpu.Allocate(convOutputs, zeroed: true));
            Wired("a convolution over bf16 filters and bias", () => hip.Convolution(On(hip, image), hipFilters, hipConvBias, hipConvolved, convolution, ConvFilters, 1,
                Idrak.Abstraction.Devices.ConvActivation.Relu));
            cpu.Convolution(On(cpu, image), cpuFilters, cpuConvBias, cpuConvolved, convolution, ConvFilters, 1, Idrak.Abstraction.Devices.ConvActivation.Relu);
            AssertClose(Read(cpu, cpuConvolved, convOutputs), Read(hip, hipConvolved, convOutputs), 1e-3f, "a convolution over bf16 filters and bias");

            // An LSTM step over bf16 weights: their type's step kernel on the device, the weights read through the type in
            // registers where the recurrent product uses them.
            const int Units = 70, Sequences = 2, Steps = 3;
            int recurrentWeights = Units * 4 * Units;
            var cpuRecurrent = Keep(cpu.Allocate(Idrak.Abstraction.Types.BF16.Type, recurrentWeights, zeroed: true));
            cpu.Copy(On(cpu, Values(recurrentWeights, -0.2f, 0.2f)), cpuRecurrent, recurrentWeights);
            var hipRecurrent = Keep(hip.Allocate(Idrak.Abstraction.Types.BF16.Type, recurrentWeights, zeroed: true));
            hip.Upload(Read(cpu, cpuRecurrent, cpuRecurrent.Length), hipRecurrent);
            float[] stepInput = Values(Sequences * Steps * 4 * Units), stepCell = Values(Sequences * Units), stepRows = Values(Sequences * Steps * Units);
            Storage hipCell = On(hip, stepCell), cpuCell = On(cpu, stepCell), hipRows = On(hip, stepRows), cpuRows = On(cpu, stepRows);
            Wired("an LSTM step over bf16 weights", () => Check(hip.LstmStep(On(hip, stepInput), hipRecurrent, hipCell, hipRows, null, null, 1, 0, Steps, Sequences, Units),
                "an LSTM step over bf16 weights: the device's step kernel runs"));
            cpu.LstmStep(On(cpu, stepInput), cpuRecurrent, cpuCell, cpuRows, null, null, 1, 0, Steps, Sequences, Units);
            AssertClose(Read(cpu, cpuRows, Sequences * Steps * Units), Read(hip, hipRows, Sequences * Steps * Units), 1e-4f, "an LSTM step over bf16 weights");
            AssertClose(Read(cpu, cpuCell, Sequences * Units), Read(hip, hipCell, Sequences * Units), 1e-4f, "an LSTM step over bf16 weights, its cell");

            // Those weights permuted into float32's Uᵀ (a recorded sequence's gradient): permute_f32's copy of their type on the
            // device, each read through the type, the CPU's values.
            var hipTransposed = Keep(hip.Allocate(recurrentWeights, zeroed: true));
            var cpuTransposed = Keep(cpu.Allocate(recurrentWeights, zeroed: true));
            Wired("bf16 weights permuted into float32", () => hip.Permute(hipRecurrent, hipTransposed, [4 * Units, Units], [1, 4 * Units], accumulate: false));
            cpu.Permute(cpuRecurrent, cpuTransposed, [4 * Units, Units], [1, 4 * Units], accumulate: false);
            AssertClose(Read(cpu, cpuTransposed, recurrentWeights), Read(hip, hipTransposed, recurrentWeights), 0f, "bf16 weights permuted into float32");

            // Every other kernel against the CPU: the same inputs on both, the outputs starting from the same values (for the
            // products' beta and the accumulating copies), every output compared.
            void Both(string what, float[][] inputs, int[] outputs, Action<Backend, Storage[]> op, float tolerance = 1e-4f, bool wired = false)
            {
                var hs = inputs.Select(v => On(hip, v)).Concat(outputs.Select(count => On(hip, Values(count)))).ToArray();
                var cs = inputs.Select(v => On(cpu, v)).Concat(outputs.Select((count, i) => On(cpu, Read(hip, hs[inputs.Length + i], count)))).ToArray();
                if (wired)
                {
                    Wired(what, () => op(hip, hs));
                }
                else
                {
                    op(hip, hs);
                }

                op(cpu, cs);
                for (int i = 0; i < outputs.Length; i++)
                {
                    AssertClose(Read(cpu, cs[inputs.Length + i], outputs[i]), Read(hip, hs[inputs.Length + i], outputs[i]), tolerance, $"{what} (output {i})");
                }
            }

            // Float32 products: few rows (as stored and transposed, with a bias), the tiled product in every transposition
            // with beta, batches.
            foreach (var (pm, pn, pk) in new[] { (3, 300, 257), (70, 45, 33), (1, 513, 129) })
            {
                foreach (bool ta in new[] { false, true })
                {
                    foreach (bool tb in new[] { false, true })
                    {
                        float beta = ta ? 1f : 0f;
                        Both($"product {pm}x{pn}x{pk} transA={ta} transB={tb}", [Values(pm * pk), Values(pk * pn)], [pm * pn],
                            (k, s) => k.MatMul(s[0], s[1], s[2], pm, pn, pk, ta, tb, beta), 1e-3f, wired: true);
                    }
                }
            }

            Both("batched product", [Values(3 * 17 * 5), Values(3 * 5 * 66)], [3 * 17 * 66], (k, s) => k.BatchedMatMul(s[0], s[1], s[2], 3, 17, 66, 5, false, true, 0f), wired: true);
            Both("product with a bias", [Values(4 * 300), Values(300 * 260), Values(260)], [4 * 260], (k, s) =>
            {
                if (!k.MatMulBias(s[0], s[1], s[2], s[3], 4, 260, 300))
                {
                    k.MatMul(s[0], s[1], s[3], 4, 260, 300, false, false, 0f);
                    k.AddRowVector(s[3], s[2], s[3], 4, 260);
                }
            }, 1e-3f, wired: true);

            // Rows: softmax and log-softmax, the masked softmax, layer norm with its statistics, GELU after a bias.
            int sr = 5, sc = 513;
            float[] logits = Values(sr * sc, -6f, 6f), mask = [.. Enumerable.Range(0, 2 * sc).Select(i => i % 4 == 0 ? -1e9f : random.NextSingle())];
            Both("softmax", [logits], [sr * sc], (k, s) => k.Softmax(s[0], s[1], sr, sc, false), wired: true);
            Both("log-softmax", [logits], [sr * sc], (k, s) => k.Softmax(s[0], s[1], sr, sc, true), wired: true);
            Both("masked softmax", [logits, mask], [sr * sc], (k, s) => k.ScaleMaskSoftmax(s[0], s[1], s[2], sr, sc, 2, 0.5f), wired: true);
            Both("scaled softmax without a mask", [logits], [sr * sc], (k, s) => k.ScaleMaskSoftmax(s[0], null, s[1], sr, sc, 1, 0.5f), wired: true);
            Both("layer norm, training", [logits, Values(sc), Values(sc)], [sr * sc, 2 * sr], (k, s) => k.LayerNormTrain(s[0], s[1], s[2], s[3], s[4], sr, sc, 1e-5f), wired: true);
            Both("layer norm", [logits, Values(sc), Values(sc)], [sr * sc], (k, s) => k.LayerNormFused(s[0], s[1], s[2], s[3], sr, sc, 1e-5f), wired: true);

            // Layer norm's gradients over one chunk of rows and over three (partials folded in chunk order), dgamma alone too.
            foreach (int lr in new[] { 5, 130 })
            {
                int lc = 300;
                float[] lx = Values(lr * lc), lgamma = Values(lc), lbeta = Values(lc), ldy = Values(lr * lc);
                var cstats = Keep(cpu.Allocate(2 * lr, zeroed: true));
                cpu.LayerNormTrain(On(cpu, lx), On(cpu, lgamma), On(cpu, lbeta), Keep(cpu.Allocate(lr * lc, zeroed: true)), cstats, lr, lc, 1e-5f);
                float[] stats = Read(cpu, cstats, 2 * lr);
                Both($"layer norm gradients, {lr} rows", [lx, lgamma, ldy, stats], [lr * lc, lc, lc],
                    (k, s) => k.LayerNormBackward(s[0], s[1], s[2], s[3], s[4], s[5], s[6], lr, lc), 1e-3f, wired: true);
                Both($"layer norm gradients, {lr} rows, dgamma alone", [lx, lgamma, ldy, stats], [lc],
                    (k, s) => k.LayerNormBackward(s[0], s[1], s[2], s[3], null, s[4], null, lr, lc), 1e-3f, wired: true);
            }

            Both("GELU after a bias", [logits, Values(sc)], [sr * sc], (k, s) => k.BiasGelu(s[0], s[1], s[2], sr * sc, sc), wired: true);
            // The best k through the tensor, as a search asks: its columns int32 words (the device's index type), on the
            // kernel; the values within float rounding and the columns equal to the CPU's. Float32 columns are not index
            // words, so the kernel leaves them to the host's path, which writes them as floats: the same as the CPU too.
            {
                using var topHip = Tensor.From(logits, [sr, sc], device);
                using var topCpu = Tensor.From(logits, [sr, sc], Device.Cpu);
                Tensor? topHipValues = null, topHipColumns = null;
                Wired("best k log-probabilities", () => (topHipValues, topHipColumns) = topHip.LogSoftmaxTopK(8));
                var (topCpuValues, topCpuColumns) = topCpu.LogSoftmaxTopK(8);
                using (topHipValues)
                using (topHipColumns)
                using (topCpuValues)
                using (topCpuColumns)
                {
                    AssertClose(topCpuValues.ToArray(), topHipValues!.ToArray(), 1e-4f, "best k log-probabilities (values)");
                    float[] hipColumns = topHipColumns!.ToArray(), cpuColumns = topCpuColumns.ToArray();
                    Check(hipColumns.SequenceEqual(cpuColumns), $"best k log-probabilities: the int32 columns as the CPU's ({string.Join(",", hipColumns.Take(8))}; the CPU {string.Join(",", cpuColumns.Take(8))})");
                }
            }

            Both("best k log-probabilities into float32 columns (the host's path)", [logits], [sr * 8, sr * 8], (k, s) => k.LogSoftmaxTopK(s[0], s[1], s[2], sr, sc, 8));
            foreach (var op in new[] { UnaryOp.Gelu, UnaryOp.GeluErf, UnaryOp.Silu, UnaryOp.Sqrt, UnaryOp.Sin, UnaryOp.Cos, UnaryOp.Sign, UnaryOp.Log })
            {
                Both($"{op}", [Values(1000, 0.01f, 4f)], [1000], (k, s) => k.Unary(op, s[0], s[1], 1000), wired: true);
            }

            // Attention over key ranges (grouped heads, two tables; with the log-sum-exp, then with an empty range, whose
            // log-sum-exp is -∞; a soft-cap; enough keys to split them), its strided form over packed rows, and over a cache up to
            // the device position (decoding and the tiled form with the log-sum-exp; a window, a soft-cap), all on the GCN kernels.
            int heads = 4, kvHeads = 2, rowsA = 9, keyRows = 37, dimA = 64;
            float[] q = Values(heads * rowsA * dimA), keysA = Values(kvHeads * keyRows * dimA), valuesA = Values(kvHeads * keyRows * dimA);
            float[] starts = [.. Enumerable.Range(0, 2 * rowsA).Select(i => (float)(i % 3))], ends = [.. Enumerable.Range(0, 2 * rowsA).Select(i => (float)(keyRows - i))];
            Both("attention over key ranges", [q, keysA, valuesA, starts, ends], [heads * rowsA * dimA, heads * rowsA],
                (k, s) => k.AttentionSpans(s[0], s[1], s[2], s[3], s[4], s[5], s[6], heads, kvHeads, heads / 2, rowsA, keyRows, dimA, 0.125f), wired: true);
            ends[4] = 1f;                                                                // row 4 of the first table: from key 1 to key 1
            Both("attention over key ranges, an empty one", [q, keysA, valuesA, starts, ends], [heads * rowsA * dimA],
                (k, s) => k.AttentionSpans(s[0], s[1], s[2], s[3], s[4], s[5], null, heads, kvHeads, heads / 2, rowsA, keyRows, dimA, 0.125f), wired: true);
            Both("attention over key ranges, soft-capped", [q, keysA, valuesA, starts, ends], [heads * rowsA * dimA],
                (k, s) => k.AttentionSpans(s[0], s[1], s[2], s[3], s[4], s[5], null, heads, kvHeads, heads / 2, rowsA, keyRows, dimA, 0.125f, new AttentionVariant(0, 5f)), wired: true);
            int longKeys = 1500;
            float[] spanStarts = [.. Enumerable.Range(0, 2).Select(i => (float)(3 * i))], spanEnds = [.. Enumerable.Range(0, 2).Select(i => (float)(longKeys - i))];
            Both("attention over key ranges, splits merged", [Values(2 * dimA), Values(2 * longKeys * dimA), Values(2 * longKeys * dimA), spanStarts, spanEnds],
                [2 * dimA, 2], (k, s) => k.AttentionSpans(s[0], s[1], s[2], s[3], s[4], s[5], s[6], 2, 2, 1, 1, longKeys, dimA, 0.125f), 1e-3f, wired: true);
            int sb = 2, sh = 2, skv = 1, sRows = 7, sd = 24, sPitch = (sh + 2 * skv) * sd;
            Both("attention over key ranges, strided", [Values(sb * sRows * sPitch), [.. Enumerable.Range(0, sb * sh * sRows).Select(i => (float)Math.Max(0, i % sRows - 2))],
                    [.. Enumerable.Range(0, sb * sh * sRows).Select(i => (float)(i % sRows + 1))]], [sb * sh * sRows * sd],
                (k, s) => k.AttentionSpansStrided(s[0], 0, s[0], sh * sd, s[0], (sh + skv) * sd, sPitch, sPitch, s[1], s[2], s[3], sb, sh, skv, 1, sRows, sd, 0.2f), wired: true);
            foreach (int rowsPerHead in new[] { 1, 12 })
            {
                Both($"attention over a cache, {rowsPerHead} rows", [Values(heads * rowsPerHead * dimA), Values(heads * 50 * dimA), Values(heads * 50 * dimA), [6f]],
                    [heads * rowsPerHead * dimA], (k, s) => k.AttentionDecode(s[0], s[1], s[2], s[3], s[4], heads, rowsPerHead, Math.Min(rowsPerHead, 4), 50, dimA, 0.125f),
                    wired: true);
            }

            Both("tiled attention over a cache with the log-sum-exp, a window and a soft-cap", [Values(heads * 8 * dimA), Values(heads * 50 * dimA), Values(heads * 50 * dimA), [20f]],
                [heads * 8 * dimA, heads * 8], (k, s) => k.AttentionTiled(s[0], s[1], s[2], s[3], s[4], s[5], heads, 8, 8, 50, dimA, 0.125f, new AttentionVariant(9, 4f)),
                wired: true);
            Both("decoding over a long cache, splits merged", [Values(heads * dimA), Values(heads * 2000 * dimA), Values(heads * 2000 * dimA), [1990f]],
                [heads * dimA], (k, s) => k.AttentionDecode(s[0], s[1], s[2], s[3], s[4], heads, 1, 1, 2000, dimA, 0.125f), 1e-3f, wired: true);
            int dimP = 37, capP = 40;

            // Gathers, the cache writes and mask, permutes and an accumulating strided copy, on the GCN kernels.
            // The float ids made int32 words on the device (index_words_f32) as the CPU reads them: fractions toward zero; -1,
            // the vocabulary and NaN outside the table, rows of zeros.
            float[] ids = [0f, 5f, 36f, 2f, 2.9f, -1f, 37f, float.NaN];
            Both("gather", [Values(37 * 13), ids], [ids.Length * 13], (k, s) => k.Gather(s[0], s[1], s[2], ids.Length, 13, 37), 0f, wired: true);
            Both("cache write", [Values(heads * 2 * dimA), [6f]], [heads * 50 * dimA], (k, s) => k.KeyValueWrite(s[0], s[2], s[1], heads, 2, 50, dimA), 0f, wired: true);
            Both("decoder mask", [[6f]], [3 * 50], (k, s) => k.DecoderMask(s[0], s[1], 3, 50), 0f, wired: true);
            Both("permute", [Values(2 * 3 * 4 * 5)], [120], (k, s) => k.Permute(s[0], s[1], [2, 4, 5, 3], [60, 5, 1, 20], accumulate: false), 0f, wired: true);
            Both("permute, adding", [Values(2 * 3 * 4 * 5)], [120], (k, s) => k.Permute(s[0], s[1], [2, 4, 5, 3], [60, 5, 1, 20], accumulate: true), wired: true);
            Both("strided copy, adding", [Values(200)], [200], (k, s) => k.Copy2D(s[0], 5, 13, s[1], 3, 20, 6, 9, accumulate: true), wired: true);

            // G5a: the element-wise operations with parameters, the rows of decoding and the decoding contracts.
            float[] mixed = Values(1000, -3f, 3f), condition = [.. Values(1000).Select((v, i) => i % 3 == 0 ? 0f : v)];
            Both("power", [Values(1000, 0.1f, 3f)], [1000], (k, s) => k.Pow(s[0], s[1], 1000, 1.5f), 1e-3f, wired: true);
            Both("cube of negative bases", [mixed], [1000], (k, s) => k.Pow(s[0], s[1], 1000, 3f), 1e-3f, wired: true);
            Both("clamp", [mixed], [1000], (k, s) => k.Clamp(s[0], s[1], 1000, -0.5f, 0.75f), 0f, wired: true);
            Both("leaky ReLU", [mixed], [1000], (k, s) => k.LeakyRelu(s[0], s[1], 1000, 0.1f), 0f, wired: true);
            Both("selection", [condition, mixed, Values(1000)], [1000], (k, s) => k.Where(s[0], s[1], s[2], s[3], 1000), 0f, wired: true);
            Both("inverse square root", [Values(1000, 0.1f, 4f)], [1000], (k, s) => k.InvSqrt(s[0], s[1], 1000, 1e-5f), wired: true);
            Both("a scalar added to every element", [[0.3f]], [1000], (k, s) => k.AddBroadcastScalar(s[0], s[1], 1000, -2f), wired: true);
            Both("a scalar added to one element", [[0.3f]], [1000], (k, s) => k.AxpyAt(s[0], s[1], 17, 0.5f), wired: true);
            for (int kind = 0; kind < 4; kind++)
            {
                int activation = kind;
                Both($"gated activation {kind}", [mixed, Values(1000)], [1000], (k, s) => k.GatedActivation(s[0], s[1], s[2], 1000, activation), wired: true);
            }

            float[] rowsX = Values(5 * 513, -4f, 4f);
            rowsX[513 + 7] = rowsX[513 + 9] = 50f;                                        // a tie: the first column
            Both("arg-max", [rowsX], [5], (k, s) => k.ArgMax(s[0], s[1], 5, 513), 0f, wired: true);
            Both("class match", [rowsX, Values(5 * 513)], [5], (k, s) => k.ClassMatch(s[0], s[1], s[2], 5, 513, 0.5f), 0f, wired: true);
            Both("residual addition and RMS norm", [rowsX, Values(5 * 513), Values(513)], [5 * 513, 5 * 513],
                (k, s) => k.AddRmsNormAffine(s[0], s[1], s[3], s[2], s[4], 5, 513, 1e-6f, 1f), wired: true);
            float[] ropeX = Values(6 * 40), ropeCos = Values(10 * 16), ropeSin = Values(10 * 16);
            Both("rotary embedding", [ropeX, ropeCos, ropeSin, [5f, 7f]], [6 * 40], (k, s) => k.Rope(s[0], s[4], s[1], s[2], s[3], 6, 3, 2, 40, 16, false, -1f), wired: true);
            Both("RMS norm and rotary embedding", [ropeX, Values(40), ropeCos, ropeSin, [5f, 7f]], [6 * 40],
                (k, s) => k.RmsNormRope(s[0], s[1], s[2], s[3], s[4], s[5], 6, 40, 1e-6f, 0f, 3, 2, 16, true), wired: true);
            Both("one-hot (ids outside the classes: rows of zeros)", [[0f, 12f, 5f, 3f, -1f, 13f, float.NaN]], [7 * 13], (k, s) => k.OneHot(s[0], s[1], 7, 13), 0f,
                wired: true);
            Both("history push", [[17f, 4f], [12f]], [2 * 5], (k, s) => k.HistoryPush(s[0], s[2], s[1], 2, 5), 0f, wired: true);
            Both("repetition penalties", [Values(2 * 310, -4f, 4f), [12, 40, 299, 12, 350, 7, 40, 12, 3, -1, 3, 3, 250, 0, 9, 3], [11f]], [2 * 300],
                (k, s) => k.PenalizeRows(s[0], s[3], s[1], s[2], 2, 300, 310, 5, 8, 6, 1.3f, 0.2f, 0.1f), wired: true);

            // Rows of different lengths over a float32 cache, and packed sequences (IRowAttentionBackend,
            // ISegmentedAttentionBackend): on the kernels, never the host.
            float[] rowStarts = [0f, 5f, 40f, 2f, 31f, 33f];
            Both("attention over rows of different lengths", [Values(heads * 3 * dimP), Values(heads * capP * dimP), Values(heads * capP * dimP), [30f], rowStarts],
                [heads * 3 * dimP], (k, s) => k.AttentionRows(s[0], s[1], s[2], s[3], s[5], s[4], heads, 2, 3, 3, capP, dimP, 0.15f, new AttentionVariant(9, 4f)), wired: true);
            float[] packedStarts = [0, 0, 0, 3, 3, 3, 3, 7, 7, 0, 0, 2, 2, 2, 2, 2, 2, 2], packedEnds = [3, 3, 3, 7, 7, 7, 7, 9, 9, 2, 2, 9, 9, 9, 9, 9, 9, 9];
            Both("attention over packed sequences", [Values(heads * 9 * 24), Values(heads * 9 * 24), Values(heads * 9 * 24), packedStarts, packedEnds], [heads * 9 * 24, heads * 9],
                (k, s) => k.AttentionSegmented(s[0], s[1], s[2], s[5], s[6], s[3], s[4], heads, 2, 9, 9, 24, 0.2f, new AttentionVariant(3, 5f)), wired: true);
            Check(hip.SupportsAttentionRows(dimP) && hip.SupportsSegmentedAttention(dimP), "HIP answers for rows and packed sequences as the CPU does");
            // Training (plan 35, G5b): the backward passes, the optimizers and the reductions on the GCN kernels.
            int tn = 3001;
            float[] tx = Values(tn), tdy = Values(tn), tpos = Values(tn, 0.1f, 3f);
            foreach (var op in new[] { UnaryOp.Sigmoid, UnaryOp.Tanh, UnaryOp.Relu, UnaryOp.Square, UnaryOp.Abs, UnaryOp.Exp, UnaryOp.Gelu, UnaryOp.GeluErf, UnaryOp.Sin, UnaryOp.Cos, UnaryOp.Silu })
            {
                var cyo = Keep(cpu.Allocate(tn, zeroed: true));
                cpu.Unary(op, On(cpu, tx), cyo, tn);
                Both($"{op} gradient", [tx, Read(cpu, cyo, tn), tdy], [tn], (k, s) => k.UnaryBackward(op, s[0], s[1], s[2], s[3], tn), wired: true);
            }

            foreach (var op in new[] { UnaryOp.Log, UnaryOp.Sqrt })
            {
                var cyo = Keep(cpu.Allocate(tn, zeroed: true));
                cpu.Unary(op, On(cpu, tpos), cyo, tn);
                Both($"{op} gradient", [tpos, Read(cpu, cyo, tn), tdy], [tn], (k, s) => k.UnaryBackward(op, s[0], s[1], s[2], s[3], tn), wired: true);
            }

            Both("maximum gradient", [tx, tdy], [tn, tn], (k, s) => k.ExtremumBackward(BinaryOp.Maximum, s[0], s[1], s[1], s[2], s[3], tn), 0f, wired: true);
            Both("minimum gradient, a alone", [tx, tdy], [tn], (k, s) => k.ExtremumBackward(BinaryOp.Minimum, s[0], s[1], s[1], s[2], null, tn), 0f, wired: true);
            Both("power gradient", [tpos, tdy], [tn], (k, s) => k.PowBackward(s[0], s[1], s[2], tn, 2.5f), 1e-3f, wired: true);
            Both("clamp gradient", [tx, tdy], [tn], (k, s) => k.ClampBackward(s[0], s[1], s[2], tn, -1f, 0.5f), 0f, wired: true);
            Both("leaky ReLU gradient", [tx, tdy], [tn], (k, s) => k.LeakyReluBackward(s[0], s[1], s[2], tn, 0.1f), 0f, wired: true);
            Both("selection gradient", [tx, tdy], [tn, tn], (k, s) => k.WhereBackward(s[0], s[1], s[2], s[3], tn), 0f, wired: true);
            foreach (int kind in new[] { 0, 1, 2, 3 })
            {
                Both($"gated activation gradient, kind {kind}", [tx, tdy, Values(tn)], [tn, tn], (k, s) => k.GatedActivationBackward(s[0], s[1], s[2], s[3], s[4], tn, kind, 3), 1e-3f, wired: true);
            }

            Both("softmax gradient", [Values(sr * sc, 0f, 0.01f), Values(sr * sc)], [sr * sc], (k, s) => k.SoftmaxBackward(s[0], s[1], s[2], sr, sc, false), wired: true);
            Both("log-softmax gradient", [Values(sr * sc, -6f, -1f), Values(sr * sc)], [sr * sc], (k, s) => k.SoftmaxBackward(s[0], s[1], s[2], sr, sc, true), 1e-3f, wired: true);
            Both("RMS norm gradient", [Values(sr * sc), Values(sr * sc), Values(sr, 0.5f, 2f)], [sr * sc], (k, s) => k.RmsNormBackward(s[0], s[1], s[2], s[3], sr, sc), 1e-3f, wired: true);
            Both("SGD with momentum", [Values(tn)], [tn, tn], (k, s) => k.SgdStep(s[1], s[0], s[2], tn, 0.1f, 0.9f), wired: true);
            Both("Adam", [Values(tn), Values(tn, 0f, 0.01f)], [tn, tn], (k, s) => k.AdamStep(s[2], s[0], s[3], s[1], tn, 1e-3f, 0.9f, 0.999f, 1e-8f), 1e-3f, wired: true);
            Both("dropout", [tx], [tn], (k, s) => k.Dropout(s[0], s[1], tn, 0.3f, 99u), 0f, wired: true);
            Both("dropout gradient", [tx], [tn], (k, s) => k.DropoutBackward(s[0], s[1], tn, 0.3f, 99u), 0f, wired: true);
            Both("residual and dropout", [tx, tdy], [tn], (k, s) => k.AddDropout(s[0], s[1], s[2], tn, 0.3f, 99u), 0f, wired: true);
            Both("clipping factor", [[16f]], [1], (k, s) => k.ClipFactor(s[0], s[1], 2f), wired: true);
            Both("sums of rows", [Values(7 * 300)], [300], (k, s) => k.SumRows(s[0], s[1], 7, 300), wired: true);
            Both("sums of 300 rows (chunks folded)", [Values(300 * 77)], [77], (k, s) => k.SumRows(s[0], s[1], 300, 77), 1e-3f, wired: true);
            Both("sum", [Values(70_000)], [1], (k, s) => k.Sum(s[0], s[1], 70_000, 0.5f), 1e-3f, wired: true);
            Both("sum of squares", [Values(70_000)], [1], (k, s) => k.SumSquares(s[0], s[1], 70_000), 1e-3f, wired: true);
            Both("sum along an axis", [Values(3 * 9 * 13)], [3 * 13], (k, s) => k.SumAxis(s[0], s[1], 3, 9, 13, 0.5f, false), 1e-3f, wired: true);
            Both("sum along the last axis", [Values(4 * 300)], [4], (k, s) => k.SumAxis(s[0], s[1], 4, 300, 1, 1f, true), 1e-3f, wired: true);
            Both("broadcast along an axis", [Values(3 * 13)], [3 * 9 * 13], (k, s) => k.BroadcastAxis(s[0], s[1], 3, 9, 13, 0.5f), wired: true);
            float[] embedIds = [.. Enumerable.Range(0, 300).Select(i => (float)(i * 7 % 37))];
            Both("scatter-add", [Values(300 * 13), embedIds], [37 * 13], (k, s) => k.ScatterAdd(s[0], s[1], s[2], 300, 13, 37), 1e-3f, wired: true);
            foreach (var (no, ng, ni) in new[] { (3, 4, 50), (2, 2, 9000) })
            {
                int gn = no * ng * ni;
                Both($"group statistics {no}x{ng}x{ni}", [Values(gn)], [ng, ng, ng], (k, s) => k.NormStats(s[0], s[1], s[2], s[3], no, ng, ni, 1e-5f), 1e-3f, wired: true);
                Both($"group sums {no}x{ng}x{ni}", [Values(gn), Values(gn)], [ng, ng], (k, s) => k.GroupReduce(s[0], s[1], s[2], s[3], no, ng, ni), 1e-3f, wired: true);
                Both($"normalization {no}x{ng}x{ni}", [Values(gn), Values(ng), Values(ng, 0.5f, 2f)], [gn], (k, s) => k.NormApply(s[0], s[1], s[2], s[3], no, ng, ni), 1e-3f, wired: true);
                Both($"normalization gradient {no}x{ng}x{ni}", [Values(gn), Values(gn), Values(ng), Values(ng), Values(ng, 0.5f, 2f)], [gn],
                    (k, s) => k.NormBackward(s[0], s[1], s[2], s[3], s[4], s[5], no, ng, ni), 1e-3f, wired: true);
                Both($"group scale and shift {no}x{ng}x{ni}", [Values(gn), Values(ng), Values(ng)], [gn], (k, s) => k.GroupScaleShift(s[0], s[1], s[2], s[3], gn, ng, ni, true), 1e-3f, wired: true);
            }

            Both("weight norm", [Values(5, 0.5f, 2f), Values(5 * 300)], [5 * 300], (k, s) => k.WeightNorm(s[0], s[1], s[2], 5, 300), 1e-3f, wired: true);
            Both("weight norm gradient", [Values(5, 0.5f, 2f), Values(5 * 300), Values(5 * 300)], [5, 5 * 300],
                (k, s) => k.WeightNormBackward(s[0], s[1], s[2], s[3], s[4], 5, 300), 1e-3f, wired: true);
            Both("fused AdamW", [Values(5000), Values(300), Values(5000, 0f, 0.01f), Values(300, 0f, 0.01f)], [5000, 5000, 300, 300], (k, s) =>
            {
                IDisposable? fused = null;
                var tensors = new (Storage, Storage, Storage, Storage, int)[] { (s[4], s[0], s[5], s[2], 5000), (s[6], s[1], s[7], s[3], 300) };
                if (!k.FusedAdamW(tensors, ref fused, 1f, 1e-3f, 0.99f, 0.9f, 0.999f, 1e-8f, false))
                {
                    throw new InvalidOperationException("no fused AdamW");
                }

                fused?.Dispose();
            }, 1e-3f, wired: true);

            // The attention gradients: tiled over a cache (a window and a soft-cap) and over key ranges (grouped heads).
            float[] aq = Values(heads * 8 * dimA), ak = Values(heads * 50 * dimA), av = Values(heads * 50 * dimA), ady = Values(heads * 8 * dimA);
            var cOut = Keep(cpu.Allocate(heads * 8 * dimA, zeroed: true));
            var cLse = Keep(cpu.Allocate(heads * 8, zeroed: true));
            var tiled = new AttentionVariant(5, 4f);
            cpu.AttentionTiled(On(cpu, aq), On(cpu, ak), On(cpu, av), On(cpu, [0f]), cOut, cLse, heads, 8, 8, 50, dimA, 0.125f, tiled);
            Both("tiled attention gradients", [aq, ak, av, Read(cpu, cOut, heads * 8 * dimA), Read(cpu, cLse, heads * 8), ady],
                [heads * 8 * dimA, heads * 50 * dimA, heads * 50 * dimA],
                (k, s) => k.AttentionTiledBackward(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], heads, 8, 8, 50, dimA, 0.125f, tiled), 1e-3f, wired: true);
            var sOut = Keep(cpu.Allocate(heads * rowsA * dimA, zeroed: true));
            var sLse = Keep(cpu.Allocate(heads * rowsA, zeroed: true));
            cpu.AttentionSpans(On(cpu, q), On(cpu, keysA), On(cpu, valuesA), On(cpu, starts), On(cpu, ends), sOut, sLse, heads, kvHeads, heads / 2, rowsA, keyRows, dimA, 0.125f);
            Both("attention gradients over key ranges", [q, keysA, valuesA, starts, ends, Read(cpu, sOut, heads * rowsA * dimA), Read(cpu, sLse, heads * rowsA), Values(heads * rowsA * dimA)],
                [heads * rowsA * dimA, kvHeads * keyRows * dimA, kvHeads * keyRows * dimA],
                (k, s) => k.AttentionSpansBackward(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], heads, kvHeads, heads / 2, rowsA, keyRows, dimA, 0.125f),
                1e-3f, wired: true);

            // G5a's rest: the float32 products of one input, the norm and rotation of queries and keys and of the attention
            // heads (NormRopeHeads true with the kernels, as on CUDA), and the sampler on each of its paths.
            Both("three float32 products of one input, two with a bias", [Values(3 * 70), Values(70 * 130), Values(70 * 67), Values(70 * 200), Values(130), Values(200)],
                [3 * 130, 3 * 67, 3 * 200], (k, s) => k.MatMulMany(s[0], 3, 70, [(s[1], s[4], s[6], 130), (s[2], null, s[7], 67), (s[3], s[5], s[8], 200)]), 1e-3f, wired: true);
            Both("RMS norm and rotary embedding of queries and keys", [ropeX, Values(40), Values(2 * 40), Values(40), ropeCos, ropeSin, [5f, 7f]], [6 * 40, 2 * 40],
                (k, s) => k.RmsNormRopePair(s[0], s[1], s[7], 6, 1e-6f, 0f, 3, s[2], s[3], s[8], 2, 1e-5f, 1f, 1, s[4], s[5], s[6], 40, 2, 16, false), wired: true);
            {
                // A decoding step (one sequence, one step): 4 query heads over 2 key/value heads of 40, keys and values
                // into a cache of 8 rows at row 3; the CPU's steps: the norms with rotation, then the cache writes.
                const int Heads = 4, Kv = 2, Dim = 40, Cache = 8;
                bool ran = true;
                float[][] headsInputs = [Values(Heads * Dim), Values(Kv * Dim), Values(Kv * Dim), Values(Dim), Values(Dim), ropeCos, ropeSin, [5f], [3f]];
                var hs = headsInputs.Select(v => On(hip, v)).Concat([On(hip, Values(Heads * Dim)), On(hip, Values(Kv * Cache * Dim)), On(hip, Values(Kv * Cache * Dim))]).ToArray();
                var cs = headsInputs.Select(v => On(cpu, v)).Concat(Enumerable.Range(9, 3).Select(i => On(cpu, Read(hip, hs[i], i == 9 ? Heads * Dim : Kv * Cache * Dim)))).ToArray();
                Wired("queries, keys and values into a float32 cache", () => ran = hip.NormRopeHeads(hs[0], hs[1], hs[2], 1, 1, Heads, Kv, Dim, hs[3], 1e-6f,
                    0f, hs[4], 1e-5f, 1f, hs[5], hs[6], hs[7], 16, false, hs[9], hs[10], hs[11], hs[8], Cache, Dim));
                Check(ran == kernels, $"NormRopeHeads (float32 cache): {ran} on HIP, {kernels} expected (the kernel with the kernels loaded)");
                var normalized = Keep(cpu.Allocate(Kv * Dim, zeroed: false));
                cpu.RmsNormRope(cs[0], cs[3], cs[5], cs[6], cs[7], cs[9], Heads, Dim, 1e-6f, 0f, Heads, 1, 16, false);
                cpu.RmsNormRope(cs[1], cs[4], cs[5], cs[6], cs[7], normalized, Kv, Dim, 1e-5f, 1f, Kv, 1, 16, false);
                cpu.KeyValueWrite(normalized, cs[10], cs[8], Kv, 1, Cache, Dim);
                cpu.KeyValueWrite(cs[2], cs[11], cs[8], Kv, 1, Cache, Dim);
                if (ran)
                {
                    AssertClose(Read(cpu, cs[9], Heads * Dim), Read(hip, hs[9], Heads * Dim), 1e-4f, "NormRopeHeads: queries");
                    foreach (var (index, tensor) in new[] { (10, "keys"), (11, "values") })
                    {
                        AssertClose(Read(cpu, cs[index], Kv * Cache * Dim), Read(hip, hs[index], Kv * Cache * Dim), 1e-4f, $"NormRopeHeads: {tensor}");
                    }
                }
            }

            // The sampler: the whole row with top-p and min-p, top-k 40 over the candidates, greedy rows; two steps each, the
            // tokens and alternatives the CPU's, the probabilities within the tolerance.
            foreach (var (vocabulary, topK, topP, minP) in new[] { (3000, 0, 0.9f, 0.05f), (9000, 40, 0.95f, 0.02f), (9000, 1, 1f, 0f) })
            {
                float[] samplerLogits = Values(4 * vocabulary, -6f, 6f);
                samplerLogits[vocabulary + 77] = float.PositiveInfinity;                               // a row of +∞: its +∞ tokens alone
                string what = $"sampler over {vocabulary} tokens, top-k {topK}, top-p {topP}, min-p {minP}";
                // The ids int32 words (the device's index type, as TokenSampler's), read back as their words; float32 ids are
                // not index words, so the kernels leave them to the host's path, which writes them as floats.
                (float[] Ids, float[] Stats) Sample(Backend b, bool words = true)
                {
                    var ids = words ? Keep(b.Allocate(Idrak.Abstraction.Types.I32.Type, 4, zeroed: true)) : On(b, new float[4]);
                    var (x, stats) = (On(b, samplerLogits), On(b, new float[2 * 4 * 13]));
                    var steps = new[] { On(b, [0f]), On(b, [1f]) };
                    foreach (var step in steps)
                    {
                        b.SampleRows(x, ids, stats, step, 4, vocabulary, vocabulary, 0, 0.8f, topK, topP, minP, 77u);
                    }

                    return (Read(b, ids, 4), Read(b, stats, 2 * 4 * 13));
                }

                var (cpuIds, cpuStats) = Sample(cpu);
                (float[] Ids, float[] Stats) onHip = ([], []);
                Wired(what, () => onHip = Sample(hip));
                static string Tokens(float[] words) => string.Join(' ', words.Select(BitConverter.SingleToInt32Bits));
                Check(onHip.Ids.Select(BitConverter.SingleToInt32Bits).SequenceEqual(cpuIds.Select(BitConverter.SingleToInt32Bits)),
                    $"{what}: int32 tokens {Tokens(onHip.Ids)}, the CPU's {Tokens(cpuIds)}");
                float[] cpuFloatIds = Sample(cpu, words: false).Ids, hipFloatIds = Sample(hip, words: false).Ids;
                Check(hipFloatIds.SequenceEqual(cpuFloatIds) && cpuFloatIds.Select(v => (int)v).SequenceEqual(cpuIds.Select(BitConverter.SingleToInt32Bits)),
                    $"{what}: float32 tokens (the host's path) {string.Join(' ', hipFloatIds)}, the CPU's {string.Join(' ', cpuFloatIds)}");
                for (int i = 0; i < cpuStats.Length; i++)
                {
                    bool id = i % 13 is 0 or 3 or 5 or 7 or 9 or 11;
                    Check(id ? onHip.Stats[i] == cpuStats[i] : MathF.Abs(onHip.Stats[i] - cpuStats[i]) <= 1e-3f * MathF.Max(1f, MathF.Abs(cpuStats[i])),
                        $"{what}: statistic {i % 13} of step {i / 52}, row {i / 13 % 4} is {onHip.Stats[i]}, the CPU's {cpuStats[i]}");
                }
            }

            // Convolution, pooling, resampling, CTC and the recurrent kernels (plan 35, G5c): the composed convolution runs on
            // HIP's patches, products and permutations; the depthwise one on its own kernels.
            var pg = new ConvGeometry(2, 3, 9, 8, 3, 2, 2, 1, 1, 1);
            var dg = pg with { DW = 2 };
            int pin = pg.N * pg.C * pg.H * pg.W, pout = pg.N * pg.C * pg.OH * pg.OW, patchCols = dg.Positions * dg.PatchSize;
            float[] px = Values(pin);
            Both("unfolded patches", [px], [patchCols], (k, s) => k.Im2Col(s[0], s[1], dg), 0f, wired: true);
            Both("folded patches", [Values(patchCols)], [pin], (k, s) => k.Col2Im(s[0], s[1], dg), 1e-4f, wired: true);
            Both("max pooling", [px], [pout, pout], (k, s) => k.MaxPool(s[0], s[1], s[2], pg), 0f, wired: true);
            var poolArg = Keep(cpu.Allocate(pout, zeroed: true));
            cpu.MaxPool(On(cpu, px), Keep(cpu.Allocate(pout, zeroed: true)), poolArg, pg);
            Both("max pooling gradient", [Values(pout), Read(cpu, poolArg, pout)], [pin], (k, s) => k.MaxPoolBackward(s[0], s[1], s[2], pg), 1e-5f, wired: true);
            foreach (bool countPad in new[] { true, false })
            {
                Both($"average pooling, padding counted {countPad}", [px], [pout], (k, s) => k.AvgPool(s[0], s[1], pg, countPad, pg.PadBottom, pg.PadRight), 1e-5f, wired: true);
                Both($"average pooling gradient, padding counted {countPad}", [Values(pout)], [pin], (k, s) => k.AvgPoolBackward(s[0], s[1], pg, countPad, pg.PadBottom, pg.PadRight),
                    1e-5f, wired: true);
            }

            Both("adaptive average pooling", [Values(3 * 7 * 5)], [3 * 3 * 4], (k, s) => k.AdaptiveAvgPool(s[0], s[1], 3, 7, 5, 3, 4), 1e-5f, wired: true);
            Both("adaptive average pooling gradient", [Values(3 * 3 * 4)], [3 * 7 * 5], (k, s) => k.AdaptiveAvgPoolBackward(s[0], s[1], 3, 7, 5, 3, 4), 1e-5f, wired: true);
            float[] ax = Values(3 * 7 * 5);
            Both("adaptive max pooling", [ax], [3 * 3 * 4, 3 * 3 * 4], (k, s) => k.AdaptiveMaxPool(s[0], s[1], s[2], 3, 7, 5, 3, 4), 0f, wired: true);
            var adaptiveArg = Keep(cpu.Allocate(3 * 3 * 4, zeroed: true));
            cpu.AdaptiveMaxPool(On(cpu, ax), Keep(cpu.Allocate(3 * 3 * 4, zeroed: true)), adaptiveArg, 3, 7, 5, 3, 4);
            Both("adaptive max pooling gradient", [Values(3 * 3 * 4), Read(cpu, adaptiveArg, 3 * 3 * 4)], [3 * 7 * 5],
                (k, s) => k.AdaptiveMaxPoolBackward(s[0], s[1], s[2], 3, 7, 5, 3, 4), 1e-5f, wired: true);
            foreach (var (mode, align) in new[] { (InterpolationMode.Nearest, false), (InterpolationMode.Bilinear, false), (InterpolationMode.Bilinear, true) })
            {
                float scaleH = align ? 4f / 8f : 5f / 9f, scaleW = align ? 6f / 3f : 7f / 4f;
                Both($"interpolation, {mode}{(align ? ", aligned" : "")}", [Values(2 * 5 * 7)], [2 * 9 * 4],
                    (k, s) => k.Interpolate2d(s[0], s[1], 2, 5, 7, 9, 4, mode, align, scaleH, scaleW), 1e-5f, wired: true);
                Both($"interpolation gradient, {mode}{(align ? ", aligned" : "")}", [Values(2 * 9 * 4)], [2 * 5 * 7],
                    (k, s) => k.Interpolate2dBackward(s[0], s[1], 2, 5, 7, 9, 4, mode, align, scaleH, scaleW), 1e-4f, wired: true);
            }

            float[] resizeCoefficients = [.. ResizeCoefficients(random, 7, 4, 3, false), .. ResizeCoefficients(random, 5, 3, 2, false)];
            Both("resampling with normalization", [Values(4 * 5 * 7, 0f, 1f), resizeCoefficients, [2f, -0.5f, 3f, 0.25f]], [4 * 3 * 4],
                (k, s) => k.ResizeNormalize(s[0], s[1], s[2], s[3], 4, 2, 5, 7, 3, 4, 3, 2, false), 1e-5f, wired: true);
            var cg = new ConvGeometry(2, 4, 9, 8, 3, 3, 1, 2, 1, 1) { DH = 2 };
            int cin = cg.N * cg.C * cg.H * cg.W;
            foreach (var (filters, groups) in new[] { (6, 1), (8, 2), (8, 4) })
            {
                int cout = cg.N * filters * cg.OH * cg.OW, cw = filters * (cg.C / groups) * cg.KH * cg.KW;
                string what = groups == cg.C ? "depthwise convolution" : $"convolution, {groups} group(s)";
                Both(what, [Values(cin), Values(cw), Values(filters)], [cout], (k, s) => k.Convolution(s[0], s[1], s[2], s[3], cg, filters, groups, ConvActivation.Silu), 1e-3f,
                    wired: true);
                Both($"{what}, input gradient", [Values(cout), Values(cw)], [cin], (k, s) => k.ConvolutionBackwardInput(s[0], s[1], s[2], cg, filters, groups), 1e-3f, wired: true);
                Both($"{what}, weight gradient", [Values(cin), Values(cout)], [cw], (k, s) => k.ConvolutionBackwardWeight(s[0], s[1], s[2], cg, filters, groups), 1e-3f, wired: true);
            }

            int[] ctcInputs = [9, 5, 9], ctcLengths = [3, 0, 4], ctcOffsets = [0, 3, 3];
            float[] ctcTargets = [1, 1, 2, 4, 2, 1, 2], ctcLogProbs = CtcLogProbs(random, 9 * 3, 5);
            Both("CTC loss", [ctcLogProbs, ctcTargets], [3], (k, s) => k.CtcLoss(s[0], s[1], s[2], ctcInputs, ctcLengths, ctcOffsets, 9, 3, 5, 0, false, true), 1e-3f, wired: true);
            Both("CTC gradient", [ctcLogProbs, ctcTargets, [0.5f, 1f, 2f]], [9 * 3 * 5],
                (k, s) => k.CtcLossBackward(s[0], s[1], s[2], s[3], ctcInputs, ctcLengths, ctcOffsets, 9, 3, 5, 0, false, true), 1e-3f, wired: true);
            const int Rb = 2, Rs = 3, Rh = 70;
            Both("LSTM cell", [Values(Rb * Rs * 4 * Rh), Values(Rb * 4 * Rh)], [Rb * Rh, Rb * Rh, Rb * Rs * Rh, Rb * Rs * 4 * Rh, Rb * Rs * Rh],
                (k, s) => k.LstmCell(s[0], s[1], s[2], s[3], s[4], s[5], s[6], 1, Rs, Rb, Rh), 1e-3f, wired: true);
            Both("GRU cell", [Values(Rb * Rs * 3 * Rh), Values(Rb * 3 * Rh), Values(Rh)], [Rb * Rh, Rb * Rs * Rh, Rb * Rs * 4 * Rh],
                (k, s) => k.GruCell(s[0], s[1], s[2], s[3], s[4], s[5], 1, Rs, Rb, Rh), 1e-3f, wired: true);
            Both("LSTM cell gradient", [Values(Rb * Rs * 4 * Rh, 0.05f, 0.95f), Values(Rb * Rs * Rh), Values(Rb * Rs * Rh), Values(Rb * Rh)], [Rb * Rh, Rb * Rs * 4 * Rh, Rb * 4 * Rh],
                (k, s) => k.LstmCellBackward(s[0], s[1], s[2], s[3], s[4], s[5], s[6], 1, 0, Rs, Rb, Rh), 1e-3f, wired: true);
            Both("GRU cell gradient", [Values(Rb * Rs * 4 * Rh, 0.05f, 0.95f), Values(Rb * Rs * Rh), Values(Rb * Rs * Rh)], [Rb * Rh, Rb * Rs * 3 * Rh, Rb * Rs * 3 * Rh, Rb * 3 * Rh],
                (k, s) => k.GruCellBackward(s[0], s[1], s[2], s[3], s[4], s[5], s[6], 1, 0, Rs, Rb, Rh), 1e-3f, wired: true);
            Both("LSTM step", [Values(Rb * Rs * 4 * Rh), Values(Rh * 4 * Rh, -0.2f, 0.2f)], [Rb * Rh, Rb * Rs * Rh, Rb * Rs * 4 * Rh, Rb * Rs * Rh], (k, s) =>
            {
                if (ReferenceEquals(k, hip))
                {
                    Check(k.LstmStep(s[0], s[1], s[2], s[3], s[4], s[5], 1, 0, Rs, Rb, Rh), "HIP runs the LSTM step on its kernel");
                    return;
                }

                var rows = StepRows(k, s[3], 0, Rs, Rb, Rh);
                var recurrent = k.Allocate(Rb * 4 * Rh, zeroed: true);
                var hidden = k.Allocate(Rb * Rh, zeroed: true);
                k.MatMul(rows, s[1], recurrent, Rb, 4 * Rh, Rh, false, false, 0f);
                k.LstmCell(s[0], recurrent, s[2], hidden, s[3], s[4], s[5], 1, Rs, Rb, Rh);
                rows.Release();
                recurrent.Release();
                hidden.Release();
            }, 1e-3f, wired: true);
            Both("GRU step gradient", [Values(Rb * Rs * 4 * Rh, 0.05f, 0.95f), Values(Rb * Rs * Rh), Values(Rb * Rs * Rh), Values(3 * Rh * Rh, -0.2f, 0.2f)],
                [Rb * Rh, Rb * Rs * 3 * Rh, Rb * Rs * 3 * Rh], (k, s) =>
                {
                    if (ReferenceEquals(k, hip))
                    {
                        Check(k.GruStepBackward(s[0], s[1], s[2], s[3], s[4], s[5], s[6], 1, 2, 0, Rs, Rb, Rh), "HIP runs the GRU step's gradient on its kernel");
                        return;
                    }

                    var rows = StepRows(k, s[6], 2, Rs, Rb, 3 * Rh);
                    var dStep = k.Allocate(Rb * 3 * Rh, zeroed: true);
                    k.MatMul(rows, s[3], s[4], Rb, Rh, 3 * Rh, false, false, 1f);
                    k.GruCellBackward(s[0], s[1], s[2], s[4], s[5], s[6], dStep, 1, 0, Rs, Rb, Rh);
                    rows.Release();
                    dStep.Release();
                }, 1e-3f, wired: true);

            Check(!kernels || wiredFallbacks == 0,
                $"with kernels, no row, element-wise, product, attention, shape, training, convolution, pooling, resampling, CTC or recurrent operation took the host fallback ({wiredFallbacks} calls did: {string.Join(", ", wiredNames)})");
            hip.Synchronize();
            if (!kernels)
            {
                // Unavailable kernels fail the test, unless the setting turned them off or no family handles the device's
                // target: then a skip, seen even with --failures-only, since a
                // run whose kernels never loaded is not a pass of the kernels.
                bool understood = HipBackend.KernelsSettingReason(Environment.GetEnvironmentVariable(HipBackend.KernelsVariable)) is not null
                                || HipBackend.TargetUnavailable(device.ToString(), hip.DeviceLimits.Architecture, out _, out _) is not null;
                Check(understood, $"{device}: kernels loaded, expected for its target {hip.DeviceLimits.Architecture}; unavailable: {hip.KernelsUnavailableReason}");
                Skip($"the kernels are unavailable ({hip.KernelsUnavailableReason}): memory, copies and the host fallback were checked against the CPU, the kernels were not");
            }
        }
        finally
        {
            foreach (var s in owned)
            {
                s.Release();
            }
        }
    }

    internal static void HipProfilerAndTelemetry(Device device)
    {
        if (FirstRun(nameof(HipProfilerAndTelemetry)))
        {
            Check(typeof(IKernelProfiler).IsAssignableFrom(typeof(HipBackend)), "HipBackend times its kernels (IKernelProfiler), so the profile's kernels probe and idrak profile take hip:N");
            Check(HipBackend.ProfileUnavailable("hip:0", "libamdhip64.so", []) is null, "a runtime with every event function: nothing to say");
            string? why = HipBackend.ProfileUnavailable("hip:0", "libamdhip64.so", ["hipEventCreate", "hipEventElapsedTime"]);
            Check(why is not null && why.Contains("hip:0 cannot time its kernels", StringComparison.Ordinal) && why.Contains("libamdhip64.so", StringComparison.Ordinal)
                  && why.Contains("hipEventCreate, hipEventElapsedTime", StringComparison.Ordinal), $"a runtime without events: the device, the runtime and what it lacks: {why}");
        }

        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var failures = new DeviceFailures("hip");
        var fallbacks = new HostFallbacks("hip");
        using var listening = Telemetry.Subscribe(failures);
        using var listeningFallbacks = Telemetry.Subscribe(fallbacks);

        // A host fallback says why the kernels are unavailable (what --verbose prints), when it is the first of its operation.
        var a = hip.Allocate(64, zeroed: true);
        var b = hip.Allocate(64, zeroed: true);
        try
        {
            hip.Copy2D(a, 0, 8, b, 0, 8, 8, 8, accumulate: true);
            hip.Synchronize();
        }
        finally
        {
            a.Release();
            b.Release();
        }

        string? off = ((IKernelAvailability)hip).KernelsUnavailable();
        var first = fallbacks.Events.FirstOrDefault(e => e.Operation == "Copy2D");
        Check(first.Operation is null || first.KernelsUnavailable == off, $"the host fallback's reason: {first.KernelsUnavailable ?? "(reported earlier in the run)"} / {off ?? "kernels available"}");

        if (hip.ProfileUnavailableReason is { } cannot)
        {
            Idrak.Diagnostics.GpuProfiler.Start(device);
            var none = Idrak.Diagnostics.GpuProfiler.Stop(device);
            Check(none.Count == 0 && failures.Events.Any(e => e.Operation == "profile" && e.Message == cannot), $"no events: nothing timed, and the telemetry says why: {cannot}");
            Skip($"the HIP runtime cannot time kernels ({cannot})");
        }

        HipBackend.GcnFunction fill;
        try
        {
            fill = hip.LoadGcn(GcnKernels.Fill);
        }
        catch (HipException e)
        {
            Check(failures.Events.Any(f => f.Message == e.Message), $"a refused code object reaches the telemetry: {e.Message}");
            Skip($"the runtime refused Idrak's GCN code object, so no launch was timed: {e.Message}");
            return;
        }

        const int Count = 1 << 20;
        var storage = hip.Allocate(Count, zeroed: false);
        try
        {
            hip.FillGcn(fill, storage, Count, 1f);                              // a launch outside the profile: not timed
            Idrak.Diagnostics.GpuProfiler.Start(device);
            Check(hip.Profiling, "profiling while the profiler runs");
            for (int i = 0; i < 3; i++)
            {
                hip.FillGcn(fill, storage, Count, i);
            }

            HipBackend.LabelNextLaunch("fill_f32 labelled", 2.0 * Count);
            hip.FillGcn(fill, storage, Count, 4f);
            var entries = Idrak.Diagnostics.GpuProfiler.Stop(device);
            Check(!hip.Profiling, "not profiling after the profiler stopped");
            var named = entries.FirstOrDefault(e => e.Name == "fill_f32");
            var labelled = entries.FirstOrDefault(e => e.Name == "fill_f32 labelled");
            Check(entries.Count == 2 && named is { Calls: 3, Milliseconds: > 0, Tflops: null } && labelled is { Calls: 1, Milliseconds: > 0, Tflops: > 0 },
                $"fill_f32 timed three times under its name and once under its label with its operations: {string.Join("; ", entries)}");
            Console.WriteLine($"    {device}: fill_f32 over {Count:N0} floats, {named!.Milliseconds / 3 * 1000:F1} µs a launch on the device");
        }
        finally
        {
            storage.Release();
            fill.Dispose();
        }
    }
}
