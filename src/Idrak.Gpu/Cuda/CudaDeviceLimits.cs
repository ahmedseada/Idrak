// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// What a CUDA device reports about itself (cuDeviceGetAttribute). Kernel shapes, the checks of what a kernel needs, and
/// every heuristic read these, never a card's name: a choice that cannot be derived from them is measured on the device
/// (CudaBackend.Tuning.cs). Values a driver does not report are 0.
/// </summary>
internal sealed record CudaDeviceLimits
{
    public required int ComputeMajor { get; init; }
    public required int ComputeMinor { get; init; }
    public required int Multiprocessors { get; init; }
    public required int WarpSize { get; init; }
    public required int MaxThreadsPerBlock { get; init; }
    public required int MaxThreadsPerMultiprocessor { get; init; }
    public int MaxBlocksPerMultiprocessor { get; init; }

    /// <summary>Shared memory a block may declare statically (bytes).</summary>
    public required int SharedPerBlock { get; init; }

    /// <summary>Shared memory a block may use when its kernel opts in (static + dynamic, bytes).</summary>
    public required int SharedPerBlockOptin { get; init; }

    public int SharedPerMultiprocessor { get; init; }
    public required int RegistersPerBlock { get; init; }
    public int RegistersPerMultiprocessor { get; init; }
    public int L2Bytes { get; init; }
    public int MemoryBusWidth { get; init; }
    public int ClockKhz { get; init; }
    public int MemoryClockKhz { get; init; }
    /// <summary>Whether the device runs cooperative launches (every block resident at once: grid barriers).</summary>
    public bool CooperativeLaunch { get; init; }

    public required int MaxGridY { get; init; }
    public required int MaxGridZ { get; init; }
    public long MemoryBytes { get; init; }

    /// <summary>Compute capability as one number (8.6 → 86): the one the backend uses (IDRAK_CUDA_HIDE's compute= may lower it).</summary>
    public int ComputeCapability => ComputeMajor * 10 + ComputeMinor;

    /// <summary>The compute capability the device itself reports, as one number (0 where none was read).</summary>
    public int ReportedCapability { get; init; }

    /// <summary>
    /// The PTX ISA the modules declare (<c>.version</c>, as one number: 9.3 → 93): the highest the installed driver
    /// JIT-compiles (<see cref="PtxProbe.Highest"/>), or a lower one IDRAK_CUDA_HIDE's ptx= names (as an older driver).
    /// </summary>
    public int PtxVersion { get; init; }

    /// <summary>The highest PTX ISA the installed driver JIT-compiles (as one number), whatever IDRAK_CUDA_HIDE says.</summary>
    public int DriverPtxVersion { get; init; }

    /// <summary>
    /// The target the modules declare (<c>.target sm_NN</c>, as one number): the compute capability, where the PTX ISA
    /// takes it, else the highest architecture below it that the ISA takes (<see cref="PtxProbe.Target"/>).
    /// </summary>
    public int Target { get; init; }

    /// <summary>
    /// The architecture-specific target a module declares when it uses instructions only such targets have (the block-scaled
    /// and float4 mma kinds, the float4 conversions, ldmatrix of packed 4- and 6-bit codes, setmaxnreg): the family target
    /// sm_NNf where the driver loads it here (<see cref="CudaFeatures.TargetFamily"/>: it names the least, loading on the
    /// family's later capabilities too), else sm_NNa (<see cref="CudaFeatures.TargetArch"/>), else null: no module uses such
    /// an instruction here and each takes its plainer path.
    /// </summary>
    public string? SpecificTarget => (Features & CudaFeatures.TargetFamily) != 0 ? $"sm_{ComputeCapability}f"
        : (Features & CudaFeatures.TargetArch) != 0 ? $"sm_{ComputeCapability}a" : null;

    /// <summary>
    /// The PTX features the library's kernels use here: those both the compute capability and the PTX ISA have
    /// (<see cref="FeaturesOf"/>), less any IDRAK_CUDA_HIDE names. A kernel that needs a feature is generated only where it
    /// is here; the path without it stays (the rows product, synchronous copies, launches one after another).
    /// </summary>
    public CudaFeatures Features { get; init; }

    /// <summary>What IDRAK_CUDA_HIDE took away (the device's name says it), or null.</summary>
    public string? Lowered { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "plain": every module's text is taken only as written and only where it is plain (PTX 6.0 and
    /// sm_50), as a driver that compiles nothing else would: each module's fallbacks run (proving them).
    /// </summary>
    public bool PlainOnly { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "loop.first": the token loop's lane runs the loop from its recording's first chunk, made before it
    /// (and before the measurement's first timed chunk), as before VK3L, where otherwise that first chunk runs a launch a
    /// step while the host makes the loop, and the loop runs the chunks after it (CudaBackend.Loop.cs: RunLoopLane).
    /// </summary>
    public bool LoopFromFirst { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "retime.alone": every undecided tie set used at a point of the pass takes its sample there, all of
    /// them timed by the one segment (as before VK3L), where otherwise only the first takes it and the others run their
    /// standing lane (PassRetimes.Alone).
    /// </summary>
    public bool RetimeTogether { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "group.each": a prompt's group whose lanes do not share x's rounding is refused, its caller running
    /// each product on its own and asking each lane again (as before VK3L), where otherwise the group runs each product by
    /// the lane it asked (CudaBackend.Many.cs: one use of a lane re-timed in the pass a product).
    /// </summary>
    public bool GroupRefusesMixed { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "sizes.whole": a rows product's size place whose measurement tied keeps the head to head's winner at
    /// that place alone (as before VK3L), where otherwise its tied values are re-timed with the sizes found after it
    /// (CudaBackend.Typed.cs: WholeSizes).
    /// </summary>
    public bool SizeTiesAlone { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "sizes.each": every few row count measures a rows product's first two size places for itself (as
    /// before), where otherwise the counts that run one kernel (3 rows the kernel of 4, 5 to 7 the kernel of 8) share
    /// them (CudaBackend.Typed.cs: SizeRows).
    /// </summary>
    public bool SizesEachRows { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "rows.lend": every few row count of a stored product (2 to TypedGemvRows' last) and every rows
    /// class past them measures its own route and sizes (as before; a weight whose measurement costs more than the work it
    /// tunes still lends its classes, RowsLending), where otherwise a count or class no measurement has reached takes the
    /// nearest measured one's within ComputeResources.TuningNeighbourOctaves (CudaBackend.Tuning.cs: NearestFewRowsLocked,
    /// NearestRowsLocked).
    /// </summary>
    public bool FewRowsOwn { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "sizes.joint": a rows product's lanes and warps are measured together, every pair (as before),
    /// where otherwise in two steps (CudaBackend.Typed.cs: TwoSteps).
    /// </summary>
    public bool SizesJoint { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "sizes.wide": a few rows' wide form (PtxKernels.RowsForm.Wide) is measured among the route's other
    /// lanes, each of its splits at sizes of its own (as before), where otherwise the other lanes are measured first and
    /// their winner and tie then against the wide form at the winner's split, at its words direct sibling's sizes
    /// (CudaBackend.Typed.cs: MeasureRouted, RoutedSizes).
    /// </summary>
    public bool WideOwnSizes { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "retime.replay": a replayed measurement's tie keeps the replay's head to head's winner (as before
    /// VK3L), where otherwise a decoding step's is re-timed in the real decoding step (StepRetimes, CudaBackend.Retime.cs)
    /// and a prompt's in the real pass (PassRetimes).
    /// </summary>
    public bool ReplayTiesAlone { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "retime.passes": a prompt's tie is re-timed by its uses' segments in the pass (PassRetimes, as
    /// before), where otherwise, in a text generator's prompt passes (Backend.PassBegins), it is re-timed over whole passes
    /// (StepRetimes): one lane a pass, the pass timed on the device. A prompt's lane timed by segments was kept where whole
    /// passes ran another of its tie clearly faster (VK3L).
    /// </summary>
    public bool PassTiesInSegments { get; init; }

    /// <summary>
    /// IDRAK_CUDA_HIDE's "settle.each": every replayed measurement settles the device's clocks before its timings (one right
    /// after another for at least a few ms of device time and two windows that agree, as before), where otherwise one right
    /// after another replays each graph once and the clocks are settled once, by the first after a pause
    /// (CudaBackend.Tuning.cs: ReplayWarm).
    /// </summary>
    public bool SettleEach { get; init; }

    /// <summary>
    /// The environment variable that runs a device as a lower one would (comma-separated): feature names
    /// (<see cref="FeatureNames"/>), compute=7.5 (a lower compute capability: its features only) and ptx=7.8 (a lower PTX
    /// ISA, as an older driver JIT-compiles: the features it has, the targets it takes) and plain (only the plain texts
    /// load, as written: every fallback runs); and the tuner's ways that have a fallback: loop.first (<see cref="LoopFromFirst"/>),
    /// retime.alone (<see cref="RetimeTogether"/>), group.each (<see cref="GroupRefusesMixed"/>), sizes.whole (<see cref="SizeTiesAlone"/>), sizes.each (<see cref="SizesEachRows"/>), sizes.joint (<see cref="SizesJoint"/>), sizes.wide (<see cref="WideOwnSizes"/>), retime.replay (<see cref="ReplayTiesAlone"/>), retime.passes (<see cref="PassTiesInSegments"/>) and settle.each (<see cref="SettleEach"/>).
    /// </summary>
    public const string HideVariable = "IDRAK_CUDA_HIDE";

    /// <summary>The names IDRAK_CUDA_HIDE takes, and the features each hides ("mma": every kind).</summary>
    public static IReadOnlyList<(string Name, CudaFeatures Feature)> FeatureNames { get; } =
    [
        ("pdl", CudaFeatures.DependentLaunch), ("cp.async", CudaFeatures.AsyncCopy), ("ldmatrix", CudaFeatures.LoadMatrix),
        ("mma.int8", CudaFeatures.MmaInt8), ("mma.bf16", CudaFeatures.MmaBFloat16), ("mma.f16", CudaFeatures.MmaHalf),
        ("mma.fp8", CudaFeatures.MmaFloat8), ("mma.fp4", CudaFeatures.MmaFloat4),
        ("mma", CudaFeatures.MmaInt8 | CudaFeatures.MmaBFloat16 | CudaFeatures.MmaHalf | CudaFeatures.MmaFloat8 | CudaFeatures.MmaFloat4),
        ("optin", CudaFeatures.SharedOptin), ("graphs", CudaFeatures.Graphs),
        ("target.a", CudaFeatures.TargetArch), ("target.f", CudaFeatures.TargetFamily), ("pragma", CudaFeatures.MmaThroughput),
        ("dp4a", CudaFeatures.Dot4), ("cvt.fp4", CudaFeatures.ConvertFloat4),
        ("movmatrix", CudaFeatures.MoveMatrix), ("cluster", CudaFeatures.Clusters), ("loop", CudaFeatures.GraphLoop),
        ("writers", CudaFeatures.XWriters), ("tile.gated", CudaFeatures.GatedTile), ("rows.words", CudaFeatures.RowsWords), ("rows.wide", CudaFeatures.RowsWide), ("rows.xshared", CudaFeatures.RowsXShared),
    ];

    /// <summary>
    /// The features of compute capability <paramref name="capability"/> under PTX ISA <paramref name="ptx"/> (both as one
    /// number), as the PTX ISA gives each instruction's least target and version: griddepcontrol sm_90 and 7.8, launched by
    /// cuLaunchKernelEx (a CUDA 12.0 driver, which takes PTX 8.0: a lower ISA runs as such a driver would); cp.async,
    /// mma.sync m16n8k32 int8, m16n8k16 bfloat16 and float16 (and the f16x2 / bf16x2 conversions) sm_80 and 7.0; ldmatrix
    /// sm_75 and 6.5; mma.sync m16n8k32 of float8 (e4m3, e5m2) sm_89 and 8.4; of float4 (e2m1, kind::f8f6f4) the
    /// architecture-specific sm_120a (compute 12.x) and 8.7; shared memory a kernel opts in to past its static limit
    /// compute 7.0 (where the device reports more than the static limit); recorded graphs a CUDA 11.4 driver
    /// (cuGraphInstantiateWithFlags), which takes PTX 7.4, on any capability; the architecture-specific target sm_NNa from
    /// compute 9.0 and PTX 8.0, the family target sm_NNf from compute 10.0 and PTX 8.8, each only where the driver also
    /// loads it (<see cref="PtxProbe.Specific"/>: the ISA's least for each architecture is the driver's to say); PTX 9.3's
    /// pragma "mma_throughput" in a kernel that issues mma.sync (compute 8.0); dp4a compute 6.1 and PTX 5.0; the float4
    /// pairs' conversion to bfloat16 pairs (cvt.rn.bf16x2.e2m1x2) compute 10.0 and PTX 9.2, in an architecture-specific
    /// module (so only where one loads); movmatrix sm_75 and 7.8; thread block clusters (.reqnctapercluster, mapa,
    /// ld.shared::cluster: sm_90 and 7.8; barrier.cluster's .release and .acquire, which the combine takes: 8.0) sm_90 and
    /// 8.0; conditional graph nodes (the token loop) a CUDA 12.3 driver, which takes PTX 8.3, on any capability.
    /// </summary>
    public static CudaFeatures FeaturesOf(int capability, int ptx, bool optin) =>
        (capability >= 90 && ptx >= 80 ? CudaFeatures.DependentLaunch : 0)
        | (capability >= 80 && ptx >= 70 ? CudaFeatures.AsyncCopy | CudaFeatures.MmaInt8 | CudaFeatures.MmaBFloat16 | CudaFeatures.MmaHalf : 0)
        | (capability >= 75 && ptx >= 65 ? CudaFeatures.LoadMatrix : 0)
        | (capability >= 89 && ptx >= 84 ? CudaFeatures.MmaFloat8 : 0)
        | (capability / 10 == 12 && ptx >= 87 ? CudaFeatures.MmaFloat4 : 0)
        | (capability >= 70 && optin ? CudaFeatures.SharedOptin : 0)
        | (ptx >= 74 ? CudaFeatures.Graphs : 0)
        | (capability >= 90 && ptx >= 80 ? CudaFeatures.TargetArch : 0)
        | (capability >= 100 && ptx >= 88 ? CudaFeatures.TargetFamily : 0)
        | (capability >= 80 && ptx >= 93 ? CudaFeatures.MmaThroughput : 0)
        | (capability >= 61 && ptx >= 50 ? CudaFeatures.Dot4 : 0)
        | (capability >= 100 && ptx >= 92 ? CudaFeatures.ConvertFloat4 : 0)
        | (capability >= 75 && ptx >= 78 ? CudaFeatures.MoveMatrix : 0)
        | (capability >= 90 && ptx >= 80 ? CudaFeatures.Clusters : 0)
        | (ptx >= 83 ? CudaFeatures.GraphLoop : 0)
        | CudaFeatures.XWriters | CudaFeatures.GatedTile | CudaFeatures.RowsWords | CudaFeatures.RowsWide | CudaFeatures.RowsXShared;

    /// <summary>
    /// <paramref name="features"/> less the architecture-specific targets the driver does not load at PTX ISA
    /// <paramref name="ptx"/> for compute capability <paramref name="capability"/> (<paramref name="loads"/>: the ISA, the
    /// capability and the suffix, 'a' or 'f'), and less the float4 mma kinds and conversions where neither loads (they need one).
    /// </summary>
    public static CudaFeatures Specific(CudaFeatures features, int capability, int ptx, Func<int, int, char, bool> loads)
    {
        ArgumentNullException.ThrowIfNull(loads);
        if ((features & CudaFeatures.TargetArch) != 0 && !loads(ptx, capability, 'a'))
        {
            features &= ~CudaFeatures.TargetArch;
        }

        if ((features & CudaFeatures.TargetFamily) != 0 && !loads(ptx, capability, 'f'))
        {
            features &= ~CudaFeatures.TargetFamily;
        }

        return (features & (CudaFeatures.TargetArch | CudaFeatures.TargetFamily)) == 0 ? features & ~(CudaFeatures.MmaFloat4 | CudaFeatures.ConvertFloat4) : features;
    }

    /// <summary>The features' names, as IDRAK_CUDA_HIDE takes them ("none" where there are none).</summary>
    public static string NamesOf(CudaFeatures features)
    {
        var names = FeatureNames.Where(f => f.Name != "mma" && (features & f.Feature) != 0).Select(f => f.Name).ToArray();
        return names.Length == 0 ? "none" : string.Join(", ", names);
    }

    /// <summary>A PTX ISA or compute capability as one number written as text: 93 → "9.3".</summary>
    public static string Dotted(int number) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{number / 10}.{number % 10}");

    // CUdevice_attribute values (cuda.h).
    private const int MaxThreadsPerBlockAttribute = 1, MaxGridDimYAttribute = 6, MaxGridDimZAttribute = 7, MaxSharedPerBlockAttribute = 8,
        WarpSizeAttribute = 10, MaxRegistersPerBlockAttribute = 12, ClockRateAttribute = 13, MemoryClockRateAttribute = 36,
        BusWidthAttribute = 37, L2SizeAttribute = 38, MaxThreadsPerMultiprocessorAttribute = 39, MaxSharedPerMultiprocessorAttribute = 81,
        MaxRegistersPerMultiprocessorAttribute = 82, MaxSharedPerBlockOptinAttribute = 97, MaxBlocksPerMultiprocessorAttribute = 106, CooperativeLaunchAttribute = 95;

    /// <summary>
    /// Reads the limits of device <paramref name="device"/> (an attribute the driver does not know reads as 0), its PTX ISA
    /// and target from what the installed driver JIT-compiles (a context of the device current: <see cref="PtxProbe"/>),
    /// lowered as IDRAK_CUDA_HIDE says (<see cref="Lower"/>).
    /// </summary>
    public static CudaDeviceLimits Read(int device, long memoryBytes)
    {
        int Get(int attribute) => cuDeviceGetAttribute(out int value, attribute, device) == 0 ? value : 0;
        int shared = Get(MaxSharedPerBlockAttribute);
        int major = Get(AttributeComputeCapabilityMajor), minor = Get(AttributeComputeCapabilityMinor);
        int optin = Math.Max(shared, Get(MaxSharedPerBlockOptinAttribute));
        int capability = major * 10 + minor, ptx = PtxProbe.Highest(capability);
        var limits = new CudaDeviceLimits
        {
            ComputeMajor = major,
            ComputeMinor = minor,
            ReportedCapability = capability,
            PtxVersion = ptx,
            DriverPtxVersion = ptx,
            Target = PtxProbe.Target(ptx, capability),
            Features = Specific(FeaturesOf(capability, ptx, optin > shared), capability, ptx, PtxProbe.Specific),
            Multiprocessors = Get(AttributeMultiprocessorCount),
            WarpSize = Get(WarpSizeAttribute),
            MaxThreadsPerBlock = Get(MaxThreadsPerBlockAttribute),
            MaxThreadsPerMultiprocessor = Get(MaxThreadsPerMultiprocessorAttribute),
            MaxBlocksPerMultiprocessor = Get(MaxBlocksPerMultiprocessorAttribute),
            SharedPerBlock = shared,
            SharedPerBlockOptin = optin,
            SharedPerMultiprocessor = Get(MaxSharedPerMultiprocessorAttribute),
            RegistersPerBlock = Get(MaxRegistersPerBlockAttribute),
            RegistersPerMultiprocessor = Get(MaxRegistersPerMultiprocessorAttribute),
            L2Bytes = Get(L2SizeAttribute),
            MemoryBusWidth = Get(BusWidthAttribute),
            ClockKhz = Get(ClockRateAttribute),
            MemoryClockKhz = Get(MemoryClockRateAttribute),
            CooperativeLaunch = Get(CooperativeLaunchAttribute) != 0,
            MaxGridY = Get(MaxGridDimYAttribute),
            MaxGridZ = Get(MaxGridDimZAttribute),
            MemoryBytes = memoryBytes,
        };
        return limits.Lower(Environment.GetEnvironmentVariable(HideVariable), PtxProbe.Target, PtxProbe.Specific);
    }

    /// <summary>
    /// These limits as a lower device or an older driver would give them, as <paramref name="hide"/> says (comma or space
    /// separated): compute=7.5 a lower compute capability (none not below the device's), ptx=7.8 a lower PTX ISA (none not
    /// below the driver's), and feature names (<see cref="FeatureNames"/>) taken away. The features are those both the
    /// lower capability and ISA have, less the names; the target the ISA takes (<paramref name="target"/>: the ISA and the
    /// capability, as <see cref="PtxProbe.Target"/>); the architecture-specific targets only at the device's own
    /// capability (a lower one's would not load here) and where the lower ISA loads them (<paramref name="specific"/>, as
    /// <see cref="PtxProbe.Specific"/>); without <see cref="CudaFeatures.SharedOptin"/> a block's shared memory the static
    /// limit. So the paths a lower card or driver takes run, and are proven, on this one. The tuner's ways with a fallback
    /// (loop.first, retime.alone, group.each, sizes.whole, sizes.each, sizes.joint, sizes.wide, retime.replay, retime.passes, settle.each) change no
    /// feature. An unknown name or number throws.
    /// </summary>
    public CudaDeviceLimits Lower(string? hide, Func<int, int, int>? target = null, Func<int, int, char, bool>? specific = null)
    {
        if (string.IsNullOrWhiteSpace(hide))
        {
            return this;
        }

        int capability = ComputeCapability, ptx = PtxVersion;
        bool plainOnly = false, loopFirst = false, retimeTogether = false, groupRefuses = false, sizesAlone = false, sizesEach = false, sizesJoint = false, wideOwn = false, replayAlone = false, passSegments = false, settleEach = false, fewOwn = false;
        var features = Features;
        var said = new List<string>();
        foreach (var name in hide.Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (name.StartsWith("compute=", StringComparison.OrdinalIgnoreCase) || name.StartsWith("ptx=", StringComparison.OrdinalIgnoreCase))
            {
                bool isCompute = name[0] is 'c' or 'C';
                string value = name[(name.IndexOf('=') + 1)..];
                var parts = value.Split('.');
                if (parts.Length != 2 || !int.TryParse(parts[0], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int high)
                    || !int.TryParse(parts[1], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int low) || low > 9
                    || high < (isCompute ? 5 : 6))
                {
                    throw new CudaException($"{HideVariable}: '{name}' is not {(isCompute ? "compute=X.Y (5.0 the least the kernels are written for)" : "ptx=X.Y (6.0 the least the kernels are written for)")}");
                }

                int number = high * 10 + low;
                if (isCompute && number < capability)
                {
                    capability = number;
                    said.Add("as compute " + Dotted(number));
                }
                else if (!isCompute && number < ptx)
                {
                    ptx = number;
                    said.Add("as PTX " + Dotted(number));
                }

                continue;
            }

            if (string.Equals(name, "plain", StringComparison.OrdinalIgnoreCase))
            {
                plainOnly = true;
                said.Add("plain texts only");
                continue;
            }

            // The tuner's ways with a fallback: no kernel or feature changes (sizes.each keys the sizes each few row count
            // measures by the count itself, as they were keyed before).
            bool Is(string way) => string.Equals(name, way, StringComparison.OrdinalIgnoreCase);
            if (Is("loop.first") || Is("retime.alone") || Is("group.each") || Is("sizes.whole") || Is("sizes.each") || Is("sizes.joint") || Is("retime.replay")
                || Is("retime.passes") || Is("sizes.wide") || Is("settle.each") || Is("rows.lend"))
            {
                loopFirst |= Is("loop.first");
                retimeTogether |= Is("retime.alone");
                replayAlone |= Is("retime.replay");
                passSegments |= Is("retime.passes");
                groupRefuses |= Is("group.each");
                sizesAlone |= Is("sizes.whole");
                sizesEach |= Is("sizes.each");
                sizesJoint |= Is("sizes.joint");
                wideOwn |= Is("sizes.wide");
                settleEach |= Is("settle.each");
                fewOwn |= Is("rows.lend");
                said.Add("no " + name.ToLowerInvariant());
                continue;
            }

            int at = -1;
            for (int i = 0; i < FeatureNames.Count; i++)
            {
                if (string.Equals(FeatureNames[i].Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    at = i;
                }
            }

            if (at < 0)
            {
                throw new CudaException($"{HideVariable}: unknown '{name}' (known: compute=X.Y, ptx=X.Y, plain, {string.Join(", ", FeatureNames.Select(f => f.Name))}, loop.first, retime.alone, group.each, sizes.whole, sizes.each, sizes.joint, sizes.wide, retime.replay, retime.passes, settle.each, rows.lend)");
            }

            features &= ~FeatureNames[at].Feature;
            said.Add("no " + FeatureNames[at].Name);
        }

        if (said.Count == 0)
        {
            return this;
        }

        if (capability == ComputeCapability && ptx == PtxVersion && !plainOnly && features == Features)
        {
            // Only the tuner's ways: the device as it is.
            return this with { Lowered = string.Join(", ", said), LoopFromFirst = loopFirst, RetimeTogether = retimeTogether, GroupRefusesMixed = groupRefuses,
                SizeTiesAlone = sizesAlone, SizesEachRows = sizesEach, SizesJoint = sizesJoint, WideOwnSizes = wideOwn, ReplayTiesAlone = replayAlone,
                PassTiesInSegments = passSegments, SettleEach = settleEach, FewRowsOwn = fewOwn };
        }

        features &= FeaturesOf(capability, ptx, true);
        if (capability != ComputeCapability)
        {
            features &= ~(CudaFeatures.TargetArch | CudaFeatures.TargetFamily);
        }

        features = Specific(features, capability, ptx, specific ?? ((_, _, _) => true));
        return this with
        {
            ComputeMajor = capability / 10,
            ComputeMinor = capability % 10,
            PtxVersion = ptx,
            Target = target?.Invoke(ptx, capability) ?? Math.Min(Target, capability),
            Features = features,
            SharedPerBlockOptin = (features & CudaFeatures.SharedOptin) != 0 ? SharedPerBlockOptin : SharedPerBlock,
            Lowered = string.Join(", ", said),
            PlainOnly = plainOnly,
            LoopFromFirst = loopFirst,
            RetimeTogether = retimeTogether,
            GroupRefusesMixed = groupRefuses,
            SizeTiesAlone = sizesAlone,
            SizesEachRows = sizesEach,
            SizesJoint = sizesJoint,
            WideOwnSizes = wideOwn,
            ReplayTiesAlone = replayAlone,
            PassTiesInSegments = passSegments,
            SettleEach = settleEach,
            FewRowsOwn = fewOwn,
        };
    }
}

/// <summary>
/// What the installed CUDA driver JIT-compiles, found by loading a kernel of nothing (a context current): the highest PTX
/// ISA it takes, and the highest target a PTX ISA takes for a compute capability. Nothing is read from a list of drivers,
/// and nothing is kept here: what a device's backend learned is its limits' (PtxVersion, DriverPtxVersion, Target).
/// </summary>
internal static unsafe class PtxProbe
{
    // The PTX ISA tried first (as one number): 12.9, then down by tenths to 6.0 (the least the kernels are written for).
    private const int Newest = 129, Oldest = 60;

    /// <summary>The highest PTX ISA the driver JIT-compiles a kernel at, for sm_50 or the device's own target; 60 where none answers.</summary>
    public static int Highest(int capability)
    {
        for (int ptx = Newest; ptx >= Oldest; ptx--)
        {
            if (ptx % 10 <= 9 && (Loads(ptx, 50) || Loads(ptx, capability)))
            {
                return ptx;
            }
        }

        return Oldest;
    }

    /// <summary>
    /// The target a module at PTX ISA <paramref name="ptx"/> declares on a device of compute capability
    /// <paramref name="capability"/>: the capability itself where the driver takes it at that ISA, else the highest
    /// architecture below it the PTX ISA names that it takes (sm_90, 89, 87, 86, 80, 75, 72, 70, 62, 61, 60, 53, 52), else sm_50.
    /// </summary>
    public static int Target(int ptx, int capability)
    {
        if (Loads(ptx, capability))
        {
            return capability;
        }

        foreach (int target in (ReadOnlySpan<int>)[90, 89, 87, 86, 80, 75, 72, 70, 62, 61, 60, 53, 52])
        {
            if (target < capability && Loads(ptx, target))
            {
                return target;
            }
        }

        return 50;
    }

    /// <summary>
    /// Whether the driver JIT-compiles a module at PTX ISA <paramref name="ptx"/> declaring the architecture-specific target
    /// of compute capability <paramref name="capability"/>: sm_NNa (<paramref name="suffix"/> 'a') or the family's sm_NNf ('f').
    /// </summary>
    public static bool Specific(int ptx, int capability, char suffix) => Loads(ptx, capability, suffix);

    // Whether the driver JIT-compiles an empty kernel declaring PTX ISA `ptx` and target sm_`target` (and `suffix`, 'a' or 'f', where given).
    private static bool Loads(int ptx, int target, char suffix = '\0')
    {
        string text = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $".version {ptx / 10}.{ptx % 10}\n.target sm_{target}{(suffix == '\0' ? "" : suffix.ToString())}\n.address_size 64\n.visible .entry idrak_probe()\n{{\n    ret;\n}}\n");
        byte[] image = System.Text.Encoding.ASCII.GetBytes(text + "\0");
        fixed (byte* p = image)
        {
            if (cuModuleLoadDataEx(out IntPtr module, p, 0, null, null) != 0)
            {
                return false;
            }

            cuModuleUnload(module);
            return true;
        }
    }
}

/// <summary>
/// The PTX features the library's CUDA kernels may use (<see cref="CudaDeviceLimits.Features"/>), each from the compute
/// capability the PTX ISA gives it (<see cref="CudaDeviceLimits.FeaturesOf"/>): a kernel needing one is generated only where
/// the device has it, and every operation keeps a path without it.
/// </summary>
[Flags]
internal enum CudaFeatures
{
    None = 0,

    /// <summary>griddepcontrol: kernels launched as programmatic dependents (compute 9.0).</summary>
    DependentLaunch = 1,

    /// <summary>cp.async: copies from global into shared memory that do not hold the thread (compute 8.0).</summary>
    AsyncCopy = 2,

    /// <summary>ldmatrix: a warp's fragments read from shared memory at once (compute 7.5).</summary>
    LoadMatrix = 4,

    /// <summary>mma.sync m16n8k32 and m16n8k16 of int8 operands into int32 sums (compute 8.0).</summary>
    MmaInt8 = 8,

    /// <summary>mma.sync m16n8k16 of bfloat16 operands into float32 sums, and cvt.rn.bf16x2.f32 (compute 8.0).</summary>
    MmaBFloat16 = 16,

    /// <summary>mma.sync m16n8k16 of float16 operands into float32 sums, and cvt.rn.f16x2.f32 (compute 8.0).</summary>
    MmaHalf = 32,

    /// <summary>A kernel's shared memory past what a block may declare, where it opts in (compute 7.0, as the device reports).</summary>
    SharedOptin = 64,

    /// <summary>mma.sync m16n8k32 of float8 operands (e4m3, e5m2) into float32 sums (compute 8.9, PTX 8.4); no kernel uses it yet.</summary>
    MmaFloat8 = 128,

    /// <summary>
    /// mma.sync of float4 operands (e2m1, kind::f8f6f4 and the block-scaled kinds: compute 12.x and PTX 8.7, in a module
    /// declaring <see cref="CudaDeviceLimits.SpecificTarget"/>, so only where one loads): the stored products' block-scaled
    /// float4 lane (kind::mxf4nvf4, CudaBackend.Float4.cs).
    /// </summary>
    MmaFloat4 = 256,

    /// <summary>
    /// Recorded graphs (cuGraphInstantiateWithFlags: a CUDA 11.4 driver, which takes PTX 7.4): decoding steps recorded and
    /// replayed, measured choices timed in graph replays. Without it the steps run as they are, launch by launch, and the
    /// candidates are timed as they are launched.
    /// </summary>
    Graphs = 512,

    /// <summary>
    /// The architecture-specific target sm_NNa loads (compute 9.0 and PTX 8.0 at the least, where the driver loads it): the
    /// instructions only that capability has (on compute 12.x at PTX 8.7: the block-scaled mma kinds, kind::mxf4, the
    /// float4 and float6 conversions, ldmatrix of packed 4- and 6-bit codes, setmaxnreg).
    /// </summary>
    TargetArch = 1024,

    /// <summary>
    /// The family target sm_NNf loads (compute 10.0 and PTX 8.8 at the least, where the driver loads it): the
    /// architecture-specific instructions the whole family shares, in a module the family's later capabilities load too.
    /// </summary>
    TargetFamily = 2048,

    /// <summary>
    /// PTX 9.3's <c>.pragma "mma_throughput";</c> at the head of a kernel that issues mma.sync (compute 8.0): the kernel
    /// compiled for the tensor cores' throughput. A measured choice a kernel: the prompt products' lanes offer each tile
    /// with and without it.
    /// </summary>
    MmaThroughput = 4096,

    /// <summary>
    /// dp4a: four int8 products added into an int32 in one instruction (compute 6.1, PTX 5.0): the described lane's
    /// generation products with x as int8 digits (DescribedPlan.XDigits) take it; without it they are not offered.
    /// </summary>
    Dot4 = 8192,

    /// <summary>
    /// cvt.rn.bf16x2.e2m1x2: two float4 (e2m1) codes to two bfloat16 numbers in one instruction (compute 10.0 and PTX 9.2, in
    /// a module declaring <see cref="CudaDeviceLimits.SpecificTarget"/>, so only where one loads): the described lane's
    /// exact generation products of e2m1 codes decode by it; without it by byte permutes.
    /// </summary>
    ConvertFloat4 = 16384,

    /// <summary>movmatrix: a warp's 8x8 blocks of 16-bit values transposed in registers (compute 7.5, PTX 7.8): the attention lanes' V operand.</summary>
    MoveMatrix = 32768,

    /// <summary>
    /// Thread block clusters (compute 9.0, PTX 8.0, barrier.cluster's release and acquire): a kernel's blocks launched together a cluster at a time, each reading
    /// the others' shared memory (the decoding attention's splits combined in one kernel); at most 8 a cluster, the
    /// portable size.
    /// </summary>
    Clusters = 65536,

    /// <summary>
    /// Conditional graph nodes (a CUDA 12.3 driver, which takes PTX 8.3): a WHILE node repeating a recorded decoding step
    /// while a kernel of its body sets its condition (cudaGraphSetConditional, which the driver's own JIT resolves: no
    /// device runtime library is linked), the token loop (CudaBackend.Loop.cs). Taken only with <see cref="Graphs"/>.
    /// Without it each step is launched on its own.
    /// </summary>
    GraphLoop = 131072,

    /// <summary>
    /// Not an instruction: the kernels that write x's digits as they write x (a norm, the gated activation) for the
    /// products that read x next, where the step asks for them in the layout those take (Backend.StoredXLayout); every
    /// device has them. Without it (IDRAK_CUDA_HIDE=writers) each product, or a group of products of one x once, rounds x
    /// itself: the same digits.
    /// </summary>
    XWriters = 262144,

    /// <summary>
    /// Not an instruction: a prompt's gate/up pair by the fused tile of its products' narrow lane (CudaBackend.PromptGated.cs:
    /// one kernel, act(gate) · up its epilogue, offered beside the composition and measured); every device has it where
    /// the narrow lane runs. Without it (IDRAK_CUDA_HIDE=tile.gated) the pair is the composition alone: the two products,
    /// then the gated activation (the same bits).
    /// </summary>
    GatedTile = 524288,

    /// <summary>
    /// Not an instruction: the generation lanes' words form (PtxKernels.RowsForm.Words: the integer lane's int8s, four
    /// values a 32-bit word made float32 by byte permutes, against x as it is), offered beside the rows product at a few
    /// rows and measured; every device has it where the integer lane reads the type. Without it (IDRAK_CUDA_HIDE=rows.words)
    /// the few rows' products take the other lanes alone, as before.
    /// </summary>
    RowsWords = 1048576,

    /// <summary>
    /// Not an instruction: the generation lanes' wide form (PtxKernels.RowsForm.Wide: the words form over the integer lane's
    /// wide reading, each thread's 8 contiguous values of a step, its codes of a plane in one load, the weights read where
    /// they lie), offered beside the other few-row lanes and measured; every device has it where the reading holds. Without
    /// it (IDRAK_CUDA_HIDE=rows.wide) the few rows' products take the other lanes alone.
    /// </summary>
    RowsWide = 2097152,

    /// <summary>
    /// Not an instruction: the wide lanes with x staged in shared memory (PtxKernels.RowsForm.WideShared: each block's rows
    /// of x copied there once, every step reading them there), offered where x's rows fit a block's shared memory and
    /// measured; the same bits as the wide lanes. Without it (IDRAK_CUDA_HIDE=rows.xshared) the wide lanes read x from
    /// global memory alone.
    /// </summary>
    RowsXShared = 4194304,

    /// <summary>Every feature (a module's text generated as on the newest device).</summary>
    Every = DependentLaunch | AsyncCopy | LoadMatrix | MmaInt8 | MmaBFloat16 | MmaHalf | SharedOptin | MmaFloat8 | MmaFloat4 | Graphs
            | TargetArch | TargetFamily | MmaThroughput | Dot4 | ConvertFloat4 | MoveMatrix | Clusters | GraphLoop | XWriters | GatedTile | RowsWords | RowsWide | RowsXShared,
}

/// <summary>
/// The kernel shapes generated into the PTX for one device, derived from what it reports (<see cref="CudaDeviceLimits"/>).
/// Two kinds (plans/README.md, "Kernel shapes"):
/// <list type="bullet">
/// <item>Shapes the kernels are written to take any value of: block sizes of the one-dimensional and block-reduction
/// kernels and of the sampler, and the per-warp scratch arrays, all relative to the reported threads per block.</item>
/// <item>Geometry a kernel is written for (tiles, warps per tile, stages, rows in registers): fixed by the kernel's code,
/// so the device's limits judge whether it can run (<see cref="Derive"/>, <see cref="PtxKernels.Fits"/>); a kernel
/// family that does not fit is not loaded and its operations take another path.</item>
/// </list>
/// Equal records generate equal PTX, so devices with the same limits share one module text.
/// </summary>
internal sealed record KernelShapes
{
    /// <summary>
    /// Threads per block of the one-dimensional kernels and the block reductions (sum, group statistics): a quarter of the
    /// largest block, so at least four blocks stay resident per SM on every generation (an SM holds at least as many
    /// threads as one block). 1024 / 4 = 256 on every CUDA device measured so far. A power of two (the
    /// reductions halve it).
    /// </summary>
    public required int BlockSize { get; init; }

    /// <summary>Threads of the sampler's block per row: the largest block (1024 on every CUDA device so far).</summary>
    public required int SamplerThreads { get; init; }

    /// <summary>Warps in the largest block: the per-warp scratch arrays of the row kernels (32 on every CUDA device so far).</summary>
    public required int MaxWarpsPerBlock { get; init; }

    /// <summary>
    /// The shapes for a device, or null with the reason when the kernels cannot run on it: the warp is 32 lanes in every
    /// kernel (PTX's shuffles and lane masks are written for it), the largest fixed block is 1024 threads (gemv_nn_f32:
    /// 32 columns × 32 slices of k), and every main-module kernel's static shared memory, generated for these shapes,
    /// must fit what a block may declare.
    /// </summary>
    public static KernelShapes? Derive(CudaDeviceLimits limits, out string? unsupported)
    {
        unsupported = null;
        if (limits.WarpSize != 32)
        {
            unsupported = $"the kernels are written for 32-lane warps; the GPU reports {limits.WarpSize}";
            return null;
        }

        if (limits.MaxThreadsPerBlock < PtxKernels.LargestFixedBlock)
        {
            unsupported = $"the kernels need blocks of {PtxKernels.LargestFixedBlock} threads; the GPU allows {limits.MaxThreadsPerBlock}";
            return null;
        }

        int threads = FloorPowerOfTwo(limits.MaxThreadsPerBlock);
        var shapes = new KernelShapes
        {
            BlockSize = Math.Max(limits.WarpSize, threads / 4),
            SamplerThreads = threads,
            MaxWarpsPerBlock = threads / limits.WarpSize,
        };
        return shapes == Default ? Default : shapes;               // the main module's shared memory: CudaBackend (PtxKernels.Fits)
    }

    /// <summary>
    /// The shapes on every CUDA device so far (1024 threads per block, 32-lane warps): what every card measured so far (and
    /// compute 5.0 to 12.x as documented) derives. <see cref="PtxKernels.Source"/> is generated for these.
    /// </summary>
    public static KernelShapes Default { get; } = new() { BlockSize = 256, SamplerThreads = 1024, MaxWarpsPerBlock = 32 };

    private static int FloorPowerOfTwo(int value) => value <= 1 ? 1 : 1 << (31 - int.LeadingZeroCount(value));
}

internal static partial class PtxKernels
{
    /// <summary>The largest block any main-module kernel is written for (gemv_nn_f32's 32 × 32 threads).</summary>
    public const int LargestFixedBlock = GemvThreads;

    /// <summary>
    /// Static shared memory (bytes) of each kernel in <paramref name="ptx"/> in the order declared, summed over its <c>.shared</c> arrays
    /// (".shared", an optional ".align n", ".type", the name and "[count]"; a dynamic array, "[]", counts nothing). The
    /// module text is read this way on every load: span searches, no regular expressions.
    /// </summary>
    public static List<(string Name, int Bytes)> StaticSharedBytes(string ptx)
    {
        var result = new List<(string Name, int Bytes)>();
        var entries = Entries(ptx);
        for (int i = 0; i < entries.Count; i++)
        {
            int start = entries[i].Start, end = i + 1 < entries.Count ? entries[i + 1].Start : ptx.Length;
            ReadOnlySpan<char> kernel = ptx.AsSpan(start, end - start);
            int bytes = 0, position = 0;
            while (kernel[position..].IndexOf(".shared", StringComparison.Ordinal) is >= 0 and var found)
            {
                int at = position + found + ".shared".Length;
                position = position + found + 1;
                if (SharedArray(kernel, at) is var (type, count, next))
                {
                    int element = kernel[type] switch { "b8" or "u8" or "s8" => 1, "b16" or "u16" or "s16" or "f16" => 2, "b64" or "u64" or "s64" or "f64" => 8, _ => 4 };
                    bytes += element * int.Parse(kernel[count], System.Globalization.CultureInfo.InvariantCulture);
                    position = next;
                }
            }

            result.Add((entries[i].Name, bytes));
        }

        return result;
    }

    // After ".shared" at `at`: white space, optionally ".align", white space, digits and white space, then the element
    // type (".type"), white space, the name and "[count]". The type's and the count's ranges and the position after "]",
    // or null when the text there is not such an array.
    private static (Range Type, Range Count, int Next)? SharedArray(ReadOnlySpan<char> text, int at)
    {
        int position = SkipWhiteSpace(text, at);
        if (position == at)
        {
            return null;
        }

        if (text[position..].StartsWith(".align", StringComparison.Ordinal))
        {
            int digits = SkipWhiteSpace(text, position + ".align".Length);
            int digitsEnd = SkipDigits(text, digits);
            int next = SkipWhiteSpace(text, digitsEnd);
            if (digits > position + ".align".Length && digitsEnd > digits && next > digitsEnd && SharedArrayAfterAlign(text, next) is { } aligned)
            {
                return aligned;
            }
        }

        return SharedArrayAfterAlign(text, position);
    }

    // ".type", white space, the name, "[count]" at `position`.
    private static (Range Type, Range Count, int Next)? SharedArrayAfterAlign(ReadOnlySpan<char> text, int position)
    {
        if (position >= text.Length || text[position] != '.')
        {
            return null;
        }

        int typeEnd = SkipWord(text, position + 1);
        int name = SkipWhiteSpace(text, typeEnd);
        int nameEnd = SkipWord(text, name);
        if (typeEnd == position + 1 || name == typeEnd || nameEnd == name || nameEnd >= text.Length || text[nameEnd] != '[')
        {
            return null;
        }

        int countEnd = SkipDigits(text, nameEnd + 1);
        if (countEnd == nameEnd + 1 || countEnd >= text.Length || text[countEnd] != ']')
        {
            return null;
        }

        return (new Range(position + 1, typeEnd), new Range(nameEnd + 1, countEnd), countEnd + 1);
    }

    // The first position at or after `position` that is not a decimal digit (a regular expression's \d).
    private static int SkipDigits(ReadOnlySpan<char> text, int position)
    {
        while (position < text.Length && char.IsDigit(text[position]))
        {
            position++;
        }

        return position;
    }

    /// <summary>
    /// Why the kernels of a module cannot run on a device (null when they can): each kernel's static shared memory must fit
    /// what a block may declare.
    /// </summary>
    public static string? Fits(string moduleSource, CudaDeviceLimits limits)
    {
        foreach (var (kernel, staticBytes) in StaticSharedBytes(moduleSource))
        {
            if (staticBytes > limits.SharedPerBlock)
            {
                return $"{kernel} needs {staticBytes} bytes of shared memory per block; the GPU allows {limits.SharedPerBlock}";
            }
        }

        return null;
    }
}
