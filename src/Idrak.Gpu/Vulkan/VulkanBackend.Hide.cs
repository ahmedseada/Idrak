// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// IDRAK_VULKAN_HIDE: runs a Vulkan device as a lower device or an older driver would, to prove the paths they take on
/// this one (comma, space or semicolon separated): feature names (<see cref="Names"/>: each one optional feature the
/// kernels may use), api=1.1 or api=1.2 (a lower Vulkan version: the features core above it only where their extension is
/// listed) and plain (Vulkan 1.1 with no optional feature at all: the floor every type must run on); and the tuner's ways
/// that have a fallback: retime.alone (<see cref="RetimeTogether"/>), retime.replay (<see cref="ReplayTiesAlone"/>),
/// retime.passes (<see cref="PassTiesInSegments"/>), tune.parts (<see cref="WholeRunsOnly"/>), tune.screen
/// (<see cref="ScreenOverBudgetOnly"/>), tune.settle (<see cref="SettleAlways"/>), settle.each (<see cref="SettleEach"/>),
/// subgroup.all (<see cref="SubgroupSizesAll"/>), route.first (<see cref="FamilyFirst"/>), tune.prebuild (<see cref="BuildsInFirstRuns"/>), prebuild.load
/// (<see cref="LoadBuildsHidden"/>) and tile.gated
/// (<see cref="PairTilesHidden"/>); and blocks.grouped
/// (<see cref="GroupedBlocksHidden"/>) and blocks.parts (<see cref="PartsHidden"/>), decoding lanes offered beside the
/// others. An unknown name throws.
/// </summary>
internal sealed record VulkanHide(VulkanFeatures Hidden, uint? Api, bool Plain, string? Said)
{
    /// <summary>The environment variable.</summary>
    public const string Variable = "IDRAK_VULKAN_HIDE";

    /// <summary>
    /// "retime.alone": every undecided tie set used at a point of the pass takes its sample there, all of them timed by the
    /// one segment (as before VK3L), where otherwise only the first takes it and the others run their standing lane
    /// (PassRetimes.Alone). No kernel or feature changes.
    /// </summary>
    public bool RetimeTogether { get; init; }

    /// <summary>
    /// "retime.replay": a replayed measurement's tie keeps the replay's head to head's winner (as before VK3L), where
    /// otherwise a decoding step's is re-timed in the real decoding step (StepRetimes).
    /// </summary>
    public bool ReplayTiesAlone { get; init; }

    /// <summary>
    /// "retime.passes": a prompt's tie is re-timed by its uses' segments in the pass (PassRetimes, as before), where
    /// otherwise, in a text generator's prompt passes (Backend.PassBegins), it is re-timed over whole passes (StepRetimes).
    /// </summary>
    public bool PassTiesInSegments { get; init; }

    /// <summary>
    /// "tune.parts": a measurement runs every candidate whole from its first run (as before VK3M), where otherwise the
    /// clearly slower ones are left out on parts first (VulkanBackend.KernelTuning.cs: Screened; of the rows of a product,
    /// of each row's columns of a row kernel, of the rows each expert takes). The candidates' first runs still go alone in
    /// their submissions. No kernel or feature changes.
    /// </summary>
    public bool WholeRunsOnly { get; init; }

    /// <summary>
    /// "tune.screen": a measurement leaves the clearly slower candidates out of its full rounds only where they would outlast
    /// the tuning budget (as before), where otherwise a replayed one leaves them out whatever the budget
    /// (VulkanBackend.KernelTuning.cs: TuneTimed). No kernel or feature changes.
    /// </summary>
    public bool ScreenOverBudgetOnly { get; init; }

    /// <summary>
    /// "tune.settle": every measurement's warm-up runs at least TuneTiming.WarmMinMs of device time (as before), where
    /// otherwise one right after another (within VulkanBackend.KernelTuning.cs's BusyMs) runs at least BusyWarmMs, the
    /// device at its clocks, as CUDA's replayed measurements do. No kernel or feature changes.
    /// </summary>
    public bool SettleAlways { get; init; }

    /// <summary>
    /// "settle.each": a measurement's warm-up as before: one within BusyMs of the last measurement's end settles over
    /// BusyWarmMs of device time, else TuneTiming.WarmMinMs, its passes one run a submission (each cold run after its read
    /// of the L2), where otherwise the device's own work says whether it is at its clocks (each candidate then run once)
    /// and a settling pass runs each candidate's runs back to back in one submission (VulkanBackend.KernelTuning.cs:
    /// SettleFor). No kernel or feature changes.
    /// </summary>
    public bool SettleEach { get; init; }

    /// <summary>
    /// "subgroup.all": a kernel's subgroup size is measured on a device of one subgroup size too (its default against
    /// that size required, as before), where otherwise such a device runs the default, the same size by its own facts
    /// (VulkanBackend.SubgroupSize.cs: Sized). No kernel or feature changes.
    /// </summary>
    public bool SubgroupSizesAll { get; init; }

    /// <summary>
    /// "tune.prebuild": a measurement's candidates build their pipelines one after another inside their first runs (as
    /// before), where otherwise those the first runs ask for are built side by side before them
    /// (VulkanBackend.KernelTuning.cs: PrebuildCandidates). The same pipelines either way; no kernel or feature changes.
    /// </summary>
    public bool BuildsInFirstRuns { get; init; }

    /// <summary>
    /// "route.first": a route's decoding kernel has its own choice (every width and split) settled first, then the route
    /// is timed with it (as before), where otherwise it first runs at its formula's choice against the route's other
    /// candidates and, past the budget's margin of the quickest, is left out with its own choice unmeasured
    /// (VulkanBackend.RouteFirst.cs: FamilyOutpaced). No kernel or feature changes.
    /// </summary>
    public bool FamilyFirst { get; init; }

    /// <summary>
    /// "prebuild.load": a model's stored types' prompt kernels are built only inside their prompt's measurement (as
    /// before), where otherwise a stored weight placed on the device builds its type's prompt candidates' kernels ahead,
    /// on the thread pool (VulkanBackend.PromptAhead.cs). The same pipelines either way; no kernel or feature changes.
    /// </summary>
    public bool LoadBuildsHidden { get; init; }

    /// <summary>
    /// "blocks.grouped": decoding attention's grouped block lane (VulkanBackend.BlocksGrouped.cs: a workgroup a key/value
    /// head's block for all of its query rows) is not offered; the other lanes are measured as before.
    /// </summary>
    public bool GroupedBlocksHidden { get; init; }

    /// <summary>
    /// "blocks.parts": the grouped block lane's two-dispatch form (VulkanBackend.BlocksGrouped.cs: its blocks' states
    /// merged by a dispatch of their own, no Vulkan memory model needed) is not offered; the other lanes are measured as
    /// before.
    /// </summary>
    public bool PartsHidden { get; init; }

    /// <summary>
    /// "tile.gated": a prompt's gate/up pair is the composition alone (the two products, then gated_activation, as before),
    /// where otherwise the fused tile of the products' lane is offered beside it (VulkanBackend.PromptGated.cs). No kernel
    /// or feature changes.
    /// </summary>
    public bool PairTilesHidden { get; init; }

    /// <summary>Nothing hidden.</summary>
    public static VulkanHide None { get; } = new(VulkanFeatures.None, null, false, null);

    /// <summary>The names IDRAK_VULKAN_HIDE takes, and the features each hides ("coop": every cooperative kind).</summary>
    public static IReadOnlyList<(string Name, VulkanFeatures Features)> Names { get; } =
    [
        ("8bit", VulkanFeatures.Storage8), ("16bit", VulkanFeatures.Storage16), ("int8", VulkanFeatures.Int8), ("int16", VulkanFeatures.Int16),
        ("int64", VulkanFeatures.Int64), ("float16", VulkanFeatures.Float16), ("float64", VulkanFeatures.Float64), ("dot", VulkanFeatures.Dot),
        ("bf16", VulkanFeatures.BFloat16), ("float8", VulkanFeatures.Float8),
        ("coop.f16", VulkanFeatures.CoopF16), ("coop.s8", VulkanFeatures.CoopS8), ("coop.bf16", VulkanFeatures.CoopBF16), ("coop.fp8", VulkanFeatures.CoopFp8),
        ("coop2", VulkanFeatures.Coop2), ("coop", VulkanFeatureSet.Cooperative),
        ("subgroups", VulkanFeatures.Subgroups), ("sizecontrol", VulkanFeatures.SizeControl), ("rte16", VulkanFeatures.Rte16), ("infnan", VulkanFeatures.InfNan),
        ("timestamps", VulkanFeatures.Timestamps), ("push", VulkanFeatures.Push), ("graphs", VulkanFeatures.Graphs), ("layout", VulkanFeatures.Layout),
        ("memorymodel", VulkanFeatures.MemoryModel), ("blocks", VulkanFeatures.AttentionBlocks), ("floatrows", VulkanFeatures.FloatRows),
        ("stagedterms", VulkanFeatures.StagedTerms), ("parts", VulkanFeatures.SubmitParts),
        ("coop2staged", VulkanFeatures.Coop2Staged), ("coop2half", VulkanFeatures.Coop2Half), ("coop2piped", VulkanFeatures.Coop2Piped),
        ("coop2bytes", VulkanFeatures.Coop2Bytes), ("coop2quads", VulkanFeatures.Coop2Quads), ("halfheads", VulkanFeatures.HalfHeads),
        ("addnormheld", VulkanFeatures.AddNormHeld), ("coop2cover", VulkanFeatures.Coop2Cover), ("rowsfactored", VulkanFeatures.FactoredRows), ("coop2wide", VulkanFeatures.Coop2Wide),
    ];

    /// <summary>The setting of this process (read once).</summary>
    public static VulkanHide Process { get; } = Parse(Environment.GetEnvironmentVariable(Variable));

    /// <summary>The setting <paramref name="text"/> means (none for null or blank); an unknown name throws.</summary>
    public static VulkanHide Parse(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return None;
        }

        var hidden = VulkanFeatures.None;
        uint? api = null;
        bool plain = false, retimeTogether = false, replayAlone = false, passSegments = false, wholeRuns = false, screenOverBudget = false,
            settleAlways = false, settleEach = false, sizesAll = false, inFirstRuns = false, loadHidden = false, familyFirst = false, groupedHidden = false, pairsHidden = false, partsHidden = false;
        var said = new List<string>();
        foreach (var name in text.Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (name.StartsWith("api=", StringComparison.OrdinalIgnoreCase))
            {
                uint version = name[4..] switch
                {
                    "1.1" => MakeVersion(1, 1),
                    "1.2" => MakeVersion(1, 2),
                    _ => throw new VulkanException($"{Variable}: '{name}' is not api=1.1 or api=1.2"),
                };
                api = api is uint before ? Math.Min(before, version) : version;
                said.Add("as Vulkan " + name[4..]);
                continue;
            }

            if (string.Equals(name, "plain", StringComparison.OrdinalIgnoreCase))
            {
                plain = true;
                said.Add("plain (Vulkan 1.1, no optional feature)");
                continue;
            }

            if (string.Equals(name, "retime.alone", StringComparison.OrdinalIgnoreCase))
            {
                retimeTogether = true;
                said.Add("no retime.alone");
                continue;
            }

            if (string.Equals(name, "retime.replay", StringComparison.OrdinalIgnoreCase))
            {
                replayAlone = true;
                said.Add("no retime.replay");
                continue;
            }

            if (string.Equals(name, "retime.passes", StringComparison.OrdinalIgnoreCase))
            {
                passSegments = true;
                said.Add("no retime.passes");
                continue;
            }

            if (string.Equals(name, "tune.parts", StringComparison.OrdinalIgnoreCase))
            {
                wholeRuns = true;
                said.Add("no tune.parts");
                continue;
            }

            if (string.Equals(name, "tune.screen", StringComparison.OrdinalIgnoreCase))
            {
                screenOverBudget = true;
                said.Add("no tune.screen");
                continue;
            }

            if (string.Equals(name, "tune.settle", StringComparison.OrdinalIgnoreCase))
            {
                settleAlways = true;
                said.Add("no tune.settle");
                continue;
            }

            if (string.Equals(name, "settle.each", StringComparison.OrdinalIgnoreCase))
            {
                settleEach = true;
                said.Add("no settle.each");
                continue;
            }

            if (string.Equals(name, "subgroup.all", StringComparison.OrdinalIgnoreCase))
            {
                sizesAll = true;
                said.Add("no subgroup.all");
                continue;
            }

            if (string.Equals(name, "tune.prebuild", StringComparison.OrdinalIgnoreCase))
            {
                inFirstRuns = true;
                said.Add("no tune.prebuild");
                continue;
            }

            if (string.Equals(name, "route.first", StringComparison.OrdinalIgnoreCase))
            {
                familyFirst = true;
                said.Add("no route.first");
                continue;
            }

            if (string.Equals(name, "prebuild.load", StringComparison.OrdinalIgnoreCase))
            {
                loadHidden = true;
                said.Add("no prebuild.load");
                continue;
            }

            if (string.Equals(name, "blocks.grouped", StringComparison.OrdinalIgnoreCase))
            {
                groupedHidden = true;
                said.Add("no blocks.grouped");
                continue;
            }

            if (string.Equals(name, "blocks.parts", StringComparison.OrdinalIgnoreCase))
            {
                partsHidden = true;
                said.Add("no blocks.parts");
                continue;
            }

            if (string.Equals(name, "tile.gated", StringComparison.OrdinalIgnoreCase))
            {
                pairsHidden = true;
                said.Add("no tile.gated");
                continue;
            }

            int at = -1;
            for (int i = 0; i < Names.Count; i++)
            {
                if (string.Equals(Names[i].Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    at = i;
                }
            }

            if (at < 0)
            {
                throw new VulkanException($"{Variable}: unknown '{name}' (known: api=1.1, api=1.2, plain, {string.Join(", ", Names.Select(n => n.Name))}, retime.alone, retime.replay, retime.passes, tune.parts, tune.screen, tune.settle, settle.each, subgroup.all, route.first, tune.prebuild, prebuild.load, blocks.grouped, blocks.parts, tile.gated)");
            }

            hidden |= Names[at].Features;
            said.Add("no " + Names[at].Name);
        }

        return said.Count == 0 ? None : new VulkanHide(hidden, api, plain, string.Join(", ", said)) { RetimeTogether = retimeTogether, ReplayTiesAlone = replayAlone, PassTiesInSegments = passSegments, WholeRunsOnly = wholeRuns, ScreenOverBudgetOnly = screenOverBudget,
            SettleAlways = settleAlways, SettleEach = settleEach, SubgroupSizesAll = sizesAll, BuildsInFirstRuns = inFirstRuns, LoadBuildsHidden = loadHidden, FamilyFirst = familyFirst, GroupedBlocksHidden = groupedHidden, PairTilesHidden = pairsHidden, PartsHidden = partsHidden };
    }
}

internal sealed unsafe partial class VulkanBackend
{
    // The features this backend enabled (VulkanBackend.Features.cs): the device's, lowered by IDRAK_VULKAN_HIDE.
    private readonly VulkanFeatureSet _features;

    /// <summary>The optional features this backend's kernels may use (the device's, as IDRAK_VULKAN_HIDE lowers them).</summary>
    internal VulkanFeatureSet Features => _features;

    /// <summary>
    /// Whether this backend's kernels may use every feature of <paramref name="features"/>: the Vulkan memory model not
    /// where the workgroups' hand-off failed its check (VulkanBackend.HandOff.cs), as IDRAK_VULKAN_HIDE=memorymodel would.
    /// </summary>
    internal bool Has(VulkanFeatures features) =>
        _features.Has(features) && ((features & VulkanFeatures.MemoryModel) == 0 || !_handOffRefused);

    // The process's instance (the cooperative-matrix lists are read through it).
    internal static IntPtr Instance => s_instance;

    // What the kernels run as beyond the header: lanes that took a plainer path, each kept where it was decided (once).
    private readonly List<string> _paths = [];

    // Keeps a line of the kernel paths (called once for each thing it names).
    internal void KeepPath(string line)
    {
        lock (_paths)
        {
            _paths.Add(line);
        }
    }

    /// <summary>
    /// What this device's kernels run as (the proof records it): the Vulkan version, the SPIR-V the modules declare, the
    /// features they may use (and what IDRAK_VULKAN_HIDE took away), then each kernel built without its subgroup-size
    /// request and each lane that took a plainer path.
    /// </summary>
    public override IReadOnlyList<string> KernelPaths
    {
        get
        {
            string header = _features.Describe();
            lock (_paths)
            {
                string[] unsized;
                lock (_refusing)
                {
                    unsized = [.. _unsized.Order(StringComparer.Ordinal)];
                }

                return [header, .. unsized, .. _paths];
            }
        }
    }

    /// <summary>
    /// The pipelines the driver refused with no IDRAK_VULKAN_HIDE setting behind them (a module generated for the
    /// features this backend enabled should build here): the proof fails on each. A refusal the tests' injection
    /// (IDRAK_VULKAN_REFUSE_KERNELS) made is not one.
    /// </summary>
    public override IReadOnlyList<string> KernelFailures =>
        RefusalFailures();
}
