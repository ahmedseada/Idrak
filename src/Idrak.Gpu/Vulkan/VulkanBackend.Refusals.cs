// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// A kernel the driver refuses never takes the device down. A driver may refuse to build a pipeline its device reports it
// can run (vkCreateComputePipelines: VK_ERROR_UNKNOWN for one kernel on one phone's driver, while another driver of the
// same family built it). The ladder, once per kernel and backend (the refusal is kept, so the driver is asked once
// per process; every later dispatch finds it in one lookup):
//   1. the same SPIR-V without the required subgroup size and without whole subgroups, where the kernel allows it (its
//      reductions read the subgroup size at run time; a kernel built for one size, such as an emulated cooperative
//      matrix, keeps its request and is refused instead: rule 87);
//   2. a refused candidate of a measurement is left out of it (VulkanBackend.KernelTuning.cs) and a refused width out of
//      the width probe;
//   3. the operation's fallback through the dispatcher (Backend.BuildsKernelsWhenUsed): its composed path, or the
//      caller's own path.
// What was refused, how, and what it fell back to are in the device's facts ("refused kernels").
//
// The ladder runs on any thread, outside the dispatch gate (PipelineOf builds there), several at once where a
// measurement builds its candidates side by side: its state is this backend's, behind _refusing (the refusals, the
// widths, the kernels built without their request: a kernel two threads built adds its line once), its counters
// Interlocked, the injected names read-only; a kernel's refusal slot is written under _refusing, so two threads refused
// the same kernel keep one refusal. RefuseKernels, the process's, is read once as a backend starts.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// Tests and diagnostics: kernels whose pipelines backends started afterwards treat as refused (VK_ERROR_UNKNOWN)
    /// without asking the driver: a kernel name, or "name:sized" to refuse it only with its subgroup-size request (the
    /// retry without it then builds). IDRAK_VULKAN_REFUSE_KERNELS sets it for a process ("batched_matmul_tile,batched_matmul:sized").
    /// </summary>
    internal static IReadOnlyList<string>? RefuseKernels { get; set; } = ParseRefusals(Environment.GetEnvironmentVariable("IDRAK_VULKAN_REFUSE_KERNELS"));

    /// <summary>The names of <see cref="RefuseKernels"/> from a comma list (null when empty).</summary>
    internal static IReadOnlyList<string>? ParseRefusals(string? list) =>
        list?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) is { Length: > 0 } names ? names : null;

    // This backend's refused kernels (taken from RefuseKernels when it started), by kernel object (a name at a width and
    // reduction); guarded by itself. _anyRefused: whether any is (the paths that look them up skip the lookup otherwise).
    private readonly (string Name, bool SizedOnly)[] _injected = Injected();
    // This backend's refusals in the order made (each kernel holds its own at this device's ordinal:
    // VulkanKernel.Refusals), the widths any was refused at (a bit at log2 of the width), and the kernels built without
    // their subgroup-size request (lines for KernelPaths); guarded by _refusing.
    private readonly List<KernelRefusal> _refused = [];
    private readonly List<string> _unsized = [];
    private readonly Lock _refusing = new();
    private long _refusedWidths;
    private volatile bool _anyRefused;

    // The refusal this backend holds for `kernel` (at this device's ordinal), or null.
    private KernelRefusal? RefusalOf(VulkanKernel kernel) =>
        Volatile.Read(ref kernel.Refusals) is { } slots && slots[_ordinal] is KernelRefusal mine && ReferenceEquals(mine.Owner, this) ? mine : null;
    private int _pipelineAttempts;

    private static (string Name, bool SizedOnly)[] Injected() =>
        RefuseKernels is { } names ? [.. names.Select(n => n.EndsWith(":sized", StringComparison.Ordinal) ? (n[..^":sized".Length], true) : (n, false))] : [];

    /// <summary>
    /// A refused kernel: what was tried, the error every later dispatch of it gets (carrying this record: the dispatcher
    /// that catches it hands it back to KernelFellBack), and what ran instead.
    /// </summary>
    private sealed class KernelRefusal : IKernelRefusal
    {
        // `message`: the error's (made here, inside the caller's DeviceException.Handled: reported once, by Refuse).
        public KernelRefusal(VulkanBackend owner, string kernel, int width, string tried, string message, bool injected)
        {
            (Owner, Kernel, Width, Tried, Injected) = (owner, kernel, width, tried, injected);
            Error = new KernelUnavailableException("vulkan", kernel, message) { Refusal = this };
        }

        public VulkanBackend Owner { get; }

        Backend IKernelRefusal.Owner => Owner;

        public string Kernel { get; }

        // Whether the tests' injection (RefuseKernels) refused it, not the driver: no failure of the kernels (KernelFailures).
        public bool Injected { get; }

        public int Width { get; }

        public string Tried { get; }

        public KernelUnavailableException Error { get; }

        // What ran instead ("BatchedMatMul: the host"), in the order found; guarded by itself.
        public List<string> Instead { get; } = [];

        // Each fallback once: Backend.FellBack reports one the first time its operation takes it for this kernel.
        public void FellBack(string operation, string fallback)
        {
            lock (Instead)
            {
                Instead.Add($"{operation}: {fallback}");
            }
        }
    }

    /// <inheritdoc />
    protected override bool BuildsKernelsWhenUsed => true;

    /// <summary>Pipelines this backend asked the driver for (or the injection refused), each attempt counted (tests).</summary>
    internal int PipelineAttempts => Volatile.Read(ref _pipelineAttempts);

    /// <summary>The kernels refused on this backend, by name and width (tests and listings).</summary>
    internal IReadOnlyList<(string Kernel, int Width)> RefusedKernels
    {
        get
        {
            lock (_refusing)
            {
                var named = new List<(string Kernel, int Width)>();
                foreach (var run in Grouped())
                {
                    named.Add((run[0].Kernel, run[0].Width));
                }

                return named;
            }
        }
    }

    /// <summary>Whether the kernel <paramref name="name"/> built for <paramref name="width"/> was refused here.</summary>
    internal bool IsRefused(string name, int width)
    {
        lock (_refusing)
        {
            foreach (var r in _refused)
            {
                if (r.Width == width && r.Kernel == name)
                {
                    return true;                                           // (tests: by its name)
                }
            }
        }

        return false;
    }

    // The driver's refusals (not the injection's) as KernelFailures lists them.
    private string[] RefusalFailures()
    {
        lock (_refusing)
        {
            return [.. _refused.Where(r => !r.Injected).Select(r => string.Create(CultureInfo.InvariantCulture, $"{r.Kernel} at width {r.Width}: {r.Tried}")).Order(StringComparer.Ordinal)];
        }
    }

    // Whether any kernel was refused at `width` (a bit a width).
    private bool RefusedAtWidth(int width) => _anyRefused && (Interlocked.Read(ref _refusedWidths) & (1L << System.Numerics.BitOperations.Log2((uint)width))) != 0;

    // The refusals by name, then width: each name and width one run of its refusals in the order made (a kernel with and
    // without subgroup reductions is two objects), the runs found side by side once sorted. Under _refusing.
    private List<List<KernelRefusal>> Grouped()
    {
        var order = new int[_refused.Count];
        for (int i = 0; i < order.Length; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (a, b) => string.CompareOrdinal(_refused[a].Kernel, _refused[b].Kernel) is var c and not 0 ? c
            : _refused[a].Width != _refused[b].Width ? _refused[a].Width.CompareTo(_refused[b].Width) : a.CompareTo(b));
        var runs = new List<List<KernelRefusal>>();
        foreach (int i in order)
        {
            var r = _refused[i];
            if (runs.Count == 0 || runs[^1][0].Kernel != r.Kernel || runs[^1][0].Width != r.Width)
            {
                runs.Add([]);
            }

            runs[^1].Add(r);
        }

        return runs;
    }

    // Whether the injection refuses this kernel (with its subgroup-size request when `sized`).
    private bool Injects(string name, bool sized)
    {
        foreach (var (kernel, sizedOnly) in _injected)
        {
            if (kernel == name && (sized || !sizedOnly))
            {
                return true;
            }
        }

        return false;
    }

    // Builds the pipeline of `kernel` from `module`: as asked (its required subgroup size and whole subgroups where
    // subgroup size control is on), then without that request where the kernel allows it; or throws its refusal.
    private ulong BuildPipeline(VulkanKernel kernel, ulong module, ulong layout)
    {
        bool sized = kernel.RequiredSubgroupSize > 0 && _sizeControl.Enabled;       // VulkanBackend.SubgroupSize.cs
        bool full = sized && _sizeControl.FullSubgroups;
        int result = CreatePipeline(kernel, module, layout, sized, full, out ulong handle);
        if (result == Success)
        {
            return handle;
        }

        var tried = new List<string>
        {
            sized ? string.Create(CultureInfo.InvariantCulture, $"with subgroups of {kernel.RequiredSubgroupSize}{(full ? ", whole" : "")}: {VulkanDriver.Describe(result)}") : VulkanDriver.Describe(result),
        };
        if (sized && !kernel.SubgroupSizeFixed)
        {
            result = CreatePipeline(kernel, module, layout, sized: false, full: false, out handle);
            if (result == Success)
            {
                AddUnsized(string.Create(CultureInfo.InvariantCulture,
                    $"{kernel.Name} at width {kernel.LocalSizeX}: built without its request for subgroups of {kernel.RequiredSubgroupSize} ({tried[0]})"));
                return handle;
            }

            tried.Add($"without the subgroup-size request: {VulkanDriver.Describe(result)}");
        }
        else if (sized)
        {
            tried.Add("not retried without the request: the kernel is written for that subgroup size");
        }

        throw Refuse(kernel, $"vkCreateComputePipelines {string.Join("; ", tried)}");
    }

    private int CreatePipeline(VulkanKernel kernel, ulong module, ulong layout, bool sized, bool full, out ulong handle)
    {
        Interlocked.Increment(ref _pipelineAttempts);
        handle = 0;
        if (_injected.Length > 0 && Injects(kernel.Name, sized))
        {
            return -13;                                                            // VK_ERROR_UNKNOWN, as a driver answered
        }

        byte* entry = stackalloc byte[] { (byte)'m', (byte)'a', (byte)'i', (byte)'n', 0 };
        var required = new VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
        {
            SType = StructurePipelineShaderStageRequiredSubgroupSizeCreateInfo,
            RequiredSubgroupSize = (uint)kernel.RequiredSubgroupSize,
        };
        // Its creation's feedback (Vulkan 1.3): whether the pipeline cache held it (VulkanBackend.PipelineCache.cs).
        VkPipelineCreationFeedback feedback = default;
        var feedbackInfo = new VkPipelineCreationFeedbackCreateInfo { SType = StructurePipelineCreationFeedbackCreateInfo, PipelineCreationFeedback = &feedback };
        var info = new VkComputePipelineCreateInfo
        {
            SType = StructureComputePipelineCreateInfo,
            PNext = _pipelineFeedback ? &feedbackInfo : null,
            Stage = new VkPipelineShaderStageCreateInfo
            {
                SType = StructurePipelineShaderStageCreateInfo,
                PNext = sized ? &required : null,
                Flags = full ? PipelineStageRequireFullSubgroups : 0,
                Stage = ShaderStageCompute,
                Module = module,
                Name = entry,
            },
            Layout = layout,
            BasePipelineIndex = -1,
            Flags = PipelineStatsFlags,                                    // its statistics kept where they are asked for
        };
        ulong built;
        long began = System.Diagnostics.Stopwatch.GetTimestamp();
        int result = vkCreateComputePipelines(_device, _pipelineCache, 1, &info, null, &built);
        handle = result == Success ? built : 0;
        if (result == Success)
        {
            PipelineBuilt(System.Diagnostics.Stopwatch.GetTimestamp() - began, _pipelineFeedback ? feedback.Flags : 0);
            ReportPipelineStats(kernel, built);                            // IDRAK_VULKAN_PIPELINE_STATS
        }

        return result;
    }

    // Keeps `kernel` refused here and returns the error its dispatches get: reported to telemetry once, here (the
    // dispatches' errors are not reported again).
    private KernelUnavailableException Refuse(VulkanKernel kernel, string tried)
    {
        string message = string.Create(CultureInfo.InvariantCulture,
            $"{Name} could not build Vulkan kernel '{kernel.Name}' at width {kernel.LocalSizeX} ({tried}); it is unavailable on this device, and what uses it runs another variant or its fallback");
        bool injected = _injected.Length > 0 && Injects(kernel.Name, sized: false);
        KernelRefusal refusal;
        bool made = false;
        lock (_refusing)
        {
            if (RefusalOf(kernel) is { } kept)
            {
                refusal = kept;                                            // refused already (another thread's build)
            }
            else
            {
                using (DeviceException.Handled())
                {
                    refusal = new KernelRefusal(this, kernel.Name, kernel.LocalSizeX, tried, message, injected);
                }

                var slots = Volatile.Read(ref kernel.Refusals) ?? Interlocked.CompareExchange(ref kernel.Refusals, new object?[DeviceCount], null) ?? kernel.Refusals!;
                slots[_ordinal] = refusal;
                _refused.Add(refusal);
                _refusedWidths |= 1L << System.Numerics.BitOperations.Log2((uint)Math.Max(1, kernel.LocalSizeX));
                made = true;
            }
        }

        _anyRefused = true;
        if (made && Telemetry.IsEnabled(TelemetryLevel.Devices))
        {
            Telemetry.DeviceFailed(new DeviceFailed("vulkan", null, message, RetriedOnHost: false, Hint: null));
        }

        return refusal.Error;
    }

    // The kept refusal of `kernel`, thrown on its every dispatch after the first (no driver call).
    private void ThrowIfRefused(VulkanKernel kernel)
    {
        if (_anyRefused && RefusalOf(kernel) is { } refusal)
        {
            throw refusal.Error;
        }
    }

    /// <inheritdoc />
    /// <remarks>Noted on the refusal the error carries (KernelRefusal: this backend's own, for the kernel it refused).</remarks>
    protected override void KernelFellBack(string operation, KernelUnavailableException refused, string fallback)
    {
        if (refused.Refusal is { } refusal && ReferenceEquals(refusal.Owner, this))
        {
            refusal.FellBack(operation, fallback);
        }
    }

    private void AddUnsized(string line)
    {
        lock (_refusing)
        {
            if (!_unsized.Contains(line))
            {
                _unsized.Add(line);                                        // once, where two threads built the kernel
            }
        }
    }

    /// <summary>The refused kernels for listings: "none", or each with what was tried and what ran instead.</summary>
    internal string DescribeRefusals()
    {
        if (!_anyRefused)
        {
            return "none";
        }

        // One entry per name and width (a kernel built with and without subgroup reductions is two objects).
        lock (_refusing)
        {
            return string.Join("; ", Grouped().Select(run =>
            {
                // Each fallback is noted once, on the refusal its error carried (KernelFellBack): the run's together.
                var instead = new List<string>();
                foreach (var member in run)
                {
                    lock (member.Instead)
                    {
                        instead.AddRange(member.Instead);
                    }
                }

                var r = run[0];
                return string.Create(CultureInfo.InvariantCulture,
                    $"{r.Kernel} at width {r.Width} ({r.Tried}); instead: {(instead.Count == 0 ? "nothing has needed it since" : string.Join(", ", instead))}");
            }));
        }
    }

    /// <summary>The kernels built without their subgroup-size request, for listings ("none" when every request was kept).</summary>
    internal string DescribeUnsized()
    {
        lock (_refusing)
        {
            return _unsized.Count == 0 ? "none" : string.Join("; ", _unsized.Order(StringComparer.Ordinal));
        }
    }
}
