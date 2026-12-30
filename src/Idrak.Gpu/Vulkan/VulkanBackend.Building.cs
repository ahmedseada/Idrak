// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Kernels a driver may take long to build. A kernel made from an element type's own program is as long as the type needs, and
// some drivers' build time grows faster than the length (12 to 58 s seen for the writer of a block of 256 values, where
// another driver took 6). A caller that has another way to the same bytes asks ReadyWithin: the pipeline is built beside the
// run, waited for a moment (BuildWait), and until it is there the caller goes its other way. What took longer than the wait is
// kept on disk as the driver gives it (vkGetPipelineCacheData), so the next process has it at once.
//
// A measurement whose first call is to end it (VulkanBackend.KernelTrials.cs) needs every candidate's kernels: BuildTogether
// has the driver build them side by side, in about the time of the longest.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>The variable of <see cref="BuildWait"/>: "IDRAK_VULKAN_BUILD_WAIT_MS".</summary>
    internal const string BuildWaitVariable = "IDRAK_VULKAN_BUILD_WAIT_MS";

    /// <summary>
    /// How long, in ms, a call that has another way waits for its kernel to be built (IDRAK_VULKAN_BUILD_WAIT_MS, 2000 unless
    /// set): 0 never waits, a negative number always waits for the kernel.
    /// </summary>
    internal static int BuildWait { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable(BuildWaitVariable), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int ms) ? ms : 2000;

    private readonly ConcurrentDictionary<VulkanKernel, Task> _building = new(ReferenceEqualityComparer.Instance);

    private int _underWay;

    /// <summary>The kernels being built beside the run now.</summary>
    internal int Building => Volatile.Read(ref _underWay);

    /// <summary>
    /// Whether <paramref name="kernel"/> can be dispatched without waiting for the driver: true once it is built, or refused
    /// (its dispatch tells). The first call starts building it and waits up to <see cref="BuildWait"/>, unless
    /// <paramref name="wait"/> is false. Always true in a recording, which has no other way: its dispatch builds the kernel.
    /// </summary>
    private bool ReadyWithin(VulkanKernel kernel, bool wait = true)
    {
        if (kernel.LastPipeline is Pipeline last && ReferenceEquals(last.Owner, this) || BuildWait < 0 || Capturing && _gate.IsHeldByCurrentThread)
        {
            return true;
        }

        if (_building.TryGetValue(kernel, out var known))
        {
            return known.IsCompleted;
        }

        lock (_gate)
        {
            if (_pipelines.ContainsKey(kernel))
            {
                return true;
            }
        }

        // Its own thread: a pool thread held for a minute would starve the run's own work.
        var task = _building.GetOrAdd(kernel, k => new Task(() => BuildBeside(k), TaskCreationOptions.LongRunning));
        Interlocked.Increment(ref _underWay);
        try
        {
            task.Start(TaskScheduler.Default);
        }
        catch (InvalidOperationException)
        {
            Interlocked.Decrement(ref _underWay);
            return task.IsCompleted;                                           // another caller started it
        }

        return ((IAsyncResult)task).AsyncWaitHandle.WaitOne(wait ? BuildWait : 0);
    }

    /// <inheritdoc />
    protected override string? HostReason(ElementType written) =>
        Building > 0 ? $"the driver is still building the kernel that writes {written.Name}; the CPU writes the same bytes until it is there ({BuildWaitVariable})" : null;

    // The kernels a run would dispatch: while set, a dispatch on this thread names its kernel and runs nothing (Enqueue).
    [ThreadStatic]
    private static List<VulkanKernel>? t_named;

    // Has the driver build the kernels `run` dispatches with each of `choices`, side by side, before any of them is timed. One it
    // refuses is kept as refused, and its dispatch throws that.
    private void BuildTogether(int[] choices, Action<int> run)
    {
        List<VulkanKernel> named = [];
        t_named = named;
        try
        {
            foreach (int choice in choices)
            {
                run(choice);
            }
        }
        finally
        {
            t_named = null;
        }

        long began = Stopwatch.GetTimestamp();
        VulkanKernel[] missing;
        lock (_gate)
        {
            missing = [.. named.Distinct().Where(kernel => !_pipelines.ContainsKey(kernel) && !_refused.ContainsKey(kernel))];
        }

        if (missing.Length > 1)
        {
            Parallel.ForEach(missing, ComputeResources.ParallelOptions, BuildApart);
        }

        t_building += Stopwatch.GetTimestamp() - began;
    }

    // BuildApart for a caller that does not wait (ReadyWithin).
    private void BuildBeside(VulkanKernel kernel)
    {
        try
        {
            BuildApart(kernel);
        }
        finally
        {
            Interlocked.Decrement(ref _underWay);
        }
    }

    // Builds the kernel's pipeline without holding the queue; a refusal is kept, and its dispatch throws it.
    private void BuildApart(VulkanKernel kernel)
    {
        long started = Stopwatch.GetTimestamp();
        ulong module = 0, cache = 0;
        string? file = KeptPipelineFile(kernel);
        try
        {
            using var handled = DeviceException.Handled();
            ulong layout;
            lock (_gate)
            {
                ThrowIfRefused(kernel);
                (module, layout) = ModuleOf(kernel);
            }

            byte[]? kept = ReadKept(file);
            fixed (byte* data = kept)
            {
                var info = new VkPipelineCacheCreateInfo { SType = StructurePipelineCacheCreateInfo, InitialDataSize = (nuint)(kept?.Length ?? 0), InitialData = data };
                Check(vkCreatePipelineCache(_device, &info, null, out cache), nameof(vkCreatePipelineCache));
            }

            ulong handle = BuildPipeline(kernel, module, layout, cache);
            lock (_gate)
            {
                if (!_pipelines.TryAdd(kernel, new Pipeline(handle, layout, this)))
                {
                    vkDestroyPipeline(_device, handle, null);                  // a recording built it meanwhile
                }
            }

            if (file is not null && Stopwatch.GetElapsedTime(started).TotalMilliseconds > Math.Max(100, BuildWait))
            {
                Keep(file, cache);
            }
        }
        catch (DeviceException)
        {
            // Refused (kept), or the driver's own failure: the dispatch builds it again and reports what it meets.
        }
        finally
        {
            if (cache != 0)
            {
                vkDestroyPipelineCache(_device, cache, null);
            }

            if (module != 0)
            {
                vkDestroyShaderModule(_device, module, null);
            }
        }
    }

    // Before the device goes: a build under way holds it.
    private void EndBuilding()
    {
        foreach (var task in _building.Values)
        {
            ((IAsyncResult)task).AsyncWaitHandle.WaitOne();
        }

        _building.Clear();
    }

    // Where a kernel's built form is kept: beside the tuning file, by device, driver and the kernel's own words; null where
    // nothing is kept.
    private string? KeptPipelineFile(VulkanKernel kernel)
    {
        if (TuningCacheFile is not { } tuning || Path.GetDirectoryName(Path.GetFullPath(tuning)) is not { } folder)
        {
            return null;
        }

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(System.Text.Encoding.UTF8.GetBytes(TuningKey()));
        hash.AppendData(MemoryMarshal.AsBytes<int>([kernel.RequiredSubgroupSize, _physical.Facts.DriverVersion is var version ? (int)version : 0, Limits.InfNanPreserve ? 1 : 0]));
        hash.AppendData(MemoryMarshal.AsBytes<uint>(kernel.Spirv));
        return Path.Combine(folder, "pipelines", Convert.ToHexStringLower(hash.GetHashAndReset().AsSpan(0, 16)) + ".bin");
    }

    // The driver checks what it is given (its header names the device and the driver's build): stale data is only not used.
    private static byte[]? ReadKept(string? file)
    {
        try
        {
            return file is not null && File.Exists(file) ? File.ReadAllBytes(file) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private void Keep(string file, ulong cache)
    {
        nuint size = 0;
        if (vkGetPipelineCacheData(_device, cache, &size, null) != Success || size == 0 || size > int.MaxValue)
        {
            return;
        }

        byte[] data = new byte[(int)size];
        fixed (byte* into = data)
        {
            if (vkGetPipelineCacheData(_device, cache, &size, into) != Success)
            {
                return;
            }
        }

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            string made = $"{file}.{Environment.ProcessId}";
            File.WriteAllBytes(made, data);
            File.Move(made, file, overwrite: true);                            // whole or not at all, whichever process writes it
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not kept: the next process builds it again.
        }
    }
}
