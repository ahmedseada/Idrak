// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The device's pipeline cache kept on disk (VulkanPipelineCacheFile): the device's own backend (Device.Backend, which
// lives for the process) makes its VkPipelineCache from the kept file where it is this device's and driver's, and writes
// the cache back where pipelines were built since and its data grew: a short while after the last pipeline was built
// (PipelineSaveQuiet, so a long run keeps what its first pass compiled), when asked (ComputeResources.FlushCaches: a command
// line's end, before its last output, so a run shorter than the quiet still reports its pipelines), when it is disposed
// and when the process exits.
// Past the size bound the file is deleted instead, so the next process starts empty and keeps only its own pipelines.
// A separate or a test's backend keeps its cache in memory alone. Each pipeline's creation is timed, and where the device
// reports creation feedback (Vulkan 1.3) counted as found in the cache or compiled: each write reports the process's
// pipelines (KernelsLoaded: how many, how many from the cache, the time building them, the data's size).
internal sealed unsafe partial class VulkanBackend
{
    // The file this device's pipelines are kept in (null: kept in memory alone), what it gave the cache and why it was
    // dropped (null: read, or none), and the data's size at the last write (or as read).
    private string? _pipelineCacheFile;
    private readonly string? _pipelineCacheForTests;                       // a test's backend's file (CreateWithPipelineCache)
    private long _pipelineCacheRead;
    private string? _pipelineCacheRefusal;
    private long _pipelineCacheKept = -1;

    // The process's pipelines: built, found in the cache (creation feedback), with feedback at all, the time building them
    // (Stopwatch ticks), and the built count at the last write.
    private int _pipelinesBuilt, _pipelinesFromCache, _pipelinesWithFeedback, _pipelinesAtWrite;
    private long _pipelineBuildTicks;

    // Whether pipelines' creation reports feedback (Vulkan 1.3), the writes' gate, the timer that writes after the quiet,
    // and whether the cache was closed (disposed: nothing written after).
    private bool _pipelineFeedback;
    private readonly object _pipelineCacheGate = new();
    private Timer? _pipelineWriteTimer;
    private bool _pipelineCacheClosed;

    // How long after the last pipeline was built the cache is written (a pass compiles its kernels in a burst).
    private const int PipelineSaveQuiet = 2000;

    /// <summary>The pipeline cache's file (null: kept in memory alone) and what this process did with it.</summary>
    internal (string? File, long BytesRead, string? Refusal, int Built, int FromCache, int WithFeedback, TimeSpan Building) PipelineCacheState =>
        (_pipelineCacheFile, _pipelineCacheRead, _pipelineCacheRefusal, Volatile.Read(ref _pipelinesBuilt), Volatile.Read(ref _pipelinesFromCache),
            Volatile.Read(ref _pipelinesWithFeedback), Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _pipelineBuildTicks)));

    // The cache made with the kept file's data where it is this device's (else, and where the driver refuses the data,
    // empty); the process's exit writes it back (the device's own backend).
    private void CreatePipelineCache()
    {
        _pipelineFeedback = _features.ApiVersion >= MakeVersion(1, 3);
        byte[]? kept = null;
        if ((_pipelineCacheForTests ?? (_processWide ? VulkanPipelineCacheFile.PathFor(TuningCacheFile, DeviceKey(_physical.Facts, _physical.DeviceName)) : null)) is { } path)
        {
            _pipelineCacheFile = path;
            kept = VulkanPipelineCacheFile.Load(path, VulkanPipelineCacheFile.Identity.Of(_physical.Facts), VulkanPipelineCacheFile.MaxBytes, out _pipelineCacheRefusal);
        }

        int result;
        fixed (byte* data = kept)
        {
            var info = new VkPipelineCacheCreateInfo { SType = StructurePipelineCacheCreateInfo, InitialDataSize = (nuint)(kept?.Length ?? 0), InitialData = data };
            result = vkCreatePipelineCache(_device, &info, null, out _pipelineCache);
        }

        if (result != Success && kept is not null)
        {
            // The driver refused the kept data: dropped, the cache made empty.
            _pipelineCacheRefusal = $"the driver refused its data ({VulkanDriver.Describe(result)})";
            VulkanPipelineCacheFile.Delete(_pipelineCacheFile!);
            kept = null;
            var empty = new VkPipelineCacheCreateInfo { SType = StructurePipelineCacheCreateInfo };
            result = vkCreatePipelineCache(_device, &empty, null, out _pipelineCache);
        }

        Check(result, nameof(vkCreatePipelineCache));
        _pipelineCacheRead = kept?.Length ?? 0;
        _pipelineCacheKept = kept?.Length ?? -1;
        if (_pipelineCacheFile is not null)
        {
            AppDomain.CurrentDomain.ProcessExit += WritePipelineCacheAtExit;
        }
    }

    // A pipeline was built (in `ticks`): counted, found in the cache where its feedback says so; the write armed for the quiet after.
    private void PipelineBuilt(long ticks, uint feedback)
    {
        Interlocked.Increment(ref _pipelinesBuilt);
        Interlocked.Add(ref _pipelineBuildTicks, ticks);
        if ((feedback & PipelineCreationFeedbackValid) != 0)
        {
            Interlocked.Increment(ref _pipelinesWithFeedback);
            if ((feedback & PipelineCreationFeedbackApplicationCacheHit) != 0)
            {
                Interlocked.Increment(ref _pipelinesFromCache);
            }
        }

        if (_pipelineCacheFile is null)
        {
            return;
        }

        lock (_pipelineCacheGate)
        {
            if (!_pipelineCacheClosed)
            {
                _pipelineWriteTimer ??= new Timer(static state => ((VulkanBackend)state!).WritePipelineCacheQuietly(), this, System.Threading.Timeout.Infinite, System.Threading.Timeout.Infinite);
                _pipelineWriteTimer.Change(PipelineSaveQuiet, System.Threading.Timeout.Infinite);
            }
        }
    }

    private void WritePipelineCacheAtExit(object? sender, EventArgs e) => WritePipelineCacheQuietly();

    // ComputeResources.FlushCaches: the cache written now where pipelines were built since its last write (and reported).
    internal override void FlushCaches() => WritePipelineCacheQuietly();

    // A write from the timer or the process's exit: what fails is left (the cache stays in memory; nothing thrown there).
    private void WritePipelineCacheQuietly()
    {
        try
        {
            WritePipelineCache();
        }
        catch (Exception e) when (e is VulkanException or IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
        }
    }

    /// <summary>
    /// Writes the pipeline cache's data to its file where pipelines were built since the last write and the data grew
    /// (VulkanPipelineCacheFile.Store); past the size bound, deletes the file instead. Reports the process's pipelines
    /// (KernelsLoaded) where pipelines were built since. Returns what it did ("written", "unchanged", ...; null: nothing to do).
    /// </summary>
    internal string? WritePipelineCache()
    {
        lock (_pipelineCacheGate)
        {
            if (_pipelineCacheFile is not { } path || _pipelineCacheClosed || _pipelineCache == 0)
            {
                return null;
            }

            int built = Volatile.Read(ref _pipelinesBuilt);
            if (built == _pipelinesAtWrite)
            {
                return null;
            }

            nuint size = 0;
            if (vkGetPipelineCacheData(_device, _pipelineCache, &size, null) != Success)
            {
                return null;
            }

            _pipelinesAtWrite = built;
            long bytes = (long)size, max = VulkanPipelineCacheFile.MaxBytes;
            string outcome;
            if (bytes == _pipelineCacheKept)
            {
                outcome = "nothing new to keep";
            }
            else if (bytes > max || bytes > Array.MaxLength)
            {
                VulkanPipelineCacheFile.Delete(path);
                _pipelineCacheKept = bytes;
                outcome = string.Create(CultureInfo.InvariantCulture, $"{bytes} bytes, past the bound of {max}: the file deleted, the next process keeps its own");
            }
            else
            {
                var data = GC.AllocateUninitializedArray<byte>((int)bytes);
                nuint got = size;
                int result;
                fixed (byte* at = data)
                {
                    result = vkGetPipelineCacheData(_device, _pipelineCache, &got, at);
                }

                if (result != Success && result != Incomplete)
                {
                    return null;
                }

                bytes = (long)got;                                         // (Incomplete: as much as there was room for, still valid)
                outcome = VulkanPipelineCacheFile.Store(path, VulkanPipelineCacheFile.Identity.Of(_physical.Facts), data.AsSpan(0, (int)bytes))
                    ? "written" : "not written (the folder refused it)";
                _pipelineCacheKept = bytes;
            }

            ReportPipelines(bytes, outcome);
            return outcome;
        }
    }

    // The process's pipelines so far, as a kernel set loaded (TelemetryLevel.Devices): from the cache where every one was.
    private void ReportPipelines(long bytes, string outcome)
    {
        if (!Telemetry.IsEnabled(TelemetryLevel.Devices))
        {
            return;
        }

        var (file, read, refusal, built, hits, withFeedback, building) = PipelineCacheState;
        Telemetry.KernelsLoaded(new KernelsLoaded($"vulkan:{_ordinal}", "vulkan", built, withFeedback == built && hits == built && built > 0, building, bytes,
            $"{DescribePipelines(built, hits, withFeedback)}; {file}: {(refusal is not null ? $"dropped ({refusal})" : read > 0 ? string.Create(CultureInfo.InvariantCulture, $"{read} bytes read") : "none kept")}; {outcome}"));
    }

    // The pipelines built and how many the cache held, as the feedback tells (where it is reported).
    private static string DescribePipelines(int built, int hits, int withFeedback) =>
        withFeedback == 0
            ? string.Create(CultureInfo.InvariantCulture, $"{built} pipelines built (the device reports no creation feedback)")
            : string.Create(CultureInfo.InvariantCulture, $"{built} pipelines built, {hits} found in the pipeline cache, {withFeedback - hits} compiled");

    // The pipeline cache, for the device's facts.
    private string DescribePipelineCache()
    {
        var (file, read, refusal, built, hits, withFeedback, building) = PipelineCacheState;
        string kept = file is null
            ? _processWide ? "kept in memory alone (IDRAK_VULKAN_PIPELINE_CACHE off, or no tuning cache)" : "kept in memory alone (a separate backend)"
            : refusal is not null ? $"{file}: dropped ({refusal})"
            : read > 0 ? string.Create(CultureInfo.InvariantCulture, $"{file}: {read} bytes read") : $"{file}: none kept yet";
        return string.Create(CultureInfo.InvariantCulture, $"{kept}; {DescribePipelines(built, hits, withFeedback)} in {building.TotalMilliseconds:0} ms");
    }

    // Disposing: the cache written a last time and closed (the timer stopped, the exit's write dropped).
    private void ClosePipelineCache()
    {
        WritePipelineCacheQuietly();
        lock (_pipelineCacheGate)
        {
            _pipelineCacheClosed = true;
            _pipelineWriteTimer?.Dispose();
            _pipelineWriteTimer = null;
        }

        if (_pipelineCacheFile is not null)
        {
            AppDomain.CurrentDomain.ProcessExit -= WritePipelineCacheAtExit;
        }
    }
}
