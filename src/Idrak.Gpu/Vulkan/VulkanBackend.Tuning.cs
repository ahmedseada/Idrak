// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Runtime policy no reported limit settles is measured on the device in use when the backend starts, the way the CUDA
// backend measures its kernel choices (CudaBackend.Tuning.cs): candidates take turns over several rounds and the median
// of each counts; the faster wins, and candidates within 3 % of each other tie and are re-timed head to head, the faster
// winning by any amount (the owner's tie rule: no default keeps a tie). Measured: whether dispatches push their
// descriptors, how many commands a batch takes before it is submitted, and how many submitted batches the host runs
// ahead of. A few tens of milliseconds, once: the results are kept on disk per device and driver (deviceUUID,
// driverUUID, driver version), so later processes read them, and a new driver measures again. Each keeps an
// environment override (IDRAK_VULKAN_HIDE=push, IDRAK_VULKAN_BATCH_COMMANDS, IDRAK_VULKAN_IN_FLIGHT).
//
// The cache is a tab-separated text file, one line per device, driver and choice (key, value, device name for people
// reading it), in the library's cache folder (ComputeResources.CacheFolder: IDRAK_CACHE or ~/.cache/idrak) under
// vulkan/; it follows IDRAK_TUNING_CACHE as the other backends' choices do (0 keeps nothing, a folder holds
// vulkan-tuning.tsv), and IDRAK_VULKAN_TUNING_CACHE, where set, names another file (or 0 keeps nothing) over it.
internal sealed unsafe partial class VulkanBackend
{

    /// <summary>
    /// The share of host time a batch's submission may take: a batch holds enough commands that recording them takes
    /// 1 / SubmitShare times as long as submitting it (the device waits at most that long for a burst's first batch).
    /// </summary>
    private const double SubmitShare = 0.05;

    /// <summary>
    /// The file measured runtime choices are kept in (null: not kept); tests point it elsewhere. Read when a device first
    /// reads or keeps its choices, not when the type starts, so a cache folder an app sets at start-up takes effect.
    /// </summary>
    internal static string? TuningCacheFile
    {
        get => Volatile.Read(ref s_tuningCacheFileSet) ? s_tuningCacheFile : DefaultTuningCacheFile();
        set
        {
            s_tuningCacheFile = value;
            Volatile.Write(ref s_tuningCacheFileSet, true);
        }
    }

    private static string? s_tuningCacheFile;
    private static bool s_tuningCacheFileSet;

    /// <summary>Tests: <see cref="TuningCacheFile"/> follows the settings again (as before a value was set).</summary>
    internal static void UseDefaultTuningCacheFile() => Volatile.Write(ref s_tuningCacheFileSet, false);

    /// <summary>How the runtime policy was chosen: "measured", "cached" or "override" (descriptor mode).</summary>
    public string PushDescriptorsChoice { get; private set; } = "measured";

    /// <summary>Commands per batch before it is submitted on its own.</summary>
    internal int MaxBatchCommands => _maxBatchCommands;

    /// <summary>Submitted batches the host runs ahead of before it waits for the oldest.</summary>
    internal int MaxInFlight => _maxInFlight;

    /// <summary>What the start-up measurement found (zeros when the choices came from the cache or overrides).</summary>
    internal RuntimeMeasurement Measured { get; private set; }

    /// <summary>
    /// Medians of the start-up measurement, in µs: a dispatch with pushed descriptors and with sets (recording, submission
    /// and the device's run together; 0 for a mode the device lacks), recording one dispatch in the chosen mode, submitting
    /// a batch, and a one-command batch's round trip (submission to fence).
    /// </summary>
    internal readonly record struct RuntimeMeasurement(double Pushed, double Sets, double Record, double Submit, double RoundTrip);

    // The file as the settings name it: IDRAK_VULKAN_TUNING_CACHE where set (a path: the file; off: none), else as every
    // backend's record follows IDRAK_TUNING_CACHE (off: none; a folder: vulkan-tuning.tsv in it, beside the CUDA, HIP and
    // CPU choices), else <cache>/vulkan/tuning.tsv.
    internal static string? DefaultTuningCacheFile()
    {
        string? setting = Environment.GetEnvironmentVariable("IDRAK_VULKAN_TUNING_CACHE");
        if (!string.IsNullOrEmpty(setting))
        {
            return Idrak.Abstraction.Devices.TuningFiles.IsOff(setting) ? null : setting;
        }

        string? tuning = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        if (Idrak.Abstraction.Devices.TuningFiles.IsOff(tuning))
        {
            return null;
        }

        if (tuning?.Trim() is { Length: > 0 } folder && folder is not "1" && !folder.Equals("true", StringComparison.OrdinalIgnoreCase)
            && !folder.Equals("on", StringComparison.OrdinalIgnoreCase))
        {
            return Path.Combine(folder, "vulkan-tuning.tsv");
        }

        return Path.Combine(ComputeResources.CacheFolder, "vulkan", "tuning.tsv");
    }

    // The cache key prefix of this device and driver: by what the device reports, never its ordinal (vulkan:N), so a
    // choice stays with its device whatever order the devices come in.
    // A device listed again with its storages in system memory keeps its own choices (its memory measures apart).
    private string TuningKey() => $"{DeviceKey(_physical.Facts, _physical.DeviceName)}{(_physical.SystemMemory ? "-system-memory" : "")}/{_physical.Facts.DriverUuid:N}/{_physical.Facts.DriverVersion:X}/{PowerSource.Current}";

    /// <summary>
    /// What names a device in the tuning cache: its deviceUUID, or (a device reporting none: all zeros) its PCI address
    /// when reported and its name, so two such devices never share cached choices.
    /// </summary>
    internal static string DeviceKey(VulkanDeviceFacts facts, string name)
    {
        if (facts.DeviceUuid != Guid.Empty)
        {
            return facts.DeviceUuid.ToString("N");
        }

        string pci = facts.PciAddress is { } a ? $"{a.Domain:x}.{a.Bus:x}.{a.Device:x}.{a.Function:x}-" : "";
        var text = new System.Text.StringBuilder("nouuid-").Append(pci);
        foreach (char c in name)
        {
            text.Append(char.IsLetterOrDigit(c) || c is '-' or '.' ? c : '_');
        }

        return text.ToString();
    }

    // The cached choices of this device and driver, by slot (VulkanBackend.DeviceChoices.cs; null where there is none).
    private string?[] CachedChoices()
    {
        var choices = new string?[ChoiceSlots];
        string? file = TuningCacheFile;
        if (file is null)
        {
            return choices;
        }

        try
        {
            if (File.Exists(file))
            {
                string prefix = TuningKey() + "/";
                foreach (string line in File.ReadLines(file))
                {
                    string[] fields = line.Split('\t');
                    if (fields.Length >= 2 && fields[0].StartsWith(prefix, StringComparison.Ordinal) && SlotOf(fields[0].AsSpan(prefix.Length)) is int slot and >= 0)
                    {
                        choices[slot] = fields[1];
                    }
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
        }

        return choices;
    }

    // Keeps `choices` (by slot; null: left as it is) for this device and driver, replacing the lines of the same slots (best
    // effort: a read-only or busy cache only means measuring again).
    private void CacheChoices(string?[] choices)
    {
        string? file = TuningCacheFile;
        if (file is null)
        {
            return;
        }

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(file))!);
            using var held = Idrak.Abstraction.Devices.TuningFiles.Lock(file);           // another process's merge waits: both keep their lines
            string prefix = TuningKey() + "/";
            // Other choices of this device and driver stay (the runtime policy and the storage memory are kept apart).
            var lines = new List<string>();
            foreach (string line in File.Exists(file) ? File.ReadAllLines(file) : [])
            {
                int tab = line.IndexOf('\t', StringComparison.Ordinal);
                bool replaced = tab > prefix.Length && line.StartsWith(prefix, StringComparison.Ordinal)
                                && SlotOf(line.AsSpan(prefix.Length, tab - prefix.Length)) is int slot and >= 0 && choices[slot] is not null;
                if (!replaced)
                {
                    lines.Add(line);
                }
            }

            for (int slot = 0; slot < choices.Length; slot++)
            {
                if (choices[slot] is { } value)
                {
                    lines.Add($"{prefix}{SlotName(slot)}\t{value}\t{_physical.DeviceName} ({_physical.Driver})");
                }
            }
            string temporary = $"{file}.{Environment.ProcessId}.{Environment.CurrentManagedThreadId}.tmp";
            File.WriteAllLines(temporary, lines);
            File.Move(temporary, file, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
        }
    }

    // Decides the runtime policy: overrides first (`requestedPush` from a test; IDRAK_VULKAN_HIDE=push has none), then the
    // cached measurement of this device and driver, else a measurement now. Pushing descriptors writes the storages into
    // the command buffer instead of allocating and updating a set (less host work), but how a driver runs either is its
    // own matter (a CPU driver, lavapipe, ran sets faster per dispatch); so it is measured, host and device time together
    // as a step pays them, and neither mode is the default a tie goes to.
    private void TuneRuntime(bool? requestedPush)
    {
        bool canPush = _pushDescriptorSet != null;
        var cached = CachedChoices();
        bool complete = cached[PushSlot] is not null && cached[BatchCommandsSlot(false)] is not null && cached[InFlightSlot(false)] is not null
                        && cached[BatchUsSlot(false)] is not null
                        && (!canPush || (cached[BatchCommandsSlot(true)] is not null && cached[InFlightSlot(true)] is not null && cached[BatchUsSlot(true)] is not null));
        if (!complete)
        {
            var (measurement, choices) = MeasureRuntime(canPush);
            Measured = measurement;
            CacheChoices(choices);
            cached = choices;
            PushDescriptorsChoice = "measured";
        }
        else
        {
            PushDescriptorsChoice = "cached";
        }

        _usePush = canPush && (requestedPush ?? cached[PushSlot] == "1");
        if (canPush && requestedPush is not null)
        {
            PushDescriptorsChoice = "override";
        }

        _maxBatchCommands = PositiveSetting("IDRAK_VULKAN_BATCH_COMMANDS") ?? Parse(cached[BatchCommandsSlot(_usePush)]);
        _maxInFlight = PositiveSetting("IDRAK_VULKAN_IN_FLIGHT") ?? Parse(cached[InFlightSlot(_usePush)]);
        _batchTicks = Has(VulkanFeatures.SubmitParts) && double.TryParse(cached[BatchUsSlot(_usePush)], NumberStyles.Float, CultureInfo.InvariantCulture, out double partUs) && partUs > 0
            ? (long)Math.Ceiling(partUs * Stopwatch.Frequency / 1e6) : 0;
        PrepareBatches();

        static int Parse(string? text) => int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) && value > 0 ? value : 1;
    }

    // The cached choice of the descriptor mode (its name follows the rule and the probe it was made by: settled turns, a tie
    // re-timed head to head).
    private const string PushKey = "push-descriptors/3";

    // The descriptor probe: rounds of timed runs (odd: a median), and the host time both modes run in turns before them, at
    // least and at most (ms).
    private const int DescriptorRounds = 15;
    private const float DescriptorWarmMs = 500f, DescriptorWarmMaxMs = 3000f;

    // Measures the runtime policy: an empty kernel binding three storages, dispatched in runs of a thousand and as
    // single-command batches. First both modes run in turns until their times settle (TuneTiming.Warm over the host's
    // time: at least DescriptorWarmMs, then two windows alike within 2 %): a process opening its first device runs the
    // dispatch path's code as first compiled, and timed so (200 dispatches a run, 7 rounds, no turns first) the probe
    // ranked the modes the other way round from the code settled, and later backends of the same process either way; a
    // step runs the code settled. Then DescriptorRounds rounds, the modes
    // forwards in even rounds and backwards in odd ones, each run after an untimed one (medians count). Returns the
    // medians and the choices for both modes:
    // - the descriptor mode whose dispatch (recording, submission and the device's run, as a step pays them) is faster;
    //   within 3 % of each other (TuneTiming.Margin) the modes tie and are re-timed head to head (TuneTiming.HeadToHead:
    //   runs of the same dispatches in turns A B B A), the faster winning by any amount: neither is the default;
    // - batch commands: as many as take 1 / SubmitShare times a submission's cost to record (submission costs at most
    //   SubmitShare of the host's time); and that time itself (batch-us), the host time a batch is recorded for before it
    //   goes to the device in part while the rest is recorded (a model's pass, whose host time per command is far more
    //   than this empty kernel's);
    // - batches in flight: enough that the batches the host records while one batch makes its round trip through the
    //   device fit, plus the one being waited for (at least two: one running while the next is recorded).
    // Leaves no pipeline or storage behind, and resets the dispatch counters.
    private (RuntimeMeasurement, string?[]) MeasureRuntime(bool canPush)
    {
        const int Count = 1000, Rounds = DescriptorRounds, Bindings = 3;
        int[] modes = canPush ? [0, 1] : [1];                              // 0: pushed, 1: sets
        var kernels = new VulkanKernel[2];
        for (int mode = 0; mode < 2; mode++)
        {
            var builder = new KernelBuilder("runtime-probe", 1);
            for (int i = 0; i < Bindings; i++)
            {
                builder.Buffer($"b{i}");
            }

            var built = builder.Build();
            kernels[mode] = new VulkanKernel(built);
        }

        var storages = new Storage[Bindings];
        for (int i = 0; i < Bindings; i++)
        {
            storages[i] = Allocate(1, zeroed: false);
        }

        var dispatch = new[] { new List<double>(), new List<double>() };
        double pushedUs = 0, setsUs = 0;
        float warmedMs = 0;
        bool push = false;
        double[]? retimed = null;
        TuneRounds? rounds = null;                                         // a tie's head to head rounds, for the log
        var record = new[] { new List<double>(), new List<double>() };
        var submit = new[] { new List<double>(), new List<double>() };
        var roundTrip = new[] { new List<double>(), new List<double>() };
        (_maxBatchCommands, _maxInFlight) = (Count + 1, 1);                // the measurement submits by itself
        try
        {
            // One run: `count` dispatches recorded, then submitted, then waited for; the three times in µs.
            (double Record, double Submit, double Wait) Run(int mode, int count)
            {
                _usePush = mode == 0;
                long start = Stopwatch.GetTimestamp();
                lock (_gate)
                {
                    for (int i = 0; i < count; i++)
                    {
                        Dispatch(kernels[mode], 1, 1, 1, storages, []);
                    }

                    long recorded = Stopwatch.GetTimestamp();
                    Submit();
                    long submitted = Stopwatch.GetTimestamp();
                    WaitUntil(ulong.MaxValue);
                    long done = Stopwatch.GetTimestamp();
                    return (Stopwatch.GetElapsedTime(start, recorded).TotalMicroseconds, Stopwatch.GetElapsedTime(recorded, submitted).TotalMicroseconds,
                        Stopwatch.GetElapsedTime(submitted, done).TotalMicroseconds);
                }
            }

            foreach (int mode in modes)
            {
                Run(mode, Count);                                          // builds the pipeline, untimed
            }

            // Both modes in turns until their times settle (the dispatch path's code compiled for speed, the clocks up).
            warmedMs = TuneTiming.Warm(() =>
            {
                double us = 0;
                foreach (int mode in modes)
                {
                    var (r, s, w) = Run(mode, Count);
                    us += r + s + w;
                }

                return (float)(us / 1000);
            }, DescriptorWarmMs, DescriptorWarmMaxMs, windowMs: 25f, tolerance: 0.02f);

            for (int round = 0; round < Rounds; round++)
            {
                for (int k = 0; k < modes.Length; k++)
                {
                    int mode = modes[round % 2 == 0 ? k : modes.Length - 1 - k];
                    Run(mode, Count);                                      // untimed: the run before is the other mode's
                    var (r, s, w) = Run(mode, Count);
                    dispatch[mode].Add((r + s + w) / Count);
                    record[mode].Add(r / Count);
                    var (_, s1, w1) = Run(mode, 1);
                    submit[mode].Add(s1);
                    roundTrip[mode].Add(s1 + w1);
                }
            }

            // The descriptor mode: the faster dispatch; a tie within the margin re-timed head to head (each turn a run of
            // Count dispatches after an untimed one, µs a dispatch), the faster by any amount.
            pushedUs = canPush ? Median(dispatch[0]) : 0;
            setsUs = Median(dispatch[1]);
            if (canPush)
            {
                float[] medians = [(float)pushedUs, (float)setsUs];
                Span<int> tie = stackalloc int[2];
                int members = TuneTiming.TieSet(medians, TuneTiming.Margin, tie);
                push = tie[0] == 0;
                if (members > 1)
                {
                    var totals = new double[2];
                    float Time(int mode)
                    {
                        Run(mode, Count);
                        var (r, s, w) = Run(mode, Count);
                        float us = (float)((r + s + w) / Count);
                        totals[mode] += us;
                        return us;
                    }

                    rounds = TuneRounds.Settings();
                    push = tie[TuneTiming.HeadToHead(tie[..members], Time, TuneTiming.Rounds, rounds)] == 0;
                    retimed = totals;
                }
            }
        }
        finally
        {
            lock (_gate)
            {
                SubmitAndWait();
                foreach (var kernel in kernels)
                {
                    if (Volatile.Read(ref kernel.Pipelines) is { } slots && slots[_ordinal] is Pipeline pipeline && ReferenceEquals(pipeline.Owner, this)
                        && !pipeline.Destroyed)
                    {
                        vkDestroyPipeline(_device, pipeline.Handle, null);
                        pipeline.Destroyed = true;                       // its kernel builds it again (PipelineOf)
                        slots[_ordinal] = null;
                    }
                }

                // Descriptor pools were sized for the measurement's batches: new ones follow the chosen batch size.
                foreach (var batch in _free.Append(_batch))
                {
                    foreach (var pool in batch.Pools)
                    {
                        vkDestroyDescriptorPool(_device, pool.Handle, null);
                    }

                    batch.Pools.Clear();
                    batch.Pool = 0;
                }

                (Dispatches, Submissions, Barriers) = (0, 0, 0);
            }

            foreach (var storage in storages)
            {
                storage.Release();
            }
        }

        double pushed = pushedUs, sets = setsUs;
        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune descriptors (a dispatch's host and device time, µs, medians of {Rounds} rounds of {Count} after {warmedMs:F0} ms of turns until settled): pushed {(canPush ? pushed.ToString("F3", CultureInfo.InvariantCulture) : "-")}, sets {sets:F3}")
                + (retimed is null ? "" : string.Create(CultureInfo.InvariantCulture,
                    $", tie re-timed head to head ({rounds?.Said}, each round {Count} dispatches, totals µs a dispatch: pushed {retimed[0]:F2}, sets {retimed[1]:F2})"))
                + $" -> {(push ? "pushed" : "sets")}");
        }

        var choices = new string?[ChoiceSlots];
        choices[PushSlot] = push ? "1" : "0";
        foreach (int mode in modes)
        {
            double recordUs = Math.Max(Median(record[mode]), 1e-3), submitUs = Median(submit[mode]), tripUs = Median(roundTrip[mode]);
            int batch = (int)Math.Clamp(Math.Ceiling(submitUs / (SubmitShare * recordUs)), 1, int.MaxValue);
            int inFlight = (int)Math.Clamp(Math.Ceiling(tripUs / (batch * recordUs)) + 1, 2, int.MaxValue);
            bool pushedMode = mode == 0;
            choices[BatchCommandsSlot(pushedMode)] = batch.ToString(CultureInfo.InvariantCulture);
            choices[InFlightSlot(pushedMode)] = inFlight.ToString(CultureInfo.InvariantCulture);
            choices[BatchUsSlot(pushedMode)] = (submitUs / SubmitShare).ToString("F1", CultureInfo.InvariantCulture);
        }

        int chosen = push ? 0 : 1;
        var measurement = new RuntimeMeasurement(Math.Round(pushed, 2), Math.Round(sets, 2), Math.Round(Median(record[chosen]), 3),
            Math.Round(Median(submit[chosen]), 1), Math.Round(Median(roundTrip[chosen]), 1));
        return (measurement, choices);
    }

    private static double Median(List<double> values)
    {
        if (values.Count == 0)
        {
            return 0;
        }

        values.Sort();
        int middle = values.Count / 2;
        return values.Count % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
    }

    // A positive count from the environment variable `name`, or null.
    private static int? PositiveSetting(string name) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) && value > 0 ? value : null;

    // A positive byte count from the environment variable `name`, or null.
    private static long? BytesSetting(string name) =>
        long.TryParse(Environment.GetEnvironmentVariable(name), NumberStyles.Integer, CultureInfo.InvariantCulture, out long value) && value > 0 ? value : null;
}
