// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The queue's trace (diagnostics, off by default): IDRAK_VULKAN_PROFILE=FILE appends a line to FILE for every command
// recorded (a dispatch with its kernel's name and workgroups, a copy, a fill, a recorded graph replayed with its commands),
// every pipeline built (its kernel's name, the build's time and the calls that asked for it),
// every batch submitted (its commands and barriers, the device time from its first command's start to its last's end on
// two timestamps, the host's time waiting for its fence), every graph recorded, and every read and write of device memory
// by the host (its bytes): what a pass submits, waits for and reads back, without changing what runs (two timestamps a
// batch). IDRAK_VULKAN_PROFILE_COMMANDS=1 also times each command alone on the device (a barrier and a timestamp before
// it, a timestamp after it) and records no graphs, so a decoding step's commands are timed one by one: each command's own
// device time, at the cost of the overlap the pass has without the barriers. IDRAK_VULKAN_PROFILE_REPLAYS=1 also times each
// graph replayed on the device, as it runs (a timestamp as the queue reaches it and one after its last command, nothing
// else added): a "replay" line with its start and end in device microseconds since the backend's first timed replay, so a
// decoding step's device time and the device's idle time between steps (submission, the host's work, launches) read apart.
// The lines are tab-separated, written as each batch's fence is waited for; the times in microseconds.
internal sealed unsafe partial class VulkanBackend
{
    private static readonly string? s_profileFile = Environment.GetEnvironmentVariable("IDRAK_VULKAN_PROFILE") is { Length: > 0 } file ? file : null;

    /// <summary>Whether every command is timed alone (IDRAK_VULKAN_PROFILE_COMMANDS=1 with IDRAK_VULKAN_PROFILE set): no graphs then.</summary>
    internal static readonly bool ProfileCommands = s_profileFile is not null && Environment.GetEnvironmentVariable("IDRAK_VULKAN_PROFILE_COMMANDS") is "1" or "true";

    /// <summary>Whether every graph replay is timed on the device (IDRAK_VULKAN_PROFILE_REPLAYS=1 with IDRAK_VULKAN_PROFILE set).</summary>
    internal static readonly bool ProfileReplays = s_profileFile is not null && Environment.GetEnvironmentVariable("IDRAK_VULKAN_PROFILE_REPLAYS") is "1" or "true";

    private static readonly Lock s_profileLock = new();
    private static StreamWriter? s_profileWriter;
    private static readonly long s_profileStart = Stopwatch.GetTimestamp();
    private static long s_profileSequence;

    // The trace's query pool: two slots a batch (by its number, in a ring of ProfileBatches) and, timing each command or each
    // replay, two a command or replay (in a ring of ProfileCommandSlots, never passed by those in flight: a batch holds at
    // most the measured commands a batch, and only a few are in flight).
    private const int ProfileBatches = 256, ProfileCommandSlots = 1 << 15;
    private ulong _profilePool;
    private bool _profileTried;
    private int _profileNext;

    // The device tick of this backend's first timed replay (ProfileReplays): its replays' times are from it; -1 before one.
    private long _replayEpoch = -1;

    /// <summary>
    /// A command of a batch the trace writes when the batch's fence is waited for: its slot pair (-1: not timed alone);
    /// <paramref name="Replay"/>: a graph replayed (X its commands), its line its start and end on the device.
    /// </summary>
    private readonly record struct ProfiledCommand(long Sequence, string Name, uint X, uint Y, uint Z, int Slot, bool Replay = false);

    // The trace's query pool, made at the first use (0 where the device has no timestamps).
    private ulong ProfilePool()
    {
        if (_profileTried)
        {
            return _profilePool;
        }

        _profileTried = true;
        if (!DeviceTimestamps)
        {
            return 0;
        }

        var info = new VkQueryPoolCreateInfo { SType = StructureQueryPoolCreateInfo, QueryType = QueryTypeTimestamp, QueryCount = 2 * ProfileBatches + ProfileCommandSlots };
        if (vkCreateQueryPool(_device, &info, null, out ulong pool) == 0)
        {
            _profilePool = pool;
        }

        return _profilePool;
    }

    // One trace line (the host's microseconds since the process's first trace first).
    private static void ProfileLine(string line)
    {
        lock (s_profileLock)
        {
            if (s_profileWriter is null)
            {
                s_profileWriter = new StreamWriter(s_profileFile!, append: true) { AutoFlush = false };
                AppDomain.CurrentDomain.ProcessExit += (_, _) =>
                {
                    lock (s_profileLock)
                    {
                        s_profileWriter?.Flush();
                    }
                };
            }

            s_profileWriter.Write(Stopwatch.GetElapsedTime(s_profileStart).TotalMicroseconds.ToString("F1", CultureInfo.InvariantCulture));
            s_profileWriter.Write('\t');
            s_profileWriter.WriteLine(line);
        }
    }

    private static string Us(double us) => us.ToString("F2", CultureInfo.InvariantCulture);

    // A batch begun: its first timestamp (the start of its first command).
    private void ProfileBatchBegun(Batch batch)
    {
        if (s_profileFile is null || _capture is { } capture && ReferenceEquals(batch, capture.Batch) || ProfilePool() is not (> 0UL and var pool))
        {
            return;
        }

        uint slot = (uint)(2 * (batch.Number % ProfileBatches));
        vkCmdResetQueryPool(batch.Commands, pool, slot, 2);
        vkCmdWriteTimestamp(batch.Commands, StageTopOfPipe, pool, slot);
        batch.ProfileTimed = true;
    }

    // A batch about to be submitted: its last timestamp (the end of its last command), and the line of its submission.
    private void ProfileBatchEnds(Batch batch)
    {
        if (s_profileFile is null)
        {
            return;
        }

        if (batch.ProfileTimed && _profilePool != 0)
        {
            vkCmdWriteTimestamp(batch.Commands, StageBottomOfPipe, _profilePool, (uint)(2 * (batch.Number % ProfileBatches) + 1));
        }

        ProfileLine(string.Create(CultureInfo.InvariantCulture, $"submit\t{batch.Number}\t{batch.Count}\t{Barriers}"));
    }

    // Before a command is recorded into `commands` (its batch begun): where each command is timed alone, a barrier (the work
    // before it ends first) and its first timestamp; its slot pair, or -1.
    private int ProfileBefore(IntPtr commands)
    {
        if (!ProfileCommands || _capture is not null || ProfilePool() is not (> 0UL and var pool))
        {
            return -1;
        }

        int slot = 2 * ProfileBatches + _profileNext;
        _profileNext = (_profileNext + 2) % ProfileCommandSlots;
        var barrier = new VkMemoryBarrier
        {
            SType = StructureMemoryBarrier,
            SourceAccessMask = AccessShaderWrite | AccessTransferWrite,
            DestinationAccessMask = AccessShaderRead | AccessShaderWrite | AccessTransferRead | AccessTransferWrite | AccessIndirectCommandRead,
        };
        vkCmdPipelineBarrier(commands, StageComputeShader | StageTransfer, StageComputeShader | StageTransfer | StageDrawIndirect, 0, 1, &barrier, 0, null, 0, null);
        vkCmdResetQueryPool(commands, pool, (uint)slot, 2);
        vkCmdWriteTimestamp(commands, StageBottomOfPipe, pool, (uint)slot);
        return slot;
    }

    // A graph about to be replayed into `commands` (its batch begun): where replays are timed (ProfileReplays), its first
    // timestamp, written as the queue reaches it (the graph's own first barrier then waits for the work before); its slot
    // pair, or -1.
    private int ProfileReplayBegins(IntPtr commands)
    {
        if (!ProfileReplays || ProfilePool() is not (> 0UL and var pool))
        {
            return -1;
        }

        int slot = 2 * ProfileBatches + _profileNext;
        _profileNext = (_profileNext + 2) % ProfileCommandSlots;
        vkCmdResetQueryPool(commands, pool, (uint)slot, 2);
        vkCmdWriteTimestamp(commands, StageTopOfPipe, pool, (uint)slot);
        return slot;
    }

    // A graph replayed into `commands`: its last timestamp (after its last command) and the replay kept for its batch's lines.
    private void ProfileReplayEnds(IntPtr commands, int slot, int count)
    {
        if (slot < 0)
        {
            return;
        }

        vkCmdWriteTimestamp(commands, StageBottomOfPipe, _profilePool, (uint)slot + 1);
        _batch.Profiled.Add(new ProfiledCommand(Interlocked.Increment(ref s_profileSequence), "graph replay", (uint)count, 0, 0, slot, Replay: true));
    }

    // After a command is recorded: its last timestamp where it is timed alone, and the command kept for its batch's lines.
    private void ProfileAfter(IntPtr commands, int slot, string name, uint x, uint y, uint z)
    {
        if (s_profileFile is null)
        {
            return;
        }

        if (slot >= 0)
        {
            vkCmdWriteTimestamp(commands, StageBottomOfPipe, _profilePool, (uint)slot + 1);
        }

        if (_capture is null)
        {
            _batch.Profiled.Add(new ProfiledCommand(Interlocked.Increment(ref s_profileSequence), name, x, y, z, slot));
        }
    }

    // A batch whose fence the host waited `waited` ticks for: its commands' lines and its own (the device's times read now).
    private void ProfileRetired(Batch batch, long waited)
    {
        if (s_profileFile is null)
        {
            return;
        }

        ulong* ticks = stackalloc ulong[2];
        foreach (var command in batch.Profiled)
        {
            if (command.Replay)
            {
                if (vkGetQueryPoolResults(_device, _profilePool, (uint)command.Slot, 2, 16, ticks, 8, QueryResult64 | QueryResultWait) == 0)
                {
                    long start = (long)(ticks[0] & _tickMask), end = (long)(ticks[1] & _tickMask);
                    if (_replayEpoch < 0)
                    {
                        _replayEpoch = start;
                    }

                    ProfileLine(string.Create(CultureInfo.InvariantCulture,
                        $"replay\t{command.Sequence}\t{batch.Number}\t{command.X}\t{Us((start - _replayEpoch) * _tickNs / 1e3)}\t{Us((end - _replayEpoch) * _tickNs / 1e3)}"));
                }

                continue;
            }

            string device = "";
            if (command.Slot >= 0 && vkGetQueryPoolResults(_device, _profilePool, (uint)command.Slot, 2, 16, ticks, 8, QueryResult64 | QueryResultWait) == 0)
            {
                device = Us(((ticks[1] - ticks[0]) & _tickMask) * _tickNs / 1e3);
            }

            ProfileLine(string.Create(CultureInfo.InvariantCulture, $"cmd\t{command.Sequence}\t{batch.Number}\t{command.Name}\t{command.X}\t{command.Y}\t{command.Z}\t{device}"));
        }

        batch.Profiled.Clear();
        string span = "";
        if (batch.ProfileTimed && vkGetQueryPoolResults(_device, _profilePool, (uint)(2 * (batch.Number % ProfileBatches)), 2, 16, ticks, 8, QueryResult64 | QueryResultWait) == 0)
        {
            span = Us(((ticks[1] - ticks[0]) & _tickMask) * _tickNs / 1e3);
        }

        batch.ProfileTimed = false;
        ProfileLine(string.Create(CultureInfo.InvariantCulture, $"batch\t{batch.Number}\t{span}\t{Us(waited * 1e6 / Stopwatch.Frequency)}"));
    }

    // A pipeline built on a kernel's first dispatch on this device: the kernel's name, the build's microseconds (its shader
    // module and pipeline made) and the first managed frames that asked for it, nearest first, or `asked` where the build
    // ran for someone else (a measurement's candidates built side by side) (diagnostics: a kernel whose object is made
    // again builds a pipeline again).
    private static void ProfilePipeline(VulkanKernel kernel, long started, string? asked = null)
    {
        if (s_profileFile is null)
        {
            return;
        }

        double us = Stopwatch.GetElapsedTime(started).TotalMicroseconds;
        var callers = asked ?? string.Join(" < ", Environment.StackTrace.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Skip(3).Take(8).Select(f => f.Length > 140 ? f[..140] : f));                          // past StackTrace, this and PipelineOf
        ProfileLine(string.Create(CultureInfo.InvariantCulture, $"pipeline\t{kernel.Name}\t{Us(us)}\t{callers}"));
    }

    // A host event: a read or write of device memory (its bytes), a graph recorded or replayed (its commands); a read with
    // its callers (a read waits for the device: who asks for one is the question a trace answers).
    private static void ProfileEvent(string kind, long amount)
    {
        if (s_profileFile is null)
        {
            return;
        }

        string callers = kind != "read" ? "" : "\t" + string.Join(" < ", Environment.StackTrace.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Skip(3).Take(10).Select(f => f.Length > 140 ? f[..140] : f));                       // past StackTrace, this and the read
        ProfileLine(string.Create(CultureInfo.InvariantCulture, $"{kind}\t{amount}{callers}"));
    }

    // Frees the trace's query pool (the backend's disposal), its lines written out.
    private void FreeProfile()
    {
        if (_profilePool != 0)
        {
            vkDestroyQueryPool(_device, _profilePool, null);
            _profilePool = 0;
        }

        lock (s_profileLock)
        {
            s_profileWriter?.Flush();
        }
    }
}
