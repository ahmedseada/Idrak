// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// A batch's device time is bounded (IDRAK_VULKAN_BATCH_MS: milliseconds of device work a batch is cut at, 250 by default;
// 0: no bound). A prompt's pass records its commands far faster than the device runs them, so a batch cut by the host's
// time (batch-us) or by the commands a batch holds can carry very long device work: one driver left the device idle after
// each such batch, with the next batch queued, and a long submission can meet a driver's timeout detection, which resets
// the device. So each batch
// carries two timestamps (its first command's start and its last one's end), read when its fence is waited on, and the
// commands a batch may hold are capped per kind of work (a prompt's pass, between Backend.PassBegins and PassEnds, or any
// other) from the batches of that kind retired so far (BatchCap): as many commands as take the bound at the latest one's
// device time a command, growing at most to twice the larger of the cap and that batch's commands, starting from one
// command, so a process's first pass queues no long batch before its first one has been timed. Work a measurement times
// (TuningDepth, t_timing) and a recorded graph's commands are never cut by it, nor learned from. The same commands run in
// the same order whatever the cuts: only where the submissions fall changes.
internal sealed unsafe partial class VulkanBackend
{
    // The batches whose two timestamps a ring holds (a batch's slots by its number): far more than are ever in flight.
    private const int BatchClockRing = 256;

    // The bound (µs of device time; 0: none), the clock's query pool (0: not made, or no timestamps here) and whether it was
    // tried, the commands a batch of each kind may hold (0: a prompt's pass, 1: other work), and the kind recorded now.
    private double _batchBoundUs = BatchBoundSetting();
    private ulong _batchClock;
    private bool _batchClockTried, _batchClockReady;
    private readonly int[] _batchCap = [1, 1];
    private bool _batchInPass;

    /// <summary>The bound a batch's device time is cut at (ms; 0: none): IDRAK_VULKAN_BATCH_MS, else 250.</summary>
    internal double BatchBoundMs => _batchBoundUs / 1000;

    // IDRAK_VULKAN_BATCH_MS (a non-negative number of milliseconds; 0 turns the bound off), else the default (µs).
    private static double BatchBoundSetting() =>
        double.TryParse(Environment.GetEnvironmentVariable("IDRAK_VULKAN_BATCH_MS"), NumberStyles.Float, CultureInfo.InvariantCulture, out double ms) && ms >= 0 && double.IsFinite(ms)
            ? ms * 1000 : DefaultBatchBoundUs;

    // Far under where a driver's timeout detection acts, and few enough submissions that they cost nothing measurable.
    private const double DefaultBatchBoundUs = 250_000;

    /// <summary>
    /// The commands a batch of a kind may hold once one of that kind retired holding <paramref name="count"/> commands over
    /// <paramref name="deviceUs"/> µs of device time: as many as take <paramref name="boundUs"/> at that batch's time a
    /// command, at most twice the larger of <paramref name="cap"/> and <paramref name="count"/> (a cap grows only as fast as
    /// batches show it holds), at least one, at most <paramref name="most"/>. Unchanged where nothing was counted.
    /// </summary>
    internal static int BatchCap(int cap, int count, double deviceUs, double boundUs, int most)
    {
        if (count <= 0 || !(boundUs > 0))
        {
            return cap;
        }

        double fits = deviceUs > 0 ? count * boundUs / deviceUs : double.PositiveInfinity;
        double grown = 2.0 * Math.Max(cap, count);
        return (int)Math.Clamp(Math.Min(fits, grown), 1, Math.Max(most, 1));
    }

    // The clock's query pool, made at the first batch the bound applies to once the backend has started (its start's own
    // measurements, the runtime's and the storages', time their batches as they always were); 0 where there is no bound or
    // no timestamps, or more batches may be in flight than its ring holds. Under the gate.
    private ulong BatchClock()
    {
        if (_batchClockTried || !_batchClockReady)
        {
            return _batchClock;
        }

        _batchClockTried = true;
        if (!(_batchBoundUs > 0) || _maxInFlight + 2 > BatchClockRing || !(_timestamps != 0 || MakeTimestamps()))
        {
            return 0;
        }

        var info = new VkQueryPoolCreateInfo { SType = StructureQueryPoolCreateInfo, QueryType = QueryTypeTimestamp, QueryCount = 2 * BatchClockRing };
        if (vkCreateQueryPool(_device, &info, null, out ulong pool) == 0)
        {
            _batchClock = pool;
        }

        return _batchClock;
    }

    // A batch begun (its command buffer just begun): its kind, and its first timestamp where the bound applies. Under the gate.
    private void BatchClockBegun(Batch batch)
    {
        (batch.Kind, batch.Clocked, batch.Measured) = (_batchInPass ? 0 : 1, false, false);
        if (!(_batchBoundUs > 0) || BatchClock() is not (> 0UL and var pool))
        {
            return;
        }

        uint slot = (uint)(2 * (batch.Number % BatchClockRing));
        vkCmdResetQueryPool(batch.Commands, pool, slot, 2);
        vkCmdWriteTimestamp(batch.Commands, StageTopOfPipe, pool, slot);
        batch.Clocked = true;
    }

    // A batch about to be submitted: its last timestamp. Under the gate.
    private void BatchClockEnds(Batch batch)
    {
        if (batch.Clocked)
        {
            vkCmdWriteTimestamp(batch.Commands, StageBottomOfPipe, _batchClock, (uint)(2 * (batch.Number % BatchClockRing) + 1));
        }
    }

    // A batch whose fence signaled: its device time read and its kind's cap following it (not a batch a measurement
    // recorded into). Under the gate.
    private void BatchClockRetired(Batch batch)
    {
        if (!batch.Clocked)
        {
            return;
        }

        batch.Clocked = false;
        ulong* ticks = stackalloc ulong[2];
        if (batch.Measured || batch.Count <= 0
            || vkGetQueryPoolResults(_device, _batchClock, (uint)(2 * (batch.Number % BatchClockRing)), 2, 16, ticks, 8, QueryResult64 | QueryResultWait) != 0)
        {
            return;
        }

        double us = ((ticks[1] - ticks[0]) & _tickMask) * _tickNs / 1e3;
        _batchCap[batch.Kind] = BatchCap(_batchCap[batch.Kind], batch.Count, us, _batchBoundUs, _maxBatchCommands);
        if (_batchTimesForTests is { } kept)
        {
            kept.Add((batch.Kind, batch.Count, us));
        }
    }

    // Whether `batch` holds as many commands as its kind's cap lets a batch hold (it goes to the device now): not while a
    // measurement times its work (nor a graph is recorded), and the batch is marked as a measurement's where one records
    // into it. Under the gate.
    private bool PastBatchCap(Batch batch)
    {
        if (!batch.Clocked || !(_batchBoundUs > 0))
        {
            return false;
        }

        if (TuningDepth > 0 || t_timing)
        {
            batch.Measured = true;
            return false;
        }

        return _capture is null && batch.Count >= _batchCap[batch.Kind];
    }

    // The work recorded from now on is a prompt's pass (`inPass`) or not: the batch so far goes to the device first, so a
    // batch holds one kind's work (each kind's cap follows its own batches).
    private void BatchKind(bool inPass)
    {
        lock (_gate)
        {
            if (_batchInPass != inPass)
            {
                if (_batchClock != 0 && _capture is null)
                {
                    Submit();
                }

                _batchInPass = inPass;
            }
        }
    }

    // The backend has started: batches from now on are bounded.
    private void BoundBatches() => _batchClockReady = true;

    // Frees the clock's query pool (the backend's disposal).
    private void FreeBatchClock()
    {
        if (_batchClock != 0)
        {
            vkDestroyQueryPool(_device, _batchClock, null);
            _batchClock = 0;
        }
    }

    // Tests: the retired batches' kind, commands and device time (µs) while kept (null: not kept).
    private List<(int Kind, int Commands, double Us)>? _batchTimesForTests;

    /// <summary>
    /// Tests: the bound set to <paramref name="ms"/> (0: none) with every kind's cap back to one command, the retired batches'
    /// kind, commands and device time (µs) kept from now in the list returned (null: no longer kept).
    /// </summary>
    internal List<(int Kind, int Commands, double Us)>? BoundBatchesForTests(double ms, bool keep)
    {
        lock (_gate)
        {
            SubmitAndWait();
            _batchBoundUs = ms * 1000;
            _batchCap[0] = _batchCap[1] = 1;
            if (_batchBoundUs > 0 && _batchClock == 0)
            {
                _batchClockTried = false;                                  // made now where it was not before
            }

            _batchTimesForTests = keep ? [] : null;
            return _batchTimesForTests;
        }
    }

    /// <summary>Tests: the work recorded from now is a prompt's pass (<paramref name="inPass"/>) or other work, as PassBegins and PassEnds mark it.</summary>
    internal void PassKindForTests(bool inPass) => BatchKind(inPass);

    /// <summary>Tests: the commands a batch of each kind may hold now (a prompt's pass, other work).</summary>
    internal (int Pass, int Other) BatchCapsForTests
    {
        get
        {
            lock (_gate)
            {
                return (_batchCap[0], _batchCap[1]);
            }
        }
    }
}
