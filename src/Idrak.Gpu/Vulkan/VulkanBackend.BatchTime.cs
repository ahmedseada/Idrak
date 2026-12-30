// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Gpu.Vulkan;

// How long a batch may hold the device. The measured commands per batch bound what submissions cost the host, not what the
// batch takes the device: the same few hundred commands are a decoding step of milliseconds or a prompt's pass of seconds. A
// device other programs use too (one that draws the screen) changes hands between batches; within one, only where its driver
// can stop work halfway. An operating system that waits longer than it allows (2 s on Windows unless set) resets the device,
// and all it held is lost: the batch counts as finished, and the next submission fails. So a batch is submitted once the time its commands are expected to take reaches BatchMs.
//
// What a command takes is learned from the batches that finish, for each kernel and each doubling of its workgroups (copies and
// fills: of their bytes): where a batch took another time than expected, what every command of it counted for is corrected
// (Learned). Not what the command counts for by then: more batches were on their way, and each would correct the same error
// once more. Commands not seen yet count as 1 / UnknownCommands of the limit each, so the first pass of a kind is cut short, and the
// batch after it by what was learned. A device whose batches take milliseconds never meets the limit: its batches stay as long
// as measured.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>The variable of <see cref="BatchMs"/>: "IDRAK_VULKAN_BATCH_MS".</summary>
    internal const string BatchTimeVariable = "IDRAK_VULKAN_BATCH_MS";

    /// <summary>
    /// The limit unless one is set, in ms: far below what operating systems allow and long next to a submission (tens to
    /// hundreds of µs), so the device changes hands several times a second and submitting stays a small share.
    /// </summary>
    internal const double DefaultBatchMs = 100;

    // How many commands nothing is known of fill a batch.
    private const int UnknownCommands = 32;

    // Doublings of a command's size told apart (the last holds all beyond).
    private const int TimeClasses = 48;

    // No limit until the backend has measured its choices: the measurements submit by themselves.
    private double _batchMs = double.PositiveInfinity;

    private readonly CommandTime[] _copyTimes = new CommandTime[TimeClasses], _fillTimes = new CommandTime[TimeClasses];

    // When the last batch was seen finished (Stopwatch ticks).
    private long _ended;

    // Numbers the lists of what a batch's commands count for, so a kind of command knows whether it is on the current one.
    private long _tallies;

    /// <summary>
    /// How long a batch may be expected to take the device before it is submitted, in ms (IDRAK_VULKAN_BATCH_MS): infinity for
    /// no limit but the measured commands per batch. A single command, or one recorded part of a graph, is never cut.
    /// </summary>
    internal double BatchMs
    {
        get => _batchMs;
        set
        {
            lock (_gate)
            {
                _batchMs = value > 0 ? value : double.PositiveInfinity;
            }
        }
    }

    // The limit set in the environment: a number of ms, 0 for none.
    private static double BatchTimeSetting() =>
        double.TryParse(Environment.GetEnvironmentVariable(BatchTimeVariable), NumberStyles.Float, CultureInfo.InvariantCulture, out double ms) && ms >= 0
            ? ms : DefaultBatchMs;

    // What one kind of command takes, in ms (0: not known yet), and its place on the last list it was put on.
    private struct CommandTime
    {
        public double Ms;
        public long Tally;
        public int Place;
    }

    // What the commands of a batch count for: one entry for each kind of command, so recording allocates nothing once a batch
    // has held as many kinds.
    private sealed class BatchTally(long number)
    {
        public readonly List<Entry> Entries = new(64);
        public long Number = number;
        public double Ms;

        // One kind of command (Times[At]), what each such command of the batch counts for, and how many there are.
        public struct Entry
        {
            public CommandTime[] Times;
            public int At, Count;
            public double Ms;
        }

        public void Clear(long number)
        {
            Entries.Clear();
            (Number, Ms) = (number, 0);
        }
    }

    // Counts a command of `size` (workgroups or bytes) to the batch being recorded.
    private void Expect(CommandTime[] times, ulong size)
    {
        if (!double.IsInfinity(_batchMs))
        {
            Expect(times, Math.Min(BitOperations.Log2(size) + (size == 0 ? 0 : 1), TimeClasses - 1));
        }
    }

    private void Expect(CommandTime[] times, int at)
    {
        var tally = _batch.Tally;
        ref var time = ref times[at];
        if (time.Tally != tally.Number)
        {
            (time.Tally, time.Place) = (tally.Number, tally.Entries.Count);
            tally.Entries.Add(new() { Times = times, At = at, Ms = time.Ms > 0 ? time.Ms : _batchMs / UnknownCommands });
        }

        ref var entry = ref CollectionsMarshal.AsSpan(tally.Entries)[time.Place];
        entry.Count++;
        tally.Ms += entry.Ms;
    }

    // Whether the batch is to go to the device before more is recorded into it.
    private bool IsFull(Batch batch) => batch.Count >= _maxBatchCommands || batch.Tally.Ms >= _batchMs;

    // Learns from a finished batch. The device ran it after it was submitted and after the batch before it had finished. If the
    // host was waiting when it finished (`waited`), that is its time, as near as the host wakes. If it had finished before the
    // host looked, all that is known is that it took no longer than since it was submitted. A time below what one unknown
    // command counts for is mostly the wait itself, so it raises nothing.
    private void Learn(Batch batch, bool waited)
    {
        long now = Stopwatch.GetTimestamp();
        double took = Stopwatch.GetElapsedTime(waited ? Math.Max(batch.Sent, _ended) : batch.Sent, now).TotalMilliseconds;
        _ended = now;
        double expected = batch.Tally.Ms;
        if (expected > 0 && !double.IsInfinity(_batchMs) && (took < expected || (waited && took > _batchMs / UnknownCommands)))
        {
            foreach (ref readonly var entry in CollectionsMarshal.AsSpan(batch.Tally.Entries))
            {
                entry.Times[entry.At].Ms = Learned(entry.Ms, entry.Count, expected, took);
            }
        }
    }

    // What a command that counted for `ms` counts for after a batch with `count` such commands, expected to take `expected` ms,
    // took `took`. Longer than expected: as much more. Shorter: as much less, but at most by half, since which of the batch's
    // kinds counted for too much is not known, and one that counts for too little makes a batch too long; and never more than
    // the batch leaves room for, which is certain.
    internal static double Learned(double ms, int count, double expected, double took) =>
        Math.Max(took >= expected ? ms * took / expected : Math.Min(Math.Max(ms * took / expected, ms / 2), took / count), 1e-6);
}
