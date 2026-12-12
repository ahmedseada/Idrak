// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The proof's timings. <see cref="Time"/>: a choice between two paths that give the same result, timed from the host:
/// the paths run in turns until their times settle (<see cref="Settling"/>): a proof times its paths as a device opens,
/// early in a process, and .NET recompiles the code in use only after 100 ms with no new code compiled, so a path timed
/// sooner runs as first compiled. Timed so, warmed once and each path's fastest of a few rounds kept, the CPU's float32
/// product came out several times slower in the processes that opened a CUDA device than in those that opened a Vulkan
/// one. Then <see cref="Rounds"/> rounds, the first path first in even rounds and second in odd ones, each a path's calls
/// filling about <see cref="RoundMs"/> (the count from the settled time) after an untimed call; each path's median a
/// call. <see cref="Own"/>: one path on one backend timed the backend's own way (<see cref="OwnTimer"/>).
/// </summary>
internal static class Faster
{
    private const double RoundMs = 2.0, SettleMs = 100, QuietMs = 250, MaxSettleMs = 2000, WindowMs = 25, Agree = 0.02;
    private const int Rounds = 15, MaxCalls = 64;

    // The calls a round takes of a path whose call takes `ms`: as many as fill RoundMs, at least one.
    private static int Calls(double ms) => (int)Math.Clamp(Math.Ceiling(RoundMs / Math.Max(ms, 1e-3)), 1, MaxCalls);

    /// <summary>The settled time per call of each path, in ms; <paramref name="sync"/> (a device's) runs after a path's calls, timed with them.</summary>
    public static (double First, double Second) Time(Action first, Action second, Action? sync = null)
    {
        double Once(Action run, int calls)
        {
            sync?.Invoke();
            long t0 = Stopwatch.GetTimestamp();
            for (int i = 0; i < calls; i++)
            {
                run();
            }

            sync?.Invoke();
            return Stopwatch.GetElapsedTime(t0).TotalMilliseconds / calls;
        }

        // Both paths in turns until their times settle and the runtime has compiled nothing for QuietMs.
        var settling = new Settling();
        double last1, last2;
        do
        {
            (last1, last2) = (Once(first, 1), Once(second, 1));
        }
        while (!settling.Passed(last1 + last2));

        int n1 = Calls(last1), n2 = Calls(last2);
        var a = new double[Rounds];
        var b = new double[Rounds];
        for (int r = 0; r < Rounds; r++)
        {
            if (r % 2 == 0)
            {
                first();                                                   // untimed
                a[r] = Once(first, n1);
                second();
                b[r] = Once(second, n2);
            }
            else
            {
                second();
                b[r] = Once(second, n2);
                first();
                a[r] = Once(first, n1);
            }
        }

        Array.Sort(a);
        Array.Sort(b);
        return (a[Rounds / 2], b[Rounds / 2]);
    }

    /// <summary>
    /// The settled time a call of <paramref name="run"/> takes on <paramref name="backend"/>, in ms, timed the backend's own
    /// way (<see cref="OwnTimer"/>): <see cref="Rounds"/> rounds, the median.
    /// </summary>
    public static double Own(Backend backend, Action run)
    {
        var timer = new OwnTimer(backend, run);
        var rounds = new double[Rounds];
        for (int r = 0; r < Rounds; r++)
        {
            rounds[r] = timer.Round();
        }

        Array.Sort(rounds);
        return rounds[Rounds / 2];
    }

    /// <summary>
    /// One path on one backend, timed the backend's own way: by the device's clock where it keeps one
    /// (<see cref="IDeviceTiming"/>: the calls queued back to back between two marks on its work queue, the device's time of
    /// them, so neither the host's launches nor its waits count), else by the host's clock around the calls and a
    /// synchronize after them (the CPU: settled host rounds). Made after one run outside any timing (its measured choices
    /// made, its kernels loaded), then its calls run until their times settle (<see cref="Settling"/>); each
    /// <see cref="Round"/> then times as many calls as fill about <see cref="RoundMs"/> after an untimed one.
    /// </summary>
    internal sealed class OwnTimer
    {
        private readonly Backend _backend;
        private readonly Action _run;
        private readonly IDeviceTiming? _clock;
        private readonly int _calls;

        public OwnTimer(Backend backend, Action run)
        {
            ArgumentNullException.ThrowIfNull(backend);
            ArgumentNullException.ThrowIfNull(run);
            (_backend, _run) = (backend, run);
            run();                                                         // outside any timing: its choices, its kernels
            backend.Synchronize();
            _clock = backend.DeviceTiming is { } clock && clock.TimeQueued(run, 1) is not null ? clock : null;
            var settling = new Settling();
            double last;
            do
            {
                last = Time(1);
            }
            while (!settling.Passed(last));

            _calls = Calls(last);
        }

        /// <summary>Whether the device's own clock times it (else the host's).</summary>
        public bool Clocked => _clock is not null;

        /// <summary>One round: an untimed call, then the round's calls timed; ms a call.</summary>
        public double Round()
        {
            _run();
            return Time(_calls) / _calls;
        }

        private double Time(int calls)
        {
            if (_clock?.TimeQueued(_run, calls) is { } ms)
            {
                return ms;
            }

            _backend.Synchronize();
            long t0 = Stopwatch.GetTimestamp();
            for (int i = 0; i < calls; i++)
            {
                _run();
            }

            _backend.Synchronize();
            return Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
    }

    /// <summary>
    /// A settling: passes timed one after another until at least <see cref="SettleMs"/> of wall time has gone, two windows of
    /// about <see cref="WindowMs"/> (of the passes' own times) take the same time a pass within <see cref="Agree"/>, and the
    /// runtime has compiled nothing for <see cref="QuietMs"/> of wall time (longer than .NET's tiering delay, so the code in
    /// use is timed as recompiled, not as first compiled); at most <see cref="MaxSettleMs"/> of wall time.
    /// </summary>
    private sealed class Settling
    {
        private readonly long _begun = Stopwatch.GetTimestamp();
        private long _quietFrom, _compiled = System.Runtime.JitInfo.GetCompiledMethodCount();
        private double _window, _previous = double.NaN;
        private int _passes;

        public Settling() => _quietFrom = _begun;

        /// <summary>Whether the times have settled, after a pass that took <paramref name="passMs"/> by its timer.</summary>
        public bool Passed(double passMs)
        {
            long now = System.Runtime.JitInfo.GetCompiledMethodCount();
            if (now != _compiled)
            {
                (_compiled, _quietFrom) = (now, Stopwatch.GetTimestamp());
            }

            double wall = Stopwatch.GetElapsedTime(_begun).TotalMilliseconds;
            if (wall >= MaxSettleMs)
            {
                return true;
            }

            (_window, _passes) = (_window + passMs, _passes + 1);
            if (_window < WindowMs)
            {
                return false;
            }

            double perPass = _window / _passes;
            bool settled = wall >= SettleMs && Stopwatch.GetElapsedTime(_quietFrom).TotalMilliseconds >= QuietMs && !double.IsNaN(_previous)
                           && Math.Abs(perPass - _previous) <= Agree * _previous;
            (_previous, _window, _passes) = (perPass, 0, 0);
            return settled;
        }
    }
}
