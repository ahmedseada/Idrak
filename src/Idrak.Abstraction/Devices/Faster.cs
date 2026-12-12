// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The proof's timings. <see cref="Time"/>: the full proof's two paths that give the same result (the device's, the
/// CPU's), timed from the host and shown, deciding nothing: a proof times its paths early in a process, and .NET recompiles
/// the code in use only after 100 ms with no new code compiled, so a path timed sooner runs as first compiled (timed so,
/// the CPU's float32 product came out slower in the processes that opened a CUDA device than in those that opened a
/// Vulkan one). So the paths run in turns until the runtime has compiled nothing for <see cref="TimeQuietMs"/>,
/// at least <see cref="TierCalls"/> calls each (the calls after which .NET recompiles a method); a case whose code was
/// compiled and recompiled for an earlier case compiles nothing, and its quiet time runs from that case's (the settling's
/// own record of the runtime's compiles, <see cref="Settling"/>), so each code path settles once a process. Then
/// <see cref="TimeRounds"/> rounds, the first path first in even rounds and second in odd ones, each a path's calls
/// filling about <see cref="RoundMs"/> after an untimed call (shorter rounds spread a device's synchronize over fewer calls,
/// and its times read long); each path's median a call. Settled as the default's measure is (two windows agreeing, 15
/// rounds of 2 ms), the full proof would take much longer, for times that decide nothing. <see cref="Own"/>: one path on
/// one backend timed the backend's own way (<see cref="OwnTimer"/>), settled in full: it decides the default device.
/// </summary>
internal static class Faster
{
    private const double RoundMs = 2.0, SettleMs = 100, QuietMs = 250, MaxSettleMs = 2000, WindowMs = 25, Agree = 0.02;
    private const int Rounds = 15, MaxCalls = 64;

    // The full proof's shown times (Time): quiet longer than .NET's tiering delay (100 ms), the calls a method takes before
    // it is recompiled (30) and some, over at least TierWallMs so a recompile those calls queued has landed; fewer rounds.
    private const double TimeQuietMs = 150, TierWallMs = 20;
    private const int TimeRounds = 9, TierCalls = 32;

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

        // Both paths in turns until the runtime has compiled nothing for TimeQuietMs, TierCalls calls each at least.
        var settling = new Settling(agree: false, TimeQuietMs, TierCalls);
        double last1, last2;
        do
        {
            (last1, last2) = (Once(first, 1), Once(second, 1));
        }
        while (!settling.Passed(last1 + last2));

        int n1 = Calls(last1), n2 = Calls(last2);
        var a = new double[TimeRounds];
        var b = new double[TimeRounds];
        for (int r = 0; r < TimeRounds; r++)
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
        return (a[TimeRounds / 2], b[TimeRounds / 2]);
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
            var settling = new Settling(agree: true, QuietMs, 1);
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

    // The runtime's compiled-method count as a settling last saw it, and when the count was last seen to change (a
    // Stopwatch timestamp): one observation of the runtime, kept for the process. A settling that starts with the count
    // unchanged counts its quiet time from that change, so code an earlier settling saw compiled and recompiled is not
    // waited for again.
    private static long s_compiled = -1, s_compiledAt;
    private static readonly Lock s_compiles = new();

    // The quiet time's start for a compiled-method count `now` seen now: the last change seen where the count is unchanged,
    // else now (recorded).
    private static long QuietSince(long now)
    {
        lock (s_compiles)
        {
            if (now != s_compiled)
            {
                (s_compiled, s_compiledAt) = (now, Stopwatch.GetTimestamp());
            }

            return s_compiledAt;
        }
    }

    /// <summary>
    /// A settling: passes timed one after another until the runtime has compiled nothing for its quiet time of wall time
    /// (longer than .NET's tiering delay, so the code in use is timed as recompiled, not as first compiled; counted from the
    /// last change of the compiled-method count any settling saw, <see cref="QuietSince"/>) and its fewest passes have run;
    /// with <c>agree</c>, also at least <see cref="SettleMs"/> of wall time and two windows of about <see cref="WindowMs"/>
    /// (of the passes' own times) taking the same time a pass within <see cref="Agree"/> (a device's clocks, a cache); at
    /// most <see cref="MaxSettleMs"/> of wall time.
    /// </summary>
    private sealed class Settling(bool agree, double quietMs, int passes)
    {
        private readonly long _begun = Stopwatch.GetTimestamp();
        private long _quietFrom = QuietSince(System.Runtime.JitInfo.GetCompiledMethodCount());
        private double _window, _previous = double.NaN;
        private int _passes, _all;

        /// <summary>Whether the times have settled, after a pass that took <paramref name="passMs"/> by its timer.</summary>
        public bool Passed(double passMs)
        {
            _quietFrom = QuietSince(System.Runtime.JitInfo.GetCompiledMethodCount());
            double wall = Stopwatch.GetElapsedTime(_begun).TotalMilliseconds;
            if (wall >= MaxSettleMs)
            {
                return true;
            }

            bool quiet = ++_all >= passes && Stopwatch.GetElapsedTime(_quietFrom).TotalMilliseconds >= quietMs;
            if (!agree)
            {
                return quiet && wall >= TierWallMs;
            }

            (_window, _passes) = (_window + passMs, _passes + 1);
            if (_window < WindowMs)
            {
                return false;
            }

            double perPass = _window / _passes;
            bool settled = quiet && wall >= SettleMs && !double.IsNaN(_previous) && Math.Abs(perPass - _previous) <= Agree * _previous;
            (_previous, _window, _passes) = (perPass, 0, 0);
            return settled;
        }
    }
}
