// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Cluster.Diagnostics;

/// <summary>
/// The "cluster" profiler probe (plan 23): over a run of a simulated cluster, the network time the virtual clock charged,
/// per rank across its collectives (the slowest rank's is the step's predicted network time) and per link, and with the
/// training steps the run made (rank 0's gradient synchronisations or pipeline steps) the step as measured here beside
/// the step predicted for the topology's links: the measured step with rank 0's network wall time replaced by the
/// slowest rank's time on the virtual clock. It reads the network telemetry of the "sim" transport, so it records
/// nothing for a workload that runs no simulated cluster.
/// </summary>
internal sealed class ClusterProbe : IProfileProbe
{
    public string Name => "cluster";

    public string Summary => "a simulated cluster's network time on the virtual clock: per rank over its collectives, and per link";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var hook = new Hook();
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            hook.Record(run);
        };
    }

    private sealed class Hook : ITelemetryHook
    {
        private readonly Lock _gate = new();
        // The simulated links' totals: a square by pair (from · width + to), widened as higher ranks appear, read in pair order.
        private (long Count, long Bytes, double Seconds)[] _links = [];
        private bool[] _linked = [];
        private int _width;

        // Each rank's collectives, by rank (null for a rank that reported none).
        private readonly List<(long Count, double Seconds, double Wall)?> _ranks = [];
        private long _steps;
        private bool _simulated;

        public TelemetryLevel Levels => TelemetryLevel.Network;

        public void OnTransfer(in TransferCompleted e)
        {
            if (e.Transport != "sim")
            {
                return;
            }

            lock (_gate)
            {
                _simulated = true;
                Widen(Math.Max(e.From, e.To) + 1);
                int at = (e.From * _width) + e.To;
                var (count, bytes, seconds) = _links[at];
                _links[at] = (count + 1, bytes + e.Bytes, seconds + e.Simulated.TotalSeconds);
                _linked[at] = true;
            }
        }

        // The links' square at least `width` ranks wide. Under the gate.
        private void Widen(int width)
        {
            if (width <= _width)
            {
                return;
            }

            width = Math.Max(width, 2 * _width);
            var links = new (long, long, double)[width * width];
            var linked = new bool[width * width];
            for (int a = 0; a < _width; a++)
            {
                Array.Copy(_links, a * _width, links, a * width, _width);
                Array.Copy(_linked, a * _width, linked, a * width, _width);
            }

            (_links, _linked, _width) = (links, linked, width);
        }

        public void OnCollective(in CollectiveCompleted e)
        {
            lock (_gate)
            {
                // A collective of a simulated run, even one whose links cost less than the clock's smallest tick (a fast
                // same-device link on a fast CPU reports 0): the sim transport's transfers say the run is simulated.
                if (e.Simulated <= TimeSpan.Zero && !_simulated)
                {
                    return;
                }

                while (_ranks.Count <= e.Rank)
                {
                    _ranks.Add(null);
                }

                var (count, seconds, wall) = _ranks[e.Rank] ?? default;
                _ranks[e.Rank] = (count + 1, seconds + e.Simulated.TotalSeconds, wall + e.Wall.TotalSeconds);
            }
        }

        public void OnGradientSync(in GradientsSynced e)
        {
            if (e.Rank == 0)
            {
                Interlocked.Increment(ref _steps);
            }
        }

        public void OnPipelineStep(in PipelineStepped e)
        {
            if (e.Rank == 0)
            {
                Interlocked.Increment(ref _steps);
            }
        }

        public void Record(ProfileRun run)
        {
            lock (_gate)
            {
                // In the keys' order, as the sorted maps kept them: the links by pair, the ranks by rank.
                var links = Enumerable.Range(0, _links.Length).Where(at => _linked[at]).Select(at => (Key: (From: at / _width, To: at % _width), Value: _links[at])).ToList();
                var ranks = _ranks.Select((r, rank) => (Key: rank, Value: r)).Where(r => r.Value is not null).Select(r => (r.Key, Value: r.Value!.Value)).ToList();
                if (links.Count == 0 && ranks.Count == 0)
                {
                    return;
                }

                if (ranks.Count > 0)
                {
                    var slowest = ranks.MaxBy(r => r.Value.Seconds);
                    run.Record("simulated network", slowest.Value.Seconds * 1e3, "ms");
                    run.Record("simulated slowest rank", slowest.Key, "rank");
                    if (_steps > 0 && run.Value("wall") is { } wall)
                    {
                        double here = _ranks.Count > 0 && _ranks[0] is { } first ? first.Wall * 1e3 : 0;
                        run.Record("steps", _steps, "steps");
                        run.Record("measured step", wall / _steps, "ms");
                        run.Record("predicted step", Math.Max(0, wall - here + (slowest.Value.Seconds * 1e3)) / _steps, "ms");
                    }
                }

                run.Record("simulated transfers", links.Sum(l => l.Value.Count), "transfers");
                var inv = CultureInfo.InvariantCulture;
                run.Add(new ProfileTable("simulated links", ["from", "to", "transfers", "bytes", "simulated ms"],
                    [.. links.OrderByDescending(l => l.Value.Seconds).Select(l => (IReadOnlyList<string>)
                        [l.Key.From.ToString(inv), l.Key.To.ToString(inv), l.Value.Count.ToString(inv), l.Value.Bytes.ToString(inv), (l.Value.Seconds * 1e3).ToString("F3", inv)])]));
            }
        }
    }
}
