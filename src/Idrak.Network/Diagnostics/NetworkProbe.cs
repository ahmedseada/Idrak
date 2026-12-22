// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Networking.Diagnostics;

/// <summary>
/// The "network" profiler probe (plan 23): over a run, the collectives each rank made (their wall time, the bytes and the
/// time blocked on peers, and the rank waited on most), the transfers per transport and pair, each rank's gradient
/// synchronisations (the buckets of a step, how many went during the backward pass, the network and exposed time) and
/// each pipeline stage's steps (its wall, blocked time and bubble), so a profile shows network time next to kernel time.
/// Records nothing for a workload that sends nothing.
/// </summary>
internal sealed class NetworkProbe : IProfileProbe
{
    public string Name => "network";

    public string Summary => "collectives and transfers: wall time, bytes, time blocked on peers, the pairs that cost most";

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

        // Each transport's transfers by pair: its name and a square of totals (from · width + to), widened as ranks appear.
        private readonly List<(string Transport, PairTotals Pairs)> _transports = [];

        // The (collective, operation) pairs seen, walked in order (a run makes a few kinds).
        private readonly List<((string Collective, string Operation) Key, (long Count, long Bytes, double Seconds, double Blocked) Totals)> _collectives = [];

        // The ranks waited on: each one's count, in the order first waited on (the order MaxBy breaks ties by).
        private readonly List<(int Rank, int Count)> _slowest = [];

        // Each rank's gradient synchronisations, by rank (null for a rank that reported none).
        private readonly List<(long Steps, long Buckets, long Overlapped, long BucketBytes, double Network, double Exposed, double Backward)?> _syncs = [];

        // The (rank, stage) pairs' pipeline steps, walked in order (a rank holds a stage or a few).
        private readonly List<((int Rank, int Stage) Key, (long Steps, double Wall, double Blocked, double Bubble) Totals)> _stages = [];

        public TelemetryLevel Levels => TelemetryLevel.Network;

        public void OnTransfer(in TransferCompleted e)
        {
            lock (_gate)
            {
                PairTotals? pairs = null;
                foreach (var (transport, held) in _transports)
                {
                    if (string.Equals(transport, e.Transport, StringComparison.Ordinal))
                    {
                        pairs = held;
                        break;
                    }
                }

                if (pairs is null)
                {
                    pairs = new PairTotals();
                    _transports.Add((e.Transport, pairs));
                }

                pairs.Add(e.From, e.To, e.Bytes, e.Wall.TotalSeconds);
            }
        }

        public void OnCollective(in CollectiveCompleted e)
        {
            lock (_gate)
            {
                var key = (e.Collective, e.Operation);
                int at = _collectives.FindIndex(c => c.Key == key);
                var (count, bytes, seconds, blocked) = at >= 0 ? _collectives[at].Totals : default;
                var totals = (count + 1, bytes + e.BytesSent, seconds + e.Wall.TotalSeconds, blocked + e.Blocked.TotalSeconds);
                if (at >= 0)
                {
                    _collectives[at] = (key, totals);
                }
                else
                {
                    _collectives.Add((key, totals));
                }

                if (e.SlowestRank != e.Rank)
                {
                    int slow = e.SlowestRank, waited = _slowest.FindIndex(s => s.Rank == slow);
                    if (waited >= 0)
                    {
                        _slowest[waited] = (slow, _slowest[waited].Count + 1);
                    }
                    else
                    {
                        _slowest.Add((slow, 1));
                    }
                }
            }
        }

        public void OnGradientSync(in GradientsSynced e)
        {
            lock (_gate)
            {
                while (_syncs.Count <= e.Rank)
                {
                    _syncs.Add(null);
                }

                var (steps, buckets, overlapped, bytes, network, exposed, backward) = _syncs[e.Rank] ?? default;
                _syncs[e.Rank] = (steps + 1, buckets + e.Buckets, overlapped + e.Overlapped, Math.Max(bytes, e.BucketBytes), network + e.Network.TotalSeconds,
                    exposed + e.Exposed.TotalSeconds, backward + e.Backward.TotalSeconds);
            }
        }

        public void OnPipelineStep(in PipelineStepped e)
        {
            lock (_gate)
            {
                var key = (e.Rank, e.Stage);
                int at = _stages.FindIndex(s => s.Key == key);
                var (steps, wall, blocked, bubble) = at >= 0 ? _stages[at].Totals : default;
                var totals = (steps + 1, wall + e.Wall.TotalSeconds, blocked + e.Blocked.TotalSeconds, bubble + e.Bubble);
                if (at >= 0)
                {
                    _stages[at] = (key, totals);
                }
                else
                {
                    _stages.Add((key, totals));
                }
            }
        }

        public void Record(ProfileRun run)
        {
            lock (_gate)
            {
                // Every table in its keys' order (the order the sorted maps kept, their comparers'), so the sums add alike.
                var collectives = _collectives.OrderBy(c => c.Key, Comparer<(string, string)>.Default).ToList();
                var pairs = _transports.SelectMany(t => t.Pairs.All().Select(p => (Key: (t.Transport, p.From, p.To), p.Totals)))
                    .OrderBy(p => p.Key, Comparer<(string, int, int)>.Default).ToList();
                var syncs = _syncs.Select((s, rank) => (Key: rank, Value: s)).Where(s => s.Value is not null).Select(s => (s.Key, Value: s.Value!.Value)).ToList();
                var stages = _stages.OrderBy(s => s.Key, Comparer<(int, int)>.Default).ToList();
                if (pairs.Count == 0 && collectives.Count == 0 && syncs.Count == 0 && stages.Count == 0)
                {
                    return;
                }

                var inv = CultureInfo.InvariantCulture;
                run.Record("collectives", collectives.Sum(c => c.Totals.Count), "calls");
                run.Record("network wall", collectives.Sum(c => c.Totals.Seconds) * 1e3, "ms");
                run.Record("network blocked", collectives.Sum(c => c.Totals.Blocked) * 1e3, "ms");
                run.Record("network sent", collectives.Sum(c => c.Totals.Bytes) / 1e6, "MB");
                if (_slowest.Count > 0)
                {
                    run.Record("most waited-on rank", _slowest.MaxBy(s => s.Count).Rank, "rank");
                }

                run.Add(new ProfileTable("collectives", ["collective", "operation", "calls", "bytes sent", "wall ms", "blocked ms"],
                    [.. collectives.Select(c => (IReadOnlyList<string>)[c.Key.Collective, c.Key.Operation, c.Totals.Count.ToString(inv), c.Totals.Bytes.ToString(inv),
                        (c.Totals.Seconds * 1e3).ToString("F3", inv), (c.Totals.Blocked * 1e3).ToString("F3", inv)])]));
                run.Add(new ProfileTable("transfers", ["transport/pair", "transfers", "bytes", "wall ms"],
                    [.. pairs.OrderByDescending(p => p.Totals.Seconds).Select(p => (IReadOnlyList<string>)[$"{p.Key.Transport}/{p.Key.From}->{p.Key.To}",
                        p.Totals.Count.ToString(inv), p.Totals.Bytes.ToString(inv), (p.Totals.Seconds * 1e3).ToString("F3", inv)])]));
                if (syncs.Count > 0)
                {
                    // A step's buckets: how many, how many went while the backward pass ran, and what the step waited after it.
                    var first = syncs[0].Value;
                    run.Record("gradient steps", first.Steps, "steps");
                    run.Record("buckets per step", first.Buckets / (double)Math.Max(1, first.Steps), "buckets");
                    run.Record("exposed network per step", first.Exposed / Math.Max(1, first.Steps) * 1e3, "ms");
                    run.Add(new ProfileTable("gradient buckets", ["rank", "steps", "buckets/step", "during backward", "bucket bytes", "network ms/step", "exposed ms/step"],
                        [.. syncs.Select(p => (IReadOnlyList<string>)[p.Key.ToString(inv), p.Value.Steps.ToString(inv),
                            (p.Value.Buckets / (double)Math.Max(1, p.Value.Steps)).ToString("F1", inv), (p.Value.Overlapped / (double)Math.Max(1, p.Value.Buckets)).ToString("P0", inv),
                            p.Value.BucketBytes.ToString(inv), (p.Value.Network / Math.Max(1, p.Value.Steps) * 1e3).ToString("F3", inv),
                            (p.Value.Exposed / Math.Max(1, p.Value.Steps) * 1e3).ToString("F3", inv)])]));
                }

                if (stages.Count > 0)
                {
                    run.Add(new ProfileTable("pipeline stages", ["rank", "stage", "steps", "wall ms/step", "blocked ms/step", "bubble"],
                        [.. stages.Select(p => (IReadOnlyList<string>)[p.Key.Rank.ToString(inv), p.Key.Stage.ToString(inv), p.Totals.Steps.ToString(inv),
                            (p.Totals.Wall / Math.Max(1, p.Totals.Steps) * 1e3).ToString("F3", inv), (p.Totals.Blocked / Math.Max(1, p.Totals.Steps) * 1e3).ToString("F3", inv),
                            (p.Totals.Bubble / Math.Max(1, p.Totals.Steps)).ToString("P0", inv)])]));
                }
            }
        }
    }

    // One transport's transfer totals by pair: a square of (from · width + to), widened as higher ranks appear.
    private sealed class PairTotals
    {
        private (long Count, long Bytes, double Seconds)[] _totals = [];
        private bool[] _seen = [];
        private int _width;

        public void Add(int from, int to, long bytes, double seconds)
        {
            int needed = Math.Max(from, to) + 1;
            if (needed > _width)
            {
                int width = Math.Max(needed, 2 * _width);
                var totals = new (long, long, double)[width * width];
                var seen = new bool[width * width];
                for (int a = 0; a < _width; a++)
                {
                    Array.Copy(_totals, a * _width, totals, a * width, _width);
                    Array.Copy(_seen, a * _width, seen, a * width, _width);
                }

                (_totals, _seen, _width) = (totals, seen, width);
            }

            int at = (from * _width) + to;
            var (count, sum, wall) = _totals[at];
            _totals[at] = (count + 1, sum + bytes, wall + seconds);
            _seen[at] = true;
        }

        // Every pair with a transfer, as (from, to, totals).
        public IEnumerable<(int From, int To, (long Count, long Bytes, double Seconds) Totals)> All()
        {
            for (int at = 0; at < _totals.Length; at++)
            {
                if (_seen[at])
                {
                    yield return (at / _width, at % _width, _totals[at]);
                }
            }
        }
    }
}
