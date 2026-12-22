// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Networking.Compression;

namespace Idrak.Networking.Training;

/// <summary>
/// The measurement behind the "cluster" setting advisor (plan 23, decision 4; <see cref="ClusterSettingAdvisor"/>). While
/// it is on (<see cref="ClusterOptions.Suggest"/>, unset: while someone listens at <see cref="TelemetryLevel.Suggestions"/>)
/// the reduction times its first warm steps (<see cref="ClusterOptions.SuggestSteps"/> of them): each step's time from one
/// step's end to the next, with the wall time of its reduction replaced by the network time the step waited for (the
/// virtual clock's on a simulated transport, so a simulated step is the cluster's), the network's time and the backward
/// pass's. Cold steps are measured apart and not used (rule 76): the first step, and every step during which a device of the
/// process ran a tuning (<see cref="Idrak.Abstraction.Devices.Backend.TuningMeasurements"/> moved: a measurement of candidates waits for the machine
/// to settle, which a warm step does not). From the step the warm steps could first be done, each step takes one decision:
/// the ranks' figures reduced, so every rank sees the same sums; while a rank is short of its warm steps the measurement goes
/// on to the next step's decision, up to <see cref="ClusterOptions.SuggestMaxSteps"/> steps measured. Then rank 0 asks the
/// advisors with the means over the warm steps and the ranks, the cold steps reported apart (with none warm, the "cluster"
/// advisor says so), and the measurement ends for the run. Nothing a run computes changes: the figures are reduced after
/// the step's own reduction. Off, the cost is one field read a step. A group that changes (a fault) ends the measurement on
/// every member.
/// <para>
/// Every rank must decide alike (the figures' collective is taken by all or none): an in-process run resolves the setting
/// once as it starts (<c>InProcessCluster.Run</c>: set, or whether someone listens then) and every rank takes it, with its
/// warm steps, from its context; collectives without that context decide once per run whichever rank comes
/// first (keyed by the run's options instance); ranks in processes of their own agree in one collective as they start.
/// Each suggestion is published once a run (the published set is the run's too). The figures' collectives are network
/// traffic, on a simulated transport's clock like any other: the event log's header keeps the setting and the decisions
/// taken (<see cref="IAdviceRecord"/>), and a replay from the log (<c>ClusterReplay.Run</c> with it, <c>idrak cluster replay
/// --from</c>) takes as many at the same steps whatever its own tuning does (<see cref="ClusterOptions.SuggestDecisions"/>);
/// a log joined from a journal that was never sealed does not know them, and its replay decides as it measures.
/// </para>
/// </summary>
internal partial class GradientReduction
{
    // A run's decision and what it published, shared by its ranks in one process (and by its synchronisations: a pretraining
    // run's stages each start one), held as long as the run's options are: each run's options (by reference, held weakly)
    // and its advice, walked in order under the list's lock, the entries of runs whose options are gone dropped as it is.
    private static readonly List<(WeakReference<ClusterOptions> Options, RunAdvice Advice)> Runs = [];

    private AdviceMeter? _meter;
    private RunAdvice? _own;

    private sealed class RunAdvice
    {
        public bool? Wanted;
        public readonly List<(string Setting, string Value)> Published = [];        // each suggestion once, in the order published
    }

    private sealed class AdviceMeter
    {
        public int Warm;                                                      // the warm steps wanted (the run's setting)
        public int Limit;                                                     // the steps measured at most, warm and cold
        public int? Decisions;                                                // a replay's: the decisions its run took
        public int Taken;                                                     // the decisions taken
        public long Tunings = -1;                                              // the process's tuning count as the last step ended
        public int Steps, Cold;                                               // the warm steps used, the cold steps
        public double Step, Exposed, Network, Backward, ColdStep;           // seconds, summed over the warm steps (the cold ones apart)
        public bool Simulated;
        public (TimeSpan Exposed, TimeSpan Network, TimeSpan Backward, TimeSpan ReduceWall, bool OnClock)? Pending;   // the step's, until it ends

        // The step the measurement ends at the latest: a replay's last decision, else the limit's.
        public long Last => Decisions is { } d ? (long)Warm + d : 1L + Limit;
    }

    // On while someone listens for suggestions, unless the settings say otherwise.
    private bool AdviceWanted => World > 1 && (Options.Suggest ?? Telemetry.IsEnabled(TelemetryLevel.Suggestions));

    // This step is one the advisor measures.
    private bool AdviceStep => _meter is { } meter && StepsInGroup >= 2 && StepsInGroup <= meter.Last;

    // The run's setting where the run resolved it (an in-process run does as it starts, and a replay takes its log's): the
    // decision and its warm steps; else the synchronisation's own options.
    private ClusterOptions? RunSetting => Collectives.Context?.Options is { Suggest: not null } run ? run : null;

    private RunAdvice Run => Collectives.Context?.Options is { } run ? AdviceOf(run) : _own ??= new RunAdvice();

    // The advice of the run with these options: the one kept, else a new one kept from now on.
    private static RunAdvice AdviceOf(ClusterOptions options)
    {
        lock (Runs)
        {
            RunAdvice? found = null;
            for (int i = Runs.Count - 1; i >= 0; i--)
            {
                if (!Runs[i].Options.TryGetTarget(out var kept))
                {
                    Runs.RemoveAt(i);
                }
                else if (ReferenceEquals(kept, options))
                {
                    found = Runs[i].Advice;
                }
            }

            if (found is null)
            {
                found = new RunAdvice();
                Runs.Add((new WeakReference<ClusterOptions>(options), found));
            }

            return found;
        }
    }

    // The run's decision for ranks of one process: the first rank's, every other's the same.
    private bool DecideInProcess()
    {
        if (RunSetting is { } setting)
        {
            return World > 1 && setting.Suggest == true;
        }

        var run = Run;
        lock (run)
        {
            run.Wanted ??= AdviceWanted;
            return run.Wanted.Value;
        }
    }

    private void StartAdvice(bool on)
    {
        var setting = RunSetting ?? Options;
        _meter = on && World > 1
            ? new AdviceMeter { Warm = setting.SuggestSteps, Limit = Math.Max(setting.SuggestSteps, setting.SuggestMaxSteps), Decisions = setting.SuggestDecisions }
            : null;
    }

    private void StopAdvice() => _meter = null;

    // Ranks in processes of their own: on when any rank's is (one float, once, over a real transport).
    private bool AgreeAdvice()
    {
        Span<float> wanted = [AdviceWanted ? 1f : 0f];
        Values.AllReduce(wanted, ReduceOp.Max);
        return wanted[0] > 0f;
    }

    protected override void StepTimed(TimeSpan wall)
    {
        if (_meter is not { } meter)
        {
            return;
        }

        // A step during which a device of the process began or ended a tuning is cold (its time is the tuning's as much as
        // the step's); a step whose start was not seen counts as cold too.
        long tunings = Idrak.Abstraction.Devices.Backend.TuningMeasurements;
        bool cold = meter.Tunings < 0 || tunings != meter.Tunings;
        meter.Tunings = tunings;
        if (meter.Pending is not { } step)
        {
            return;
        }

        meter.Pending = null;
        double time = Math.Max(0, (wall - step.ReduceWall + step.Exposed).TotalSeconds);
        meter.Simulated |= step.OnClock;
        if (cold)
        {
            meter.Cold++;
            meter.ColdStep += time;
        }
        else if (meter.Steps < meter.Warm)
        {
            meter.Steps++;                                     // every rank's first warm steps alone, so each gives as many
            meter.Step += time;
            meter.Exposed += step.Exposed.TotalSeconds;
            meter.Network += step.Network.TotalSeconds;
            meter.Backward += step.Backward.TotalSeconds;
        }

        if (StepsInGroup < 1L + meter.Warm)
        {
            return;                                            // the warm steps cannot be done yet: no decision
        }

        bool ended = true;
        try
        {
            ended = Decide(meter);
        }
        finally
        {
            if (ended)
            {
                _meter = null;                                 // measured once a run
            }
        }
    }

    // One decision (one collective): the ranks' figures summed, so every rank goes on or ends alike. It ends once no rank is
    // short of its warm steps, at the limit, or at a replay's last decision; then the record of a simulated run keeps the
    // decisions taken, and the advisors are asked. True when the measurement ended.
    private bool Decide(AdviceMeter meter)
    {
        meter.Taken++;
        Span<float> figures = [(float)meter.Step, (float)meter.Exposed, (float)meter.Network, (float)meter.Backward,
            meter.Steps, meter.Cold, (float)meter.ColdStep, meter.Steps < meter.Warm ? 1f : 0f];
        Values.AllReduce(figures);
        bool last = meter.Decisions is { } decisions ? meter.Taken >= decisions : StepsInGroup >= meter.Last;
        if (!last && (meter.Decisions is not null || figures[7] > 0f))
        {
            return false;                                      // a rank short of warm steps (or a replay's decisions to come)
        }

        (Collectives.Transport as IAdviceRecord)?.AdviceDecided(meter.Taken);
        Advise(meter, figures);
        return true;
    }

    // The figures' means over the warm steps and the ranks (the cold steps' apart), then rank 0 asks the advisors.
    private void Advise(AdviceMeter meter, ReadOnlySpan<float> figures)
    {
        double warm = figures[4], cold = figures[5], count = Math.Max(1, warm);
        double step = figures[0] / count, exposed = figures[1] / count, network = figures[2] / count, backward = figures[3] / count;
        double coldStep = cold > 0 ? figures[6] / cold : 0;
        if (Collectives.Rank != 0)
        {
            return;                                            // rank 0 publishes the run's suggestions
        }

        string compression = _layout.Sharded ? "none" : _compressor.Name;
        var measure = new ClusterStepMeasure(Options, Name, Collectives.Name, compression, World, Collectives.Context?.Topology.Nodes.Count ?? 1, (int)(warm / World),
            TimeSpan.FromSeconds(step), TimeSpan.FromSeconds(exposed), TimeSpan.FromSeconds(network), TimeSpan.FromSeconds(backward),
            (long)_layout.Total * sizeof(float), (long)_layout.BucketValues * sizeof(float), _layout.Count, meter.Simulated)
        {
            ColdSteps = (int)(cold / World),
            ColdStep = TimeSpan.FromSeconds(coldStep),
        };
        if (!Telemetry.IsEnabled(TelemetryLevel.Suggestions))
        {
            return;
        }

        var published = Run.Published;
        lock (published)
        {
            // The advisors handed over (ClusterOptions.Providers: Idrak.Network's "cluster", an app's own), each asked in turn.
            var situation = new AdviceSituation(Collectives.Device, measure, null);
            foreach (var advisor in Options.Providers.Advisors)
            {
                foreach (var suggestion in advisor.Suggest(situation))
                {
                    if (!published.Contains((suggestion.Setting, suggestion.Value)))
                    {
                        published.Add((suggestion.Setting, suggestion.Value));
                        Telemetry.Suggestion(in suggestion);
                    }
                }
            }
        }
    }
}
