// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Abstraction.Cluster;
using Idrak.Datasets;
using Idrak.Datasets.Abstractions;
using Idrak.Diagnostics;
using Idrak.Layers;
using Idrak.Optimizers;
using Idrak.Training.Abstractions;

namespace Idrak.Training;

/// <summary>A quantity tracked during training and evaluation, computed as a mean over samples (<see cref="IMetric"/> from functions).</summary>
/// <param name="Name">Short name used in logs, e.g. "mae".</param>
/// <param name="BatchMean">Returns the batch mean as a scalar tensor, given (predictions, targets).</param>
/// <param name="Finalize">Optional transform of the epoch mean, e.g. a square root for RMSE.</param>
public sealed record Metric(string Name, Func<Tensor, Tensor, Tensor> BatchMean, Func<double, double>? Finalize = null) : IMetric
{
    Tensor IMetric.BatchMean(Tensor predictions, Tensor targets) => BatchMean(predictions, targets);

    double IMetric.Finish(double mean) => Finalize?.Invoke(mean) ?? mean;

    /// <summary>Mean absolute error.</summary>
    public static Metric MeanAbsoluteError { get; } = new("mae", Losses.MeanAbsoluteError);

    /// <summary>Mean squared error.</summary>
    public static Metric MeanSquaredError { get; } = new("mse", Losses.MeanSquaredError);

    /// <summary>Root mean squared error (in the units of the targets).</summary>
    public static Metric RootMeanSquaredError { get; } = new("rmse", Losses.MeanSquaredError, Math.Sqrt);

    /// <summary>
    /// Classification accuracy: the arg-max of each prediction row matches the arg-max of the one-hot target.
    /// For single-column outputs it compares probabilities with 0.5 (see <see cref="BinaryAccuracy"/>).
    /// </summary>
    public static Metric Accuracy { get; } = new("accuracy", (p, t) => Tensor.MatchRate(p, t, 0.5f));

    /// <summary>Accuracy with integer class targets (the logits' shape without the last dimension), e.g. next-token prediction.</summary>
    public static Metric SparseAccuracy { get; } = new("accuracy", (p, t) =>
    {
        using var oneHot = Tensor.OneHot(t.Reshape(p.Shape[..^1]), p.Shape[^1]);
        return Tensor.MatchRate(p, oneHot, 0.5f);
    });

    /// <summary>Binary accuracy for a single output column: (prediction ≥ threshold) == (target ≥ 0.5). Use threshold 0 for logits.</summary>
    public static Metric BinaryAccuracy(float threshold = 0.5f) => new("accuracy", (p, t) => Tensor.MatchRate(p, t, threshold));
}

/// <summary>
/// A loss function as an <see cref="ILoss"/>: (predictions, targets) → the scalar loss, such as one of <see cref="Losses"/>
/// (<c>new Loss(Losses.CrossEntropy)</c>) or a lambda; the common ones are here already (<see cref="CrossEntropy"/>).
/// </summary>
/// <param name="compute">The batch's loss from (predictions, targets).</param>
public sealed class Loss(Func<Tensor, Tensor, Tensor> compute) : ILoss
{
    private readonly Func<Tensor, Tensor, Tensor> _compute = compute ?? throw new ArgumentNullException(nameof(compute));

    /// <summary>Mean squared error (<see cref="Losses.MeanSquaredError"/>).</summary>
    public static Loss MeanSquaredError { get; } = new(Losses.MeanSquaredError);

    /// <summary>Mean absolute error (<see cref="Losses.MeanAbsoluteError"/>).</summary>
    public static Loss MeanAbsoluteError { get; } = new(Losses.MeanAbsoluteError);

    /// <summary>Cross-entropy from logits and one-hot targets (<see cref="Losses.CrossEntropy(Tensor, Tensor)"/>).</summary>
    public static Loss CrossEntropy { get; } = new(Losses.CrossEntropy);

    /// <summary>Cross-entropy from logits and class indices (<see cref="Losses.SparseCrossEntropy(Tensor, Tensor)"/>).</summary>
    public static Loss SparseCrossEntropy { get; } = new(Losses.SparseCrossEntropy);

    /// <summary>Per-pixel cross-entropy from logits and class indices (<see cref="Losses.PixelCrossEntropy(Tensor, Tensor)"/>).</summary>
    public static Loss PixelCrossEntropy { get; } = new(Losses.PixelCrossEntropy);

    /// <summary>Binary cross-entropy from probabilities (<see cref="Losses.BinaryCrossEntropy"/>).</summary>
    public static Loss BinaryCrossEntropy { get; } = new(Losses.BinaryCrossEntropy);

    /// <summary>Binary cross-entropy from logits (<see cref="Losses.BinaryCrossEntropyWithLogits"/>).</summary>
    public static Loss BinaryCrossEntropyWithLogits { get; } = new(Losses.BinaryCrossEntropyWithLogits);

    /// <inheritdoc />
    public Tensor Compute(Tensor predictions, Tensor targets) => _compute(predictions, targets);
}

/// <summary>Loss and metrics of a model on a dataset.</summary>
/// <param name="Loss">Mean loss.</param>
/// <param name="Metrics">Metric values by name.</param>
/// <param name="Samples">Samples evaluated.</param>
public sealed record EvaluationResult(double Loss, IReadOnlyDictionary<string, double> Metrics, int Samples);

/// <summary>
/// Runs the training loop: batches from a <see cref="DataLoader"/> (or any other <see cref="IBatchSource"/>), forward,
/// loss, backward, optimizer step, metrics, validation, early stopping, and telemetry for every step. Memory for each
/// step is recycled automatically, and the loss is accumulated on the device so the GPU is only synchronized once per
/// epoch (unless per-batch telemetry is requested).
/// </summary>
/// <example>
/// <code>
/// var trainer = new Trainer(model, new Adam(model.Parameters(), 1e-3f), Losses.MeanSquaredError)
/// {
///     Metrics = { Metric.MeanAbsoluteError },
///     EarlyStoppingPatience = 20,
/// };
/// var history = trainer.Fit(trainLoader, epochs: 300, validation: testLoader);
/// </code>
/// </example>
public sealed class Trainer(Module model, Optimizer optimizer, ILoss loss) : IDisposable
{
    private readonly bool _ownsOptimizer;

    /// <summary>A trainer of <paramref name="model"/> by <paramref name="optimizer"/> with a loss function (<c>Losses.MeanSquaredError</c>, a lambda).</summary>
    public Trainer(Module model, Optimizer optimizer, Func<Tensor, Tensor, Tensor> loss) : this(model, optimizer, new Loss(loss))
    {
    }

    /// <summary>
    /// Creates the trainer from factories instead of ready-made objects: <paramref name="optimizer"/> receives the
    /// model's trainable parameters (those with <see cref="Tensor.RequiresGrad"/>; all of them unless some were frozen),
    /// and <paramref name="scheduler"/>, when given, receives the created optimizer. The trainer owns the optimizer it
    /// created and disposes it in <see cref="Dispose"/>.
    /// </summary>
    /// <example>
    /// <code>
    /// using var trainer = new Trainer(model, Losses.CrossEntropy,
    ///     optimizer: p => new AdamW(p, 0.003f, weightDecay: 1e-4f),
    ///     scheduler: o => new CosineAnnealing(o, epochs, warmupEpochs: 1));
    /// </code>
    /// </example>
    public Trainer(Module model, ILoss loss, Func<IEnumerable<Tensor>, Optimizer> optimizer, Func<Optimizer, ILearningRateScheduler>? scheduler = null)
        : this(model, CreateOptimizer(model, optimizer), loss)
    {
        _ownsOptimizer = true;
        Scheduler = scheduler?.Invoke(Optimizer);
    }

    /// <summary>The factory form (see the one with an <see cref="ILoss"/>) with a loss function (<c>Losses.CrossEntropy</c>, a lambda).</summary>
    public Trainer(Module model, Func<Tensor, Tensor, Tensor> loss, Func<IEnumerable<Tensor>, Optimizer> optimizer,
        Func<Optimizer, ILearningRateScheduler>? scheduler = null)
        : this(model, new Loss(loss), optimizer, scheduler)
    {
    }

    private static Optimizer CreateOptimizer(Module model, Func<IEnumerable<Tensor>, Optimizer> factory)
    {
        ArgumentNullException.ThrowIfNull(factory);
        return factory(model.Parameters().Where(p => p.RequiresGrad).ToList());
    }

    /// <summary>Called on the training thread after every epoch, with the same summary telemetry publishes.</summary>
    public Action<EpochCompleted>? OnEpoch { get; init; }

    /// <summary>
    /// Code run at fixed points of <see cref="Fit"/>, in this order (see <see cref="ITrainerCallback"/>): e.g.
    /// <see cref="EarlyStopping"/>, <see cref="Checkpoint"/> and <see cref="CsvLog"/>, or your own.
    /// </summary>
    public List<ITrainerCallback> Callbacks { get; } = [];

    /// <summary>The model being trained.</summary>
    public Module Model { get; } = model;

    /// <summary>The optimizer updating the model.</summary>
    public Optimizer Optimizer { get; } = optimizer;

    /// <summary>The loss (predictions, targets) → scalar.</summary>
    public ILoss Loss { get; } = loss ?? throw new ArgumentNullException(nameof(loss));

    /// <summary>Extra quantities to report each epoch (<see cref="Metric"/> or any <see cref="IMetric"/>).</summary>
    public List<IMetric> Metrics { get; } = [];

    /// <summary>
    /// Stop when the monitored loss (validation loss if available, else training loss) has not improved
    /// for this many epochs. Null disables early stopping.
    /// </summary>
    public int? EarlyStoppingPatience { get; init; }

    /// <summary>
    /// When early stopping is on, restore the weights of the best epoch at the end of training, whether early stopping
    /// ended it or it ran every epoch. Default true.
    /// </summary>
    public bool RestoreBestWeights { get; init; } = true;

    /// <summary>Minimum decrease of the monitored loss that counts as an improvement.</summary>
    public double MinImprovement { get; init; }

    /// <summary>Adjusts the learning rate after every epoch (e.g. <see cref="CosineAnnealing"/>).</summary>
    public ILearningRateScheduler? Scheduler { get; init; }

    /// <summary>When set, gradients are clipped to this global L2 norm before each step (recommended for RNNs).</summary>
    public float? MaxGradientNorm { get; init; }

    /// <summary>
    /// Data-parallel training: this rank's collectives (a simulated cluster's rank, or a real one's), or null (the
    /// default) to train in this process alone, exactly as without it. With a cluster every rank runs <see cref="Fit"/>
    /// with a model of its own on its rank's device: a <see cref="DataLoader"/>'s (any <see cref="IShardableBatchSource"/>'s)
    /// samples are sharded by position (rank r takes the epoch's samples k·W + r, so batch k of every rank together is batch
    /// k of one process with batches W times as large; a shuffling loader needs a seed, so every rank draws the same order),
    /// another batch source by batch.
    /// After each backward pass the gradients are summed across the ranks, weighted by each rank's samples
    /// (<see cref="GradientSyncs"/>), so every rank updates with the gradient of the whole step; the reported losses and
    /// metrics are over every rank's samples, so every rank makes the same early-stopping decision; validation is
    /// sharded the same way; the model's buffers (batch-norm statistics) are rank 0's at every epoch's end; dropout masks
    /// differ by rank; callbacks that write files write on rank 0.
    /// </summary>
    public ICollectives? Cluster { get; init; }

    /// <summary>
    /// Where a stopped cluster run writes the checkpoint of its last finished step: a run steered through
    /// <c>ClusterRunControl</c> or a launcher's control file (a dashboard's stop) stops every rank at one step boundary with
    /// <see cref="ClusterRunStoppedException"/>, and first writes <c>checkpoint-STEP</c> here (the weights, the optimizer's
    /// state, every rank's share joined in a sharded run, and the step), which <see cref="ResumeFrom"/> goes on from. Null:
    /// the stop writes nothing.
    /// </summary>
    public string? StopFolder { get; init; }

    /// <summary>
    /// A checkpoint to go on from: a <c>checkpoint-STEP</c> folder a stop (<see cref="StopFolder"/>) or a run's checkpoints
    /// (<see cref="CheckpointFolder"/>) wrote. Its weights, the optimizer's state, the early-stopping state and each dropout
    /// layer's place in its random source are loaded, and the steps it finished are drawn as before but not trained, so the
    /// run ends bit for bit as the uninterrupted one. Its <see cref="Fit"/> must be the checkpointed run's (the same data,
    /// batches, epochs and seeds, dropout from seeded sources). A weights-only checkpoint (a folder with <c>model.ikw</c> or
    /// the <see cref="Checkpoint"/> callback's <c>last.ikw</c>, or an <c>.ikw</c> file) still loads: its weights alone, from
    /// the first step. Null: from the start.
    /// </summary>
    public string? ResumeFrom { get; init; }

    /// <summary>
    /// The best epoch of the run whose weights this one goes on from, for weights alone (<see cref="Checkpoint"/>'s; a
    /// checkpoint of <see cref="ResumeFrom"/> brings its own): its monitored loss, and its number counted from this run's
    /// first epoch (0 the one just before, -1 the one before that). Only an epoch better than it is a best one, so
    /// <c>best.ikw</c> is not replaced by a worse; <see cref="TrainingHistory.BestEpoch"/> stays at it until then. Null (the
    /// default): this run's first epoch is its best so far.
    /// </summary>
    public (double Loss, int Epoch)? EarlierBest { get; init; }

    /// <summary>
    /// Where the run writes a resumable checkpoint, <c>checkpoint-STEP</c>, every <see cref="CheckpointEveryEpochs"/> epochs:
    /// the weights, the optimizer's state, the steps finished, the early-stopping state (the best loss and epoch, the
    /// epochs since, the best weights it keeps) and each dropout layer's draws, which <see cref="ResumeFrom"/> goes on from.
    /// Each is written whole under another name, then moved into place, so a crash never leaves half of one. Null (the
    /// default): none (the <see cref="Checkpoint"/> callback writes weights alone).
    /// </summary>
    public string? CheckpointFolder { get; init; }

    /// <summary>Every how many epochs <see cref="CheckpointFolder"/> gets a checkpoint (1 by default: each epoch).</summary>
    public int CheckpointEveryEpochs { get; init; } = 1;

    /// <summary>How many of the run's latest checkpoints <see cref="CheckpointFolder"/> keeps (1 by default: the newest; older ones are removed).</summary>
    public int CheckpointKeep { get; init; } = 1;

    /// <summary>
    /// What a step that runs out of memory does (<see cref="OutOfMemoryPolicies"/>, by name): <see cref="OutOfMemoryPolicies.Split"/>
    /// (the default unless IDRAK_OOM_POLICY names another) cuts the step's samples into twice as many parts after each
    /// failure, down to one sample a part, and adds their gradients up, so the update is the whole step's (within the
    /// rounding of a sum taken in another order; a loss that is not a mean over its samples, or dropout, which draws a mask a
    /// part, gives another step); <see cref="OutOfMemoryPolicies.None"/> throws. The parts found stay for the rest of the
    /// run, and each recovery is reported to the telemetry (<c>OutOfMemoryRecovered</c>). An allocation failure is told by
    /// its type alone (<see cref="OutOfMemoryPolicies.IsAllocationFailure"/>); any other error is thrown as it is. A
    /// data-parallel run (<see cref="Cluster"/>) does not split: its ranks would no longer run the same steps.
    /// </summary>
    public string OutOfMemoryPolicy { get; init; } = OutOfMemoryPolicies.DefaultName;

    /// <summary>The cluster settings a <see cref="Cluster"/> run uses (the synchronisation, the wire, the starting state), or null: <see cref="Abstraction.Cluster.ClusterOptions.FromEnvironment"/>.</summary>
    public ClusterOptions? ClusterOptions { get; init; }

    private Device Device => Model.WeightsDevice ?? Device.Default;

    /// <summary>
    /// Trains for up to <paramref name="epochs"/> passes over <paramref name="train"/>. Training ends early when early
    /// stopping triggers or a callback calls <see cref="TrainerContext.Stop"/> (the history is returned as usual), or when
    /// <paramref name="cancellationToken"/> is cancelled: the loop ends after the current batch, callbacks see
    /// <see cref="ITrainerCallback.OnTrainEnd"/>, and <see cref="OperationCanceledException"/> is thrown. On a cluster
    /// (<see cref="Cluster"/>) a cancelled token asks the ranks to stop instead: they agree at a step boundary,
    /// every rank leaves there with <see cref="ClusterRunStoppedException"/> (<see cref="ClusterRunStoppedException.Agreed"/>),
    /// and rank 0 first writes the stop's checkpoint in <see cref="StopFolder"/> when it is set.
    /// </summary>
    public TrainingHistory Fit(IBatchSource train, int epochs, IBatchSource? validation = null, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(CheckpointEveryEpochs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(CheckpointKeep);
        var device = Device;
        var history = new TrainingHistory();
        var totalTime = Stopwatch.StartNew();
        float[][]? bestWeights = null;
        int epochsWithoutImprovement = 0;
        long step = 0, begun = -1;
        bool cancelled = false, present = true;
        var callbacks = Callbacks.ToArray();
        var clusterOptions = Cluster is null ? null : ClusterOptions ?? Abstraction.Cluster.ClusterOptions.FromEnvironment();
        if (clusterOptions is { Pipelined: true })
        {
            throw new NotSupportedException("Pipeline placement (IDRAK_CLUSTER_PLACEMENT=pipeline) cuts a decoder into stages (PipelineStage; the Pretrainer trains through it); the Trainer runs with single placement.");
        }

        using var sync = Cluster is { } cluster ? GradientSyncs.Create(cluster, Optimizer, clusterOptions) : null;
        var sharded = sync as IShardedGradientSync;                         // asked once: the update, gathers and state are its
        if (sync is not null && train is IShardableBatchSource { Seeded: false })
        {
            throw new ArgumentException("Data-parallel training draws one order of the samples on every rank: give the training DataLoader a seed.", nameof(train));
        }

        // A source that shares each step among the ranks that take part in it (a loader over a sample source: every rank
        // draws the step's samples as one process with batches W times as large, and keeps its own), so a group that changes
        // from step to step (a simulated late join, a replay's end) still trains every sample and every rank runs the same
        // steps. Another source is sharded by epoch, and a rank of it cannot sit a step out.
        var stepShares = sync is not null && train is IShardableBatchSource { StepShares: { } shares } ? shares : null;
        int fullWorld = sync?.WorldSize ?? 1;                               // before any step: every rank

        var context = new TrainerContext(Model, Optimizer, epochs, history, cancellationToken) { Rank = sync?.Rank ?? 0, WorldSize = sync?.WorldSize ?? 1 };
        bool batchCallbacks = callbacks.Length > 0;
        bool callbacksNeedLoss = callbacks.Any(c => c.NeedsBatchLoss);
        bool lead = sync is null || sync.Rank == 0;                         // the rank that publishes telemetry
        List<Tensor> buffers = sync is null ? [] : [.. Model.Buffers().Where(b => b.Size > 0)];
        using var seeds = sync is null ? null : Layers.Dropout.SeedsForRank(sync.Rank);
        var outOfMemory = sync is null ? OutOfMemoryPolicies.Get(OutOfMemoryPolicy) : null;   // a name nobody registered fails here, before any step
        int parts = 1;                                                      // one process: the parts a step runs in (more after running out of memory)
        long resumeStep = 0;
        if (ResumeFrom is { } from)
        {
            if (sync is not null && stepShares is null)
            {
                throw new NotSupportedException("A cluster run resumes from a stop's checkpoint with a DataLoader over a sample source (shared by step); this run's source is sharded by epoch.");
            }

            var resumed = ReadStop(from, sync);
            resumeStep = resumed.Step;
            if (resumed.BestLoss is { } bestLoss)
            {
                history.BestLoss = bestLoss;                                // the early-stopping state the stopped run had
                history.BestEpoch = resumed.BestEpoch;
                epochsWithoutImprovement = resumed.SinceBest;
                bestWeights = resumed.BestWeights;
            }
        }
        else if (EarlierBest is { } earlier)
        {
            (history.BestLoss, history.BestEpoch) = earlier;
        }

        if (sync is not null)
        {
            sync.Start();                                                   // every rank from the same weights
            sync.Broadcast(buffers);
        }

        // On a cluster a cancelled token asks the ranks to stop and they agree at a step boundary, so no rank
        // leaves a step the others are in; in one process the token stops the loop after the current batch, as before.
        var agreement = Cluster is { } ranks ? StopAgreements.For(ranks, clusterOptions) : null;
        agreement?.Reset();
        using var asks = agreement?.Watch(cancellationToken) ?? default;
        bool Cancelled() => agreement is null && cancellationToken.IsCancellationRequested;

        // The run steered from outside stops at a step boundary (ClusterRunStoppedException): the last finished step's
        // checkpoint first, every rank taking part as a saving step does; so does a stop the ranks agreed on.
        bool Begin(long at)
        {
            try
            {
                if (agreement is not null && agreement.Agree(at))
                {
                    throw agreement.Stopped(at);                            // every rank at this same boundary
                }

                return sync!.BeginStep(at);
            }
            catch (ClusterRunStoppedException) when (StopFolder is not null && at > resumeStep)
            {
                WriteState(StopFolder, at, sync, State(at), keep: null);
                throw;
            }
        }

        // The state a checkpoint keeps at `at` steps finished, beside the weights and the optimizer's.
        TrainState State(long at) => new(at, double.IsFinite(history.BestLoss) ? history.BestLoss : null, history.BestEpoch, epochsWithoutImprovement, bestWeights,
            [.. Dropouts(Model).Select(d => d.Draws)]);

        if (lead && Telemetry.IsEnabled(TelemetryLevel.Training))
        {
            Telemetry.TrainingStarted(new TrainingStarted(
                Model.Summary(), Optimizer.GetType().Name, device, epochs, train.SampleCount ?? 0, validation?.SampleCount,
                train.BatchSize ?? 0, train.BatchCount ?? 0, Model.ParameterCount, Optimizer.LearningRate, ComputeResources.MaxCpuThreads));
        }

        foreach (var callback in callbacks)
        {
            callback.OnTrainBegin(context);
        }

        // Running sums live on the device: [loss, metric 1, metric 2, ...], each weighted by batch size.
        using var sums = Tensor.Zeros([1 + Metrics.Count], device);
        int epoch = 0;
        for (epoch = 1; epoch <= epochs; epoch++)
        {
            if (Cancelled())
            {
                cancelled = true;
                epoch--;
                break;
            }

            context.Epoch = epoch;
            var epochTime = Stopwatch.StartNew();
            Model.Train();
            sums.Backend.Fill(sums.Storage, sums.Size, 0f);
            int samples = 0, epochStep = 0;
            bool perBatch = lead && Telemetry.IsEnabled(TelemetryLevel.Batches);
            long dataStart = Stopwatch.GetTimestamp();

            using var batches = (sync is null ? train
                : stepShares is not null ? stepShares.Draw(fullWorld, () => present ? (sync.Rank, sync.WorldSize) : null)
                : Shard(train, sync)).GetEnumerator();
            while (true)
            {
                if (stepShares is not null && step != begun && step >= resumeStep)
                {
                    present = Begin(step);                                  // before the step is drawn: its share follows the group
                    begun = step;
                }

                // With a cluster a rank whose share of the epoch has ended goes on adding nothing until every rank's has; a
                // loader shared by step gives every rank the same steps.
                bool has = batches.MoveNext();
                if (!has && (sync is null || stepShares is not null))
                {
                    break;
                }

                var batch = has ? batches.Current : null;
                using var _ = batch;
                if (step < resumeStep)
                {
                    // A step the stopped run finished (ResumeFrom): drawn alike, so every order and share stays the same, not trained.
                    step++;
                    epochStep++;
                    context.Step = step;
                    dataStart = Stopwatch.GetTimestamp();
                    continue;
                }

                if (sync is not null && stepShares is null && step != begun)
                {
                    present = Begin(step);                                  // a simulated cluster's faults, late joins and replays act here
                    begun = step;
                }

                if (!present)
                {
                    // This rank sits the step out (a late joiner before it joins, every rank past a replay's last step): the
                    // ranks that take part train the step. Sharded by epoch, a rank cannot know where the others' epoch ends
                    // while it sits out, so only a replay's end (every rank out) is allowed there; anything else fails now,
                    // naming why, rather than leave the others waiting.
                    bool replayEnded = clusterOptions!.Simulation.ReplayStep is { } last && step > last;
                    if (stepShares is null && !replayEnded)
                    {
                        throw new InvalidOperationException($"Rank {sync!.Rank} sits out step {step} (a simulated late join): the Trainer shares a step among the ranks "
                            + $"that take part for a DataLoader over a sample source only; this run's training source ({train.GetType().Name}) is sharded by epoch, so the "
                            + "rank cannot keep in step with the others. Train from a DataLoader over a sample source, or run without late joins.");
                    }

                    if (!has)
                    {
                        break;
                    }

                    step++;
                    epochStep++;
                    context.Step = step;
                    dataStart = Stopwatch.GetTimestamp();
                    continue;
                }
                using var scope = new TensorScope();
                var dataTime = Stopwatch.GetElapsedTime(dataStart);
                long computeStart = Stopwatch.GetTimestamp();

                Tensor? predictions = null, batchLoss = null;
                double stepLoss = double.NaN;                               // one process: the step's loss, read only when someone needs it
                if (sync is null)
                {
                    stepLoss = TrainStep(batch!, sums, ref parts, outOfMemory!, perBatch || callbacksNeedLoss);
                    samples += batch!.Size;
                }
                else if (batch is not null)
                {
                    predictions = Model.Forward(batch.Features);
                    batchLoss = Loss.Compute(predictions, batch.Targets);
                    Optimizer.ZeroGrad();
                    using (sync?.Overlap(batch.Size))                       // gradient buckets go while the backward pass runs
                    {
                        batchLoss.Backward();
                    }
                }
                else
                {
                    Optimizer.ZeroGrad();
                    // No rows here this step: the overlap opened all the same, so this rank's buckets and header go in the
                    // order of the ranks that ran a backward pass.
                    sync?.Overlap(0)?.Dispose();
                }

                double reducedLoss = double.NaN;
                if (sync is not null)
                {
                    // The gradients of every rank's samples, weighted by each rank's count: one process's gradient of the step.
                    var reduced = sync.Reduce(batch?.Size ?? 0, batchLoss?.Item() ?? 0);
                    if (reduced.Tokens <= 0 && stepShares is null)
                    {
                        break;                                              // every rank's share of the epoch has ended
                    }

                    reducedLoss = reduced.Loss;
                }

                double? gradientNorm = null;
                if (sharded is not null)
                {
                    // A sharded run: each rank clips by the global norm and steps the parameters it owns; the
                    // weights come back from their owners.
                    gradientNorm = sharded.Update(MaxGradientNorm ?? 0f, readNorm: Telemetry.IsEnabled(TelemetryLevel.Gradients));
                }
                else if (sync is not null && Optimizer is IHostGradients)
                {
                    Optimizer.ClipAndStep(MaxGradientNorm ?? 0f);           // the reduced gradients are on the host: clipped there
                }
                else
                {
                    gradientNorm = MaxGradientNorm is { } maxNorm ? Optimizer.ClipGradientNorm(maxNorm)
                        : Telemetry.IsEnabled(TelemetryLevel.Gradients) ? Optimizer.GradientNorm() : null;
                    Optimizer.Step();
                }

                if (sync is not null && batch is not null)
                {
                    Accumulate(sums, batchLoss!, predictions!, batch.Targets, batch.Size);
                    samples += batch.Size;
                }

                step++;
                epochStep++;
                context.Step = step;
                sync?.Stepped(step);

                if (perBatch || batchCallbacks)
                {
                    // Reading the loss synchronizes (so compute time is real time); skipped when nobody needs it. With a
                    // cluster the loss is the step's over every rank, the same on each, so callbacks decide alike.
                    double lossValue = sync is not null ? reducedLoss : stepLoss;
                    var completed = new BatchCompleted(epoch, batch is null ? epochStep : batch.Index + 1, train.BatchCount ?? 0, step, batch?.Size ?? 0,
                        lossValue, Optimizer.LearningRate, gradientNorm, dataTime, Stopwatch.GetElapsedTime(computeStart));
                    if (perBatch)
                    {
                        Telemetry.BatchCompleted(completed);
                    }

                    foreach (var callback in callbacks)
                    {
                        callback.OnBatchEnd(context, completed);
                    }
                }

                if (context.StopRequested)
                {
                    break;
                }

                if (Cancelled())
                {
                    cancelled = true;
                    break;
                }

                dataStart = Stopwatch.GetTimestamp();
            }

            if (cancelled)
            {
                epoch--;   // the unfinished epoch is not summarized
                break;
            }

            if (resumeStep > 0 && step <= resumeStep)
            {
                Scheduler?.Step();                                          // an epoch the stopped run summarized already
                continue;
            }

            var totals = sums.ToArray();
            if (sync is not null)
            {
                // Every rank's sums and samples: the epoch's loss and metrics over all of them, the same on every rank.
                float[] all = [.. totals, samples];
                sync.Sum(all);
                (totals, samples) = (all[..^1], (int)all[^1]);
                sync.Broadcast(buffers);                                    // rank 0's batch-norm statistics on every rank
            }

            var (trainLoss, trainMetrics) = Read(totals, samples);
            EvaluationResult? validationResult = null;
            if (validation is not null)
            {
                using var whole = sharded?.Gather();                        // a sharded run's weights whole for the evaluation
                validationResult = sync is null ? Evaluate(validation) : EvaluateAcross(validation, sync);
            }

            double monitored = validationResult?.Loss ?? trainLoss;
            bool isBest = monitored < history.BestLoss - MinImprovement;
            if (isBest)
            {
                history.BestLoss = monitored;
                history.BestEpoch = epoch;
                epochsWithoutImprovement = 0;
                if (EarlyStoppingPatience is not null && RestoreBestWeights)
                {
                    using var whole = sharded?.Gather();
                    bestWeights = [.. Model.Parameters().Select(p => p.ToArray())];
                }
            }
            else
            {
                epochsWithoutImprovement++;
            }

            epochTime.Stop();
            var summary = new EpochCompleted(epoch, epochs, trainLoss, trainMetrics, validationResult?.Loss, validationResult?.Metrics,
                Optimizer.LearningRate, epochTime.Elapsed, samples / Math.Max(epochTime.Elapsed.TotalSeconds, 1e-9),
                ComputeResources.GetMemoryUsage(device), isBest);
            history.Add(summary);
            if (lead && Telemetry.IsEnabled(TelemetryLevel.Training))
            {
                Telemetry.EpochCompleted(summary);
            }

            OnEpoch?.Invoke(summary);
            _epochCallback?.Invoke(summary);
            foreach (var callback in callbacks)
            {
                callback.OnEpochEnd(context, summary);
            }

            Scheduler?.Step();
            if (CheckpointFolder is { } checkpoints && epoch % CheckpointEveryEpochs == 0)
            {
                WriteState(checkpoints, step, sync, State(step), CheckpointKeep);     // after the scheduler's step: a resumed run steps it the same
            }

            if (EarlyStoppingPatience is { } patience && epochsWithoutImprovement >= patience)
            {
                history.StoppedEarly = true;
                break;
            }

            if (context.StopRequested)
            {
                break;
            }
        }

        if (!cancelled)
        {
            sharded?.End();                                                 // a sharded run's weights whole on every rank again
        }

        // Also when the run reached its last epoch: a last epoch that was not the best leaves worse weights than
        // the history's BestEpoch reports.
        if (bestWeights is not null && history.Epochs.Count > 0 && history.Epochs[^1].Epoch != history.BestEpoch)
        {
            foreach (var (parameter, values) in Model.Parameters().Zip(bestWeights))
            {
                parameter.Load(values);
            }
        }

        foreach (var callback in callbacks)
        {
            callback.OnTrainEnd(context, history);
        }

        if (lead && Telemetry.IsEnabled(TelemetryLevel.Training))
        {
            Telemetry.TrainingCompleted(new TrainingCompleted(Math.Min(epoch, epochs), totalTime.Elapsed,
                history.Epochs.Count > 0 ? history.Epochs[^1].Loss : double.NaN, history.BestEpoch, history.BestLoss, history.StoppedEarly, cancelled));
        }

        if (agreement is null)
        {
            cancellationToken.ThrowIfCancellationRequested();
        }

        return history;
    }

    private Action<EpochCompleted>? _epochCallback;

    private const string StopStateFile = "train-state.json", StopWeightsFile = "model.ikw", StopOptimizerFile = "optimizer.safetensors",
        BestWeightsFile = "best-weights.safetensors", StateFormat = "idrak-train-state/2";

    // What a checkpoint keeps beside the weights and the optimizer's state: the steps finished, the early-stopping state
    // (null best loss: none yet) and each dropout layer's draws, in the model's order.
    private sealed record TrainState(long Step, double? BestLoss, int BestEpoch, int SinceBest, float[][]? BestWeights, long[] Draws);

    // The dropout layers of `module`, depth first in the order its children are listed (the same in every copy of a model).
    private static IEnumerable<Layers.Dropout> Dropouts(Module module)
    {
        if (module is Layers.Dropout dropout)
        {
            yield return dropout;
        }

        foreach (var child in module.Children())
        {
            foreach (var inner in Dropouts(child))
            {
                yield return inner;
            }
        }
    }

    // One process's step over `batch`, in `parts` (more after the step runs out of memory, as `policy` says): the gradients
    // of the parts, each loss weighted by its share of the samples, add up to the step's; the loss and metrics go into
    // `sums` once every part has run. The step's loss when `readLoss` (it waits for the device), else NaN.
    private double TrainStep(Batch batch, Tensor sums, ref int parts, IOutOfMemoryPolicy policy, bool readLoss)
    {
        for (int attempt = 1; ; attempt++)
        {
            int cut = Math.Clamp(parts, 1, batch.Size);
            try
            {
                using var scope = new TensorScope();                        // a failed attempt's tensors go with it
                Optimizer.ZeroGrad();
                if (cut == 1)
                {
                    var predictions = Model.Forward(batch.Features);
                    var loss = Loss.Compute(predictions, batch.Targets);
                    loss.Backward();
                    Accumulate(sums, loss, predictions, batch.Targets, batch.Size);
                    return readLoss ? loss.Item() : double.NaN;
                }

                var pieces = new (Tensor Loss, Tensor Predictions, Tensor Targets, int Size)[cut];
                for (int k = 0, at = 0; k < cut; k++)
                {
                    int size = batch.Size / cut + (k < batch.Size % cut ? 1 : 0);
                    var targets = batch.Targets.Narrow(0, at, size);
                    var predictions = Model.Forward(batch.Features.Narrow(0, at, size));
                    var loss = Loss.Compute(predictions, targets);
                    (loss * ((float)size / batch.Size)).Backward();          // the part's share of the step's mean
                    pieces[k] = (loss, predictions, targets, size);
                    at += size;
                }

                double total = 0;
                foreach (var (loss, predictions, targets, size) in pieces)
                {
                    Accumulate(sums, loss, predictions, targets, size);
                    total += readLoss ? loss.Item() * size / batch.Size : 0;
                }

                return readLoss ? total : double.NaN;
            }
            catch (Exception error) when (OutOfMemoryPolicies.IsAllocationFailure(error))
            {
                int next = policy.NextParts(new OutOfMemoryFailure(error, batch.Size, cut, attempt, nameof(Trainer)));
                if (next <= cut)
                {
                    throw;                                                  // the policy gives up: the failure as it was
                }

                parts = next;
                Optimizer.ZeroGrad();
                OutOfMemoryPolicies.Report(new OutOfMemoryRecovered(nameof(Trainer), policy.Name, $"{error.GetType().Name}: {error.Message.Split(':')[0]}", batch.Size, next, attempt,
                    Device.ToString(), string.Create(CultureInfo.InvariantCulture,
                        $"the step runs again in {next} parts of about {(batch.Size + next - 1) / next} samples, their gradients added up, and so do the steps after it (Trainer.OutOfMemoryPolicy, {OutOfMemoryPolicies.EnvironmentVariable})")));
            }
        }
    }

    // A checkpoint of the steps finished before `step` in `root`/checkpoint-STEP: the weights, the optimizer's state (a
    // sharded run's joined), `state`; written by rank 0 (every rank of a cluster takes part in the gather, and waits for it)
    // under another name, then moved into place. `keep`: the newest checkpoints kept in `root`, null to remove none.
    private void WriteState(string root, long step, IGradientSync? sync, TrainState state, int? keep)
    {
        string folder = Path.Combine(root, $"checkpoint-{step}");
        var sharded = sync as IShardedGradientSync;
        using (sharded?.Gather())
        {
            var saved = sharded?.SaveOptimizerState() ?? (Optimizer as IStatefulOptimizer)?.SaveState();   // a stateless optimizer keeps none
            if ((sync?.Rank ?? 0) == 0)
            {
                string partial = folder + ".partial";
                if (Directory.Exists(partial))
                {
                    Directory.Delete(partial, recursive: true);
                }

                Directory.CreateDirectory(partial);
                Model.Save(Path.Combine(partial, StopWeightsFile));
                if (saved is not null)
                {
                    Models.SafeTensorsWriter.Write(Path.Combine(partial, StopOptimizerFile), saved.Select(e => (e.Key, e.Value.Shape, e.Value.Values)), Models.SafeTensorType.F32,
                        new Dictionary<string, string> { ["format"] = "idrak-optimizer", ["optimizer"] = Optimizer.GetType().Name });
                }

                if (state.BestWeights is { } best)
                {
                    Models.SafeTensorsWriter.Write(Path.Combine(partial, BestWeightsFile), best.Select((values, i) => (i.ToString(CultureInfo.InvariantCulture), (int[])[values.Length], values)),
                        Models.SafeTensorType.F32, new Dictionary<string, string> { ["format"] = "idrak-best-weights" });
                }

                var json = new System.Text.Json.Nodes.JsonObject
                {
                    ["format"] = StateFormat, ["step"] = step, ["best_epoch"] = state.BestEpoch, ["since_best"] = state.SinceBest,
                    ["dropout_draws"] = new System.Text.Json.Nodes.JsonArray([.. state.Draws.Select(d => (System.Text.Json.Nodes.JsonNode?)d)]),
                };
                if (state.BestLoss is { } bestLoss)
                {
                    json["best_loss"] = bestLoss;
                }

                File.WriteAllText(Path.Combine(partial, StopStateFile), json.ToJsonString() + "\n");
                if (Directory.Exists(folder))
                {
                    Directory.Delete(folder, recursive: true);
                }

                Directory.Move(partial, folder);
                if (keep is { } newest)
                {
                    Prune(root, newest);
                }
            }
        }

        sync?.Barrier();
    }

    // Removes all but the `keep` newest checkpoint-STEP folders of `root` (by step).
    private static void Prune(string root, int keep)
    {
        var steps = new List<(long Step, string Folder)>();
        foreach (string folder in Directory.EnumerateDirectories(root, "checkpoint-*"))
        {
            if (long.TryParse(Path.GetFileName(folder).AsSpan("checkpoint-".Length), NumberStyles.None, CultureInfo.InvariantCulture, out long at))
            {
                steps.Add((at, folder));
            }
        }

        foreach (var (_, folder) in steps.OrderByDescending(s => s.Step).Skip(keep))
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A checkpoint into the model and the optimizer (a sharded run keeps its share), each dropout layer moved on to its
    // place; the steps it finished and the early-stopping state. A weights-only checkpoint gives its weights and step 0.
    private TrainState ReadStop(string from, IGradientSync? sync)
    {
        string? weightsOnly = File.Exists(from) && from.EndsWith(".ikw", StringComparison.OrdinalIgnoreCase) ? from
            : File.Exists(Path.Combine(from, StopStateFile)) ? null
            : new[] { StopWeightsFile, "last.ikw" }.Select(f => Path.Combine(from, f)).FirstOrDefault(File.Exists);
        if (weightsOnly is not null)
        {
            Model.Load(weightsOnly);                                        // an older checkpoint: weights alone, from the first step
            return new TrainState(0, null, 0, 0, null, []);
        }

        string statePath = Path.Combine(from, StopStateFile);
        if (!File.Exists(statePath))
        {
            throw new FileNotFoundException($"{from} holds no checkpoint ({StopStateFile}, or weights: {StopWeightsFile}, last.ikw); give a checkpoint-STEP folder a run wrote "
                + "(Trainer.CheckpointFolder, Trainer.StopFolder), a Checkpoint callback's folder or an .ikw file.", statePath);
        }

        var json = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(statePath))!;
        long step = (long)json["step"]!;
        Model.Load(Path.Combine(from, StopWeightsFile));
        string optimizerPath = Path.Combine(from, StopOptimizerFile);
        if (File.Exists(optimizerPath))
        {
            using var reader = Models.SafeTensorsReader.Open(optimizerPath);
            Abstraction.Formats.ITensorStore store = reader;
            var saved = store.Names.ToDictionary(n => n, n => new OptimizerStateValue(store.ShapeOf(n), store.Read(n)), StringComparer.Ordinal);
            if ((sync as IShardedGradientSync)?.LoadOptimizerState(saved) != true)
            {
                Optimizer.RequireState().LoadState(saved);
            }
        }

        // Each dropout layer on from where the checkpointed run's was (a first-format checkpoint, a stop's, has no draws).
        var draws = json["dropout_draws"] is System.Text.Json.Nodes.JsonArray array ? array.Select(d => (long)d!).ToArray() : [];
        var dropouts = Dropouts(Model).ToList();
        if (draws.Length > 0 && draws.Length != dropouts.Count)
        {
            throw new InvalidDataException($"{from} was written for a model with {draws.Length} dropout layers; this one has {dropouts.Count}: resume the run with its own model.");
        }

        for (int i = 0; i < draws.Length; i++)
        {
            dropouts[i].Advance(Math.Max(0, draws[i] - dropouts[i].Draws));
        }

        float[][]? best = null;
        string bestPath = Path.Combine(from, BestWeightsFile);
        if (File.Exists(bestPath))
        {
            using var reader = Models.SafeTensorsReader.Open(bestPath);
            Abstraction.Formats.ITensorStore store = reader;
            best = [.. Enumerable.Range(0, store.Names.Count()).Select(i => store.Read(i.ToString(CultureInfo.InvariantCulture)))];
        }

        return new TrainState(step, json["best_loss"] is { } loss ? (double)loss : null, (int?)json["best_epoch"] ?? 0, (int?)json["since_best"] ?? 0, best, draws);
    }

    /// <summary>
    /// Runs <see cref="Fit"/> on a thread-pool thread, so UI and server threads stay free. <paramref name="progress"/>
    /// receives every epoch summary (on the captured synchronization context, as <see cref="Progress{T}"/> does).
    /// </summary>
    public Task<TrainingHistory> FitAsync(IBatchSource train, int epochs, IBatchSource? validation = null,
        IProgress<EpochCompleted>? progress = null, CancellationToken cancellationToken = default)
    {
        return Task.Run(() =>
        {
            _epochCallback = progress is null ? null : progress.Report;
            try
            {
                return Fit(train, epochs, validation, cancellationToken);
            }
            finally
            {
                _epochCallback = null;
            }
        }, CancellationToken.None);
    }

    /// <summary>
    /// Trains on a thread-pool thread and yields every epoch summary as it completes. Leaving the <c>await foreach</c>
    /// early (break, exception) stops training before the next epoch and waits for it to end.
    /// </summary>
    public async IAsyncEnumerable<EpochCompleted> TrainAsync(IBatchSource train, int epochs, IBatchSource? validation = null,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var channel = System.Threading.Channels.Channel.CreateUnbounded<EpochCompleted>(
            new System.Threading.Channels.UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        var training = Task.Run(() =>
        {
            _epochCallback = e => channel.Writer.TryWrite(e);
            try
            {
                Fit(train, epochs, validation, stop.Token);
                channel.Writer.TryComplete();
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
            {
                channel.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                channel.Writer.TryComplete(ex);
            }
            finally
            {
                _epochCallback = null;
            }
        }, CancellationToken.None);

        try
        {
            await foreach (var epoch in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return epoch;
            }
        }
        finally
        {
            stop.Cancel();
            await training.ConfigureAwait(false);
        }
    }

    /// <summary>Disposes the optimizer when this trainer created it (the factory constructor); otherwise does nothing.</summary>
    public void Dispose()
    {
        if (_ownsOptimizer)
        {
            Optimizer.Dispose();
        }
    }

    /// <summary>Computes the loss and metrics on <paramref name="data"/> in evaluation mode.</summary>
    public EvaluationResult Evaluate(IBatchSource data)
    {
        var (totals, samples) = Sums(data, data);
        var (lossValue, metrics) = Read(totals, samples);
        return new EvaluationResult(lossValue, metrics, samples);
    }

    // Validation in data-parallel training: each rank its share of the batches, the sums over every rank's.
    private EvaluationResult EvaluateAcross(IBatchSource data, IGradientSync sync)
    {
        var (totals, samples) = Sums(data, Shard(data, sync));
        float[] all = [.. totals, samples];
        sync.Sum(all);
        var (lossValue, metrics) = Read(all[..^1], (int)all[^1]);
        return new EvaluationResult(lossValue, metrics, (int)all[^1]);
    }

    // The batch-size-weighted sums of the loss and metrics over `batches` (of `data`), and the samples.
    private (float[] Totals, int Samples) Sums(IBatchSource data, IEnumerable<Batch> batches)
    {
        bool wasTraining = Model.IsTraining;
        Model.Eval();
        try
        {
            using var sums = Tensor.Zeros([1 + Metrics.Count], (data as IShardableBatchSource)?.Device ?? Device);
            int samples = 0;
            using (Autograd.NoGrad())
            {
                foreach (var batch in batches)
                {
                    using var _ = batch;
                    using var scope = new TensorScope();
                    var predictions = Model.Forward(batch.Features);
                    Accumulate(sums, Loss.Compute(predictions, batch.Targets), predictions, batch.Targets, batch.Size);
                    samples += batch.Size;
                }
            }

            return (sums.ToArray(), samples);
        }
        finally
        {
            Model.Train(wasTraining);
        }
    }

    // A rank's share of a batch source: a shardable source's samples by position, any other source's batches by position.
    private static IEnumerable<Batch> Shard(IBatchSource source, IGradientSync sync) =>
        source is IShardableBatchSource shardable ? shardable.Shard(sync.Rank, sync.WorldSize) : ByBatch(source, sync.Rank, sync.WorldSize);

    private static IEnumerable<Batch> ByBatch(IBatchSource source, int rank, int world)
    {
        int position = 0;
        foreach (var batch in source)
        {
            if (position++ % world == rank)
            {
                yield return batch;
            }
            else
            {
                batch.Dispose();                                            // another rank's
            }
        }
    }

    /// <summary>Predicts every sample of <paramref name="data"/>, batch by batch; returns [Count, outputs] (each sample's output flattened).</summary>
    public float[,] Predict(ISampleSource data, int batchSize = 1024)
    {
        var device = Device;
        float[,]? result = null;
        foreach (var batch in new DataLoader(data, batchSize, device: device))
        {
            using var _ = batch;
            using var output = Model.Predict(batch.Features);
            var values = output.ToArray();
            int outputs = output.Size / batch.Size;
            result ??= new float[data.Count, outputs];
            int row0 = batch.Index * batchSize;
            int count = batch.Size * outputs;
            if (count > 0 && outputs == result.GetLength(1) && row0 + batch.Size <= result.GetLength(0))
            {
                // The batch's rows, in order: one copy into the result's row-major memory (the rows checked to lie inside it).
                values.AsSpan(0, count).CopyTo(System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref result[row0, 0], count));
            }
            else
            {
                for (int r = 0; r < batch.Size; r++)
                {
                    for (int c = 0; c < outputs; c++)
                    {
                        result[row0 + r, c] = values[r * outputs + c];
                    }
                }
            }
        }

        return result ?? new float[0, 0];
    }

    /// <summary>Adds batch-size-weighted loss and metric means into the device-side running sums.</summary>
    private void Accumulate(Tensor sums, Tensor batchLoss, Tensor predictions, Tensor targets, int batchSize)
    {
        var backend = sums.Backend;
        backend.AxpyAt(batchLoss.Storage, sums.Storage, 0, batchSize);
        if (Metrics.Count == 0)
        {
            return;
        }

        using (Autograd.NoGrad())
        {
            for (int i = 0; i < Metrics.Count; i++)
            {
                using var value = Metrics[i].BatchMean(predictions, targets);
                backend.AxpyAt(value.Storage, sums.Storage, i + 1, batchSize);
            }
        }
    }

    private (double Loss, Dictionary<string, double> Metrics) Read(float[] values, int samples)
    {
        double n = Math.Max(samples, 1);
        var metrics = new Dictionary<string, double>(Metrics.Count);
        for (int i = 0; i < Metrics.Count; i++)
        {
            double mean = values[i + 1] / n;
            metrics[Metrics[i].Name] = Metrics[i].Finish(mean);
        }

        return (values[0] / n, metrics);
    }
}

/// <summary>Standard regression scores computed from predictions and true values.</summary>
/// <param name="MeanAbsoluteError">Mean |prediction - actual|.</param>
/// <param name="RootMeanSquaredError">sqrt(mean((prediction - actual)²)).</param>
/// <param name="MeanAbsolutePercentageError">Mean |prediction - actual| / |actual|, as a fraction (0.05 = 5%).</param>
/// <param name="RSquared">Coefficient of determination: 1 is perfect, 0 is no better than predicting the mean.</param>
public readonly record struct RegressionReport(double MeanAbsoluteError, double RootMeanSquaredError, double MeanAbsolutePercentageError, double RSquared)
{
    /// <summary>Compares predictions with actual values (same length, any column layout).</summary>
    public static RegressionReport Compute(ReadOnlySpan<float> predicted, ReadOnlySpan<float> actual)
    {
        if (predicted.Length != actual.Length || actual.Length == 0)
        {
            throw new ArgumentException("predicted and actual must be non-empty and the same length.");
        }

        double mean = 0;
        foreach (float a in actual)
        {
            mean += a;
        }

        mean /= actual.Length;
        double abs = 0, sq = 0, pct = 0, total = 0;
        int pctCount = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double error = predicted[i] - actual[i];
            abs += Math.Abs(error);
            sq += error * error;
            total += (actual[i] - mean) * (actual[i] - mean);
            if (actual[i] != 0)
            {
                pct += Math.Abs(error / actual[i]);
                pctCount++;
            }
        }

        return new RegressionReport(abs / actual.Length, Math.Sqrt(sq / actual.Length), pctCount > 0 ? pct / pctCount : double.NaN,
            total > 0 ? 1 - sq / total : double.NaN);
    }
}
