// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Runs modules one after another, feeding each output into the next.
/// Supports collection-initializer syntax:
/// <code>
/// var model = new Sequential
/// {
///     new Linear(2, 8),
///     new Tanh(),
///     new Linear(8, 1),
///     new Sigmoid(),
/// };
/// </code>
/// </summary>
public sealed class Sequential : Module, IEnumerable<Module>, ICachedModule
{
    private readonly List<Module> _modules = [];

    /// <summary>Creates an empty container; add layers with <see cref="Add"/> or a collection initializer.</summary>
    public Sequential()
    {
    }

    /// <summary>Creates a container from the given layers.</summary>
    public Sequential(params IEnumerable<Module> modules)
    {
        _modules.AddRange(modules);
        StreamsWeights |= _modules.Exists(m => m.StreamsWeights);          // layers of a streaming model stream in a container of their own too
    }

    /// <summary>The number of layers.</summary>
    public int Count => _modules.Count;

    /// <summary>The layer at <paramref name="index"/>.</summary>
    public Module this[int index] => _modules[index];

    /// <summary>
    /// The arithmetic of the matrix products its passes run, unless the caller chose one (a
    /// <see cref="MixedPrecision"/> scope, or <see cref="MixedPrecision.Chosen"/>): a loaded model's is the precision of
    /// the element type its run computes in (<c>PretrainedModel.ElementType</c>, <see cref="MixedPrecision.For"/>), so a
    /// device that computes bfloat16 natively multiplies in it with float32 sums. Null (the default): the caller's.
    /// </summary>
    public MatMulPrecision? Precision { get; set; }

    /// <summary>Appends a layer.</summary>
    public void Add(Module module)
    {
        _modules.Add(module ?? throw new ArgumentNullException(nameof(module)));
        StreamsWeights |= module.StreamsWeights;
    }

    // Puts `module` where `stand` stands (a lazy layer replaced by the layer it built, DecoderLayers); false when it is not here.
    internal bool Replace(Module stand, Module module)
    {
        int index = _modules.IndexOf(stand);
        if (index < 0)
        {
            return false;
        }

        _modules[index] = module;
        return true;
    }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Run(input, _modules.Count);

    /// <summary>
    /// Runs only the first <paramref name="layers"/> layers (for example everything but the output layer, to get the
    /// hidden states), as <see cref="Module.Forward"/> runs them all.
    /// </summary>
    public Tensor ForwardFirst(Tensor input, int layers)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentOutOfRangeException.ThrowIfNegative(layers);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(layers, _modules.Count);
        return Run(input, layers);
    }

    private Tensor Run(Tensor input, int layers) => Run(input, layers, null);

    // before(i, x): what layer i reads instead of x (images put into a prompt's embeddings), inside the layer's scope.
    internal Tensor Run(Tensor input, int layers, Func<int, Tensor, Tensor>? before)
    {
        using var streaming = TensorOffloading.StreamFor(this);
        using var precision = MixedPrecision.Prefer(Precision);            // the run's element type, unless the caller chose

        // Inference (nothing recorded, no per-layer telemetry, no graph being recorded: the folded weights are freed as soon
        // as the convolution is queued): a convolution and the batch norm (evaluation mode) and activation after it run as
        // one convolution (Conv2d.ForwardFused).
        if (before is null && !Autograd.IsEnabled && !ComputeGraph.IsCapturing && !Telemetry.IsEnabled(TelemetryLevel.Layers)
            && Conv2d.FusedSteps(_modules, layers) is { } steps)
        {
            Tensor Step(int s, Tensor x)
            {
                var (first, count) = steps[s];
                if (count == 1)
                {
                    return _modules[first].Forward(x);
                }

                var norm = _modules[first + 1] as BatchNorm;
                var activation = Conv2d.FusedActivation(_modules[first + count - 1]) ?? ConvActivation.None;
                return ((Conv2d)_modules[first]).ForwardFused(x, norm, activation);
            }

            return RunFreeing(input, steps.Length, Step);
        }

        Tensor Layer(int i, Tensor x) => _modules[i].Forward(before is null ? x : before(i, x));
        return Autograd.IsEnabled || ComputeGraph.IsCapturing ? RunLayers(input, layers, Layer) : RunFreeing(input, layers, Layer);
    }

    internal static Tensor RunLayers(Tensor input, int layers, Func<int, Tensor, Tensor> layer)
    {
        var x = input;
        for (int i = 0; i < layers; i++)
        {
            x = layer(i, x);
        }

        return x;
    }

    internal static Tensor RunFreeing(Tensor input, int layers, Func<int, Tensor, Tensor> layer)
    {
        var x = input;

        // Without autograd, nothing needs a layer's intermediate results once the next layer has its input: each layer
        // runs in a scope of its own that frees them, and the previous layer's output goes as soon as it is used. A pass
        // then holds one layer's worth of memory, not the whole network's until the caller's scope ends. (Not while a
        // graph is being recorded: its work keeps using those buffers.)
        // A normalization of a layer's output computed ahead with it (see RMSNorm.HandOff) is kept for the next layer
        // too, and freed once that layer has run (or passed on when the layer is the norm itself and returns it); freed
        // with the layer's scope, the norm would compute it again.
        bool ownsX = false;
        Tensor? handed = null;
        for (int i = 0; i < layers; i++)
        {
            Tensor next;
            Tensor? nextHanded;
            bool created;
            using (var scope = new TensorScope())
            {
                next = layer(i, x);
                created = scope.Owns(next);
                scope.Keep(next);
                nextHanded = RMSNorm.HandedOff(next);
                nextHanded = nextHanded is not null && !ReferenceEquals(nextHanded, next) && scope.Owns(nextHanded) ? scope.Keep(nextHanded) : null;
            }

            if (handed is not null)
            {
                if (ReferenceEquals(handed, next))
                {
                    created = true;                                     // the norm returned it: owned as the output now
                }
                else
                {
                    handed.Dispose();
                }
            }

            handed = nextHanded;
            if (!ReferenceEquals(next, x))
            {
                if (ownsX)
                {
                    x.Dispose();
                }

                ownsX = created;
                x = next;
            }
        }

        handed?.Dispose();
        return x;
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _modules;

    /// <summary>
    /// Incremental forward pass: layers implementing <see cref="ICachedModule"/> use their cached path, others run
    /// normally on the new positions only. Runs in a step of the context (<see cref="DecodingContext.OpenStep"/>), which it
    /// opens and counts when called at the top level.
    /// </summary>
    public Tensor ForwardCached(Tensor input, DecodingContext context) => ForwardCached(input, context, _modules.Count);

    /// <summary>
    /// <see cref="ForwardCached(Tensor, DecodingContext)"/> through the first <paramref name="layers"/> modules only (for
    /// example all but the output head, to read hidden states rather than logits).
    /// </summary>
    public Tensor ForwardCached(Tensor input, DecodingContext context, int layers) => ForwardCached(input, context, layers, null);

    internal Tensor ForwardCached(Tensor input, DecodingContext context, int layers, Func<int, Tensor, Tensor>? before)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(layers);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(layers, _modules.Count);
        if (ModelShare.Of(this) is { } share)
        {
            share.Hold(context);                                            // the context's caches move with the model's weights
            if (!share.IsEntered && !context.InStep)
            {
                return ForwardIn(share, input, context, layers, before);
            }
        }

        int steps = input.Shape[1];
        using var streaming = TensorOffloading.StreamFor(this);
        using var precision = MixedPrecision.Prefer(Precision);            // the run's element type, unless the caller chose
        using var step = context.OpenStep(steps);
        bool outermost = step.Opened;

        // With LastPositionOnly, the layers after the last cached one see only the last position.
        int lastCached = outermost && context.LastPositionOnly && steps > 1 ? _modules.FindLastIndex(m => m is ICachedModule) : -1;
        Tensor Layer(int i, Tensor x)
        {
            if (!ComputeGraph.IsCapturing)
            {
                context.Cancellation.ThrowIfCancellationRequested();          // a long prefill stops at the next layer
            }
            var module = _modules[i];
            if (before is not null)
            {
                x = before(i, x);
            }

            x = module is ICachedModule cached ? cached.ForwardCached(x, context) : module.Forward(x);
            return i == lastCached && x.Rank == 3 ? x.Narrow(1, x.Shape[1] - 1, 1) : x;
        }

        // A pass stopped part-way (cancelled) leaves the step uncompleted: disposing its scope withdraws it.
        var x = Autograd.IsEnabled || ComputeGraph.IsCapturing ? RunLayers(input, layers, Layer) : RunFreeing(input, layers, Layer);
        step.Complete();
        return x;
    }

    // The pass as a run of its own on a shared device (apart: the closure is made only here, not at every step's call).
    private Tensor ForwardIn(ModelShare share, Tensor input, DecodingContext context, int layers, Func<int, Tensor, Tensor>? before) =>
        share.Run(() => ForwardCached(input, context, layers, before), trains: IsTraining);

    /// <inheritdoc />
    public IEnumerator<Module> GetEnumerator() => _modules.GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    /// <inheritdoc />
    public override string ToString() => $"Sequential({_modules.Count} layers)";
}
