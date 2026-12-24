// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Text.Json.Nodes;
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
public sealed class Sequential : Module, IEnumerable<Module>, ICachedModule, Idrak.Onnx.Abstractions.IOnnxExportable, Idrak.Layers.Abstractions.IDescribedLayer
{
    /// <inheritdoc />
    System.Text.Json.Nodes.JsonObject Idrak.Layers.Abstractions.IDescribedLayer.Describe() => LayerDescriptions.DescribeSequential(this);

    /// <inheritdoc />
    Idrak.Onnx.Abstractions.OnnxValue Idrak.Onnx.Abstractions.IOnnxExportable.ExportOnnx(Idrak.Onnx.Abstractions.OnnxGraph graph, Idrak.Onnx.Abstractions.OnnxValue input,
        IReadOnlyList<int> outputShape) => Idrak.Onnx.OnnxLayerExports.Sequential(graph, this, input);

    private readonly List<Module> _modules = [];

    /// <summary>Creates an empty container; add layers with <see cref="Add"/> or a collection initializer.</summary>
    public Sequential()
    {
    }

    /// <summary>Creates a container from the given layers.</summary>
    public Sequential(params IEnumerable<Module> modules) => _modules.AddRange(modules);

    /// <summary>The number of layers.</summary>
    public int Count => _modules.Count;

    /// <summary>
    /// The description of the network <see cref="NetworkBuilder.Build"/> made this from (its <see cref="NetworkBuilder.ToJson"/>,
    /// held by the network itself; read with <see cref="Network.ArchitectureOf"/>), or null for a network built another way.
    /// </summary>
    internal JsonObject? Architecture { get; init; }

    /// <summary>The layer at <paramref name="index"/>.</summary>
    public Module this[int index] => _modules[index];

    /// <summary>Appends a layer.</summary>
    public void Add(Module module) => _modules.Add(module ?? throw new ArgumentNullException(nameof(module)));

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

    // A layer whose input is put in place of what the layer before gave (images put into a prompt's embeddings, inside the
    // layer's scope): At the layer, Substitute the replacement. No normalization is handed into it (it would be the old
    // input's).
    internal readonly record struct Substituted(int At, Func<Tensor, Tensor> Substitute);

    // Layer i over x with the normalization the layer before computed ahead for it (or null: the runner's, disposed of by
    // it after the layer).
    private delegate HandedRun LayerStep(int i, Tensor x, HandedNorm? handed);

    // Whether layer i may compute layer i + 1's normalization ahead for it (both take hand-offs, no input put in place of
    // layer i + 1's, i + 1 among the layers run, not `last` (a layer whose output the runner narrows)).
    private bool HandsOn(int i, int layers, Substituted? before, int last = -1) =>
        i + 1 < layers && i != last && _modules[i] is IHandingLayer && _modules[i + 1] is IHandingLayer && before?.At != i + 1;

    /// <summary>The variable that turns the last layer's last-position run off (<see cref="LastLayerLastRow"/>): "IDRAK_PROMPT_LAST_ROW".</summary>
    internal const string LastRowVariable = "IDRAK_PROMPT_LAST_ROW";

    /// <summary>
    /// Whether a step whose context reads the last position only (DecodingContext.LastPositionOnly: a prompt's pass for the
    /// next token) runs its last cached layer's work after attention on that position alone (a decoder block: the output
    /// projection, the residual and the feed-forward block; its keys and values still written for every position): true
    /// unless IDRAK_PROMPT_LAST_ROW is 0, false, off or no (every position, then narrowed, as before). Tests set it.
    /// </summary>
    internal static bool LastLayerLastRow { get; set; } =
        Environment.GetEnvironmentVariable(LastRowVariable) is not { } setting || !(setting.Equals("0", StringComparison.Ordinal) || setting.Equals("false", StringComparison.OrdinalIgnoreCase)
                                                                                 || setting.Equals("off", StringComparison.OrdinalIgnoreCase) || setting.Equals("no", StringComparison.OrdinalIgnoreCase));

    // Layer i as the runner calls it: a hand-off taking layer with the normalization handed to it, any other layer as it is.
    // `lastRow`: only its last position's output is read (IHandingLayer.Run's).
    private HandedRun LayerRun(int i, Tensor x, HandedNorm? handed, bool handOn, DecodingContext? context, bool lastRow = false)
    {
        var module = _modules[i];
        if (module is IHandingLayer handing)
        {
            return handing.Run(x, handed, handOn, context, lastRow);
        }

        return new HandedRun(context is not null && module is ICachedModule cached ? cached.ForwardCached(x, context) : module.Forward(x), null);
    }

    internal Tensor Run(Tensor input, int layers, Substituted? before)
    {
        // Inference (nothing recorded, no per-layer telemetry, no graph being recorded: the folded weights are freed as soon
        // as the convolution is queued): a convolution and the batch norm (evaluation mode) and activation after it run as
        // one convolution (Conv2d.ForwardFused).
        if (before is null && Checkpointing.Inference && !ComputeGraph.IsCapturing && !Telemetry.IsEnabled(TelemetryLevel.Layers)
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

            return RunFreeing(input, steps.Length, (s, x, _) => new HandedRun(Step(s, x), null));
        }

        HandedRun Layer(int i, Tensor x, HandedNorm? handed)
        {
            if (before is { } put && put.At == i)
            {
                x = put.Substitute(x);
            }

            return LayerRun(i, x, handed, HandsOn(i, layers, before), null);
        }

        return Autograd.IsEnabled || ComputeGraph.IsCapturing ? RunLayers(input, layers, Layer) : RunFreeing(input, layers, Layer);
    }

    // The layers one after another, each layer's hand-off to the next passed as an argument; the digits handed given back
    // after the layer that takes them (the normalization stays: a recorded backward or graph may read it).
    private static Tensor RunLayers(Tensor input, int layers, LayerStep layer)
    {
        var x = input;
        HandedNorm? handed = null;
        for (int i = 0; i < layers; i++)
        {
            var run = layer(i, x, handed);
            handed?.Digits?.Dispose();
            (x, handed) = (run.Output, run.Next);
        }

        handed?.Digits?.Dispose();
        return x;
    }

    private static Tensor RunFreeing(Tensor input, int layers, LayerStep layer)
    {
        var x = input;

        // Without autograd, nothing needs a layer's intermediate results once the next layer has its input: each layer
        // runs in a scope of its own that frees them, and the previous layer's output goes as soon as it is used. A pass
        // then holds one layer's worth of memory, not the whole network's until the caller's scope ends. (Not while a
        // graph is being recorded: its work keeps using those buffers.)
        // A normalization of a layer's output computed ahead with it (HandedNorm) is kept for the next layer too, passed to
        // it as an argument, and freed once that layer has run (with its digits), or owned as that layer's output when the
        // layer is the norm and takes it as its output (HandedRun.Took); freed with the layer's scope, the norm would
        // compute it again.
        bool ownsX = false;
        HandedNorm? handed = null;
        bool ownsHanded = false;
        for (int i = 0; i < layers; i++)
        {
            HandedRun run;
            bool created, ownsNext = false;
            using (var scope = new TensorScope())
            {
                run = layer(i, x, handed);
                created = scope.Owns(run.Output);
                scope.Keep(run.Output);
                if (run.Next is { } computed && scope.Owns(computed.Normalized))
                {
                    scope.Keep(computed.Normalized);
                    ownsNext = true;
                }
            }

            if (handed is { } taken)
            {
                taken.Digits?.Dispose();
                if (run.Took)
                {
                    created = ownsHanded;                               // the norm took it as its output: owned as the output now
                }
                else if (ownsHanded)
                {
                    taken.Normalized.Dispose();
                }
            }

            (handed, ownsHanded) = (run.Next, ownsNext);
            if (!ReferenceEquals(run.Output, x))
            {
                if (ownsX)
                {
                    x.Dispose();
                }

                ownsX = created;
                x = run.Output;
            }
        }

        if (handed is { } left)
        {
            left.Digits?.Dispose();
            if (ownsHanded)
            {
                left.Normalized.Dispose();
            }
        }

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

    // `atLayer`: called with each layer's index before it runs (a profile's layer boundaries; it changes nothing).
    internal Tensor ForwardCached(Tensor input, DecodingContext context, int layers, Substituted? before, Action<int>? atLayer = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(layers);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(layers, _modules.Count);
        int steps = input.Shape[1];
        using var step = context.OpenStep(steps);
        bool outermost = step.Opened;

        // With LastPositionOnly, the layers after the last cached one see only the last position.
        int lastCached = outermost && context.LastPositionOnly && steps > 1 ? _modules.FindLastIndex(m => m is ICachedModule) : -1;
        HandedRun Layer(int i, Tensor x, HandedNorm? handed)
        {
            atLayer?.Invoke(i);
            if (!ComputeGraph.IsCapturing)
            {
                context.Cancellation.ThrowIfCancellationRequested();          // a long prefill stops at the next layer
            }
            if (before is { } put && put.At == i)
            {
                x = put.Substitute(x);
            }

            // (the last cached layer's output narrowed to its last position: it hands nothing on, the next norm runs on that row; a
            // decoder block runs its work after attention on that row alone, its keys and values written for every position)
            var run = LayerRun(i, x, handed, HandsOn(i, layers, before, lastCached), context, lastRow: i == lastCached && LastLayerLastRow);
            return i == lastCached && run.Output.Rank == 3 && run.Output.Shape[1] > 1 ? run with { Output = run.Output.Narrow(1, run.Output.Shape[1] - 1, 1) } : run;
        }

        // A pass stopped part-way (cancelled) leaves the step uncompleted: disposing its scope withdraws it.
        var x = Autograd.IsEnabled || ComputeGraph.IsCapturing ? RunLayers(input, layers, Layer) : RunFreeing(input, layers, Layer);
        step.Complete();
        return x;
    }

    /// <inheritdoc />
    public IEnumerator<Module> GetEnumerator() => _modules.GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    /// <inheritdoc />
    public override string ToString() => $"Sequential({_modules.Count} layers)";
}
