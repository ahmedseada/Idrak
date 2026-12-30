// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Training;

/// <summary>
/// What updates parameters from their gradients: the tensors it updates, its rate and its step. Trainers, schedules and
/// gradient synchronisations work through it; <see cref="Optimizer"/> is the base the library's optimizers derive from
/// (clipping, weight decay and the state helpers). Call <see cref="ZeroGrad"/>, then <c>loss.Backward()</c>, then
/// <see cref="Step"/>.
/// </summary>
public interface IOptimizer : IDisposable
{
    /// <summary>The tensors this optimizer updates, in the order its state is saved.</summary>
    IReadOnlyList<Tensor> Parameters { get; }

    /// <summary>Step size; can be changed between steps (e.g. by a schedule).</summary>
    float LearningRate { get; set; }

    /// <summary>Resets every parameter's gradient to zero.</summary>
    void ZeroGrad();

    /// <summary>Applies one update using the current gradients.</summary>
    void Step();

    /// <summary>
    /// Clips the gradients' global norm to <paramref name="maxNorm"/> (0: no clipping) and applies one update; the
    /// gradients are not to be read after it (an optimizer may leave them zeroed for the next step).
    /// </summary>
    void ClipAndStep(float maxNorm);
}

/// <summary>
/// An optimizer that keeps state across steps (moments, a step count) and can save it for a checkpoint and restore it, so
/// a resumed run goes on where it stopped. An optimizer that keeps no state does not implement it: a checkpoint has none
/// of its to save, and a sharded run none to keep per rank.
/// </summary>
public interface IStatefulOptimizer : IOptimizer
{
    /// <summary>
    /// The optimizer's state (its moments, step count, …) by name, copied to the host, for a checkpoint that resumes
    /// training where it stopped (<see cref="LoadState"/>). Names are the optimizer's own; a parameter's state is named
    /// by its index in <see cref="IOptimizer.Parameters"/>.
    /// </summary>
    IReadOnlyDictionary<string, OptimizerStateValue> SaveState();

    /// <summary>
    /// Restores a state <see cref="SaveState"/> gave (by an optimizer of the same kind over parameters of the same shapes,
    /// in the same order).
    /// </summary>
    /// <exception cref="ArgumentException">A value's shape is not the one this optimizer holds, or a required value is missing.</exception>
    void LoadState(IReadOnlyDictionary<string, OptimizerStateValue> state);

    /// <summary>
    /// The index in <see cref="IOptimizer.Parameters"/> of the parameter a saved state entry (<see cref="SaveState"/>)
    /// belongs to, or null for an entry of the whole optimizer (its step count): a sharded run keeps
    /// each parameter's entries on the rank that owns it. By default the convention the library's optimizers follow: the
    /// parameter's index after the last dot ("m.3"), parsed from the name without making a string; an optimizer that names
    /// its entries otherwise implements its own.
    /// </summary>
    int? StateParameter(ReadOnlySpan<char> name) => Optimizer.IndexAfterLastDot(name, Parameters.Count);
}

/// <summary>
/// An optimizer whose <see cref="IOptimizer.Step"/> multiplies the gradients by <see cref="GradientScale"/> as it reads
/// them, so <see cref="Optimizer.ClipGradientNorm"/> needs no separate pass over them; the step then resets it to 1.
/// </summary>
public interface IScaledGradientStep : IOptimizer
{
    /// <summary>Factor for the gradients of the next <see cref="IOptimizer.Step"/> (1 when nothing scales them).</summary>
    float GradientScale { get; set; }
}

/// <summary>
/// An optimizer that updates each parameter where it lives and keeps every parameter's gradient buffer from step to step,
/// by construction (the library's SGD, Adam, AdamW and 8-bit AdamW): a recorded training step (its forward and backward
/// pass replayed as a graph, writing the same buffers) can let it update without checking the buffers first. An
/// optimizer that moves the update elsewhere (to the host) does not implement it.
/// </summary>
public interface IInPlaceOptimizer : IOptimizer;

/// <summary>
/// An optimizer made of others, each over its own parameters (the library's <c>GroupedOptimizer</c>): what holds for it
/// holds when it holds for every group, as whether it updates in place (<see cref="IInPlaceOptimizer"/>) for a recorded step.
/// </summary>
public interface IGroupedOptimizer : IOptimizer
{
    /// <summary>The optimizers it combines, in order.</summary>
    IReadOnlyList<IOptimizer> Groups { get; }
}

/// <summary>
/// The base of the library's optimizers (<see cref="IOptimizer"/>): the parameters, zeroing, clipping, weight decay and
/// the helpers a stateful optimizer (<see cref="IStatefulOptimizer"/>) saves and loads its state with. Call
/// <see cref="ZeroGrad"/>, then <c>loss.Backward()</c>, then <see cref="Step"/>.
/// </summary>
public abstract class Optimizer : IOptimizer
{
    private readonly IScaledGradientStep? _scaled;

    /// <summary>Creates an optimizer for the given parameters (usually <c>model.Parameters()</c>).</summary>
    protected Optimizer(IEnumerable<Tensor> parameters, float learningRate)
    {
        Parameters = [.. parameters];
        if (Parameters.Count == 0)
        {
            throw new ArgumentException("The optimizer was given no parameters.", nameof(parameters));
        }

        LearningRate = learningRate;
        _scaled = this as IScaledGradientStep;                             // read once: clipping asks at every step
    }

    /// <summary>The tensors this optimizer updates.</summary>
    public IReadOnlyList<Tensor> Parameters { get; }

    /// <summary>Step size; can be changed between steps (e.g. by a schedule).</summary>
    public float LearningRate { get; set; }

    /// <summary>Resets every parameter's gradient to zero (nothing to do right after a <see cref="ClipAndStep"/> that zeroed them).</summary>
    public void ZeroGrad()
    {
        // Between steps: with offloading on, cold data makes room for the next step, or offloaded tensors come back.
        using (TensorOffloading.StreamFor(Parameters[0].Storage))
        {
            TensorOffloading.StepBoundary(Parameters[0].Device);
        }

        if (GradientsZeroed)
        {
            GradientsZeroed = false;
            return;
        }

        foreach (var p in Parameters)
        {
            p.ZeroGrad();
        }
    }

    /// <summary>Applies one update using the current gradients.</summary>
    public abstract void Step();

    /// <summary>
    /// Clips the gradients' global norm to <paramref name="maxNorm"/> on the device (0: no clipping), applies one update,
    /// and may leave the gradients zeroed for the next step (then <see cref="ZeroGrad"/> has nothing to do): optimizers
    /// with a fused version (Adam, AdamW) do all of it in a few device passes over every parameter at once, instead of
    /// several per parameter. The gradients are not to be read after it.
    /// </summary>
    public virtual void ClipAndStep(float maxNorm)
    {
        if (maxNorm > 0f)
        {
            ClipGradientNormOnDevice(maxNorm);
        }

        Step();
    }

    /// <summary>
    /// This optimizer's saved state (<see cref="IStatefulOptimizer"/>), for a caller that needs it (a checkpoint, a resumed
    /// run); a caller that can do without asks <c>optimizer is IStatefulOptimizer</c> instead.
    /// </summary>
    /// <exception cref="NotSupportedException">The optimizer keeps no state it can save or restore.</exception>
    public IStatefulOptimizer RequireState() => this as IStatefulOptimizer
        ?? throw new NotSupportedException($"{GetType().Name} keeps no state it can save or restore (it is not an IStatefulOptimizer); a resumed run would start its moments again.");

    /// <summary>
    /// The parameter index after the last dot of a state entry's name ("m.3" is 3), parsed from the span; null when there is
    /// none or it is not below <paramref name="count"/> (the convention of <see cref="IStatefulOptimizer.StateParameter"/>).
    /// </summary>
    internal static int? IndexAfterLastDot(ReadOnlySpan<char> name, int count)
    {
        int dot = name.LastIndexOf('.');
        return dot >= 0 && int.TryParse(name[(dot + 1)..], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int index)
               && index < count
            ? index
            : null;
    }

    /// <summary>
    /// What Adam's step <paramref name="step"/> (from 1) gives the device's Adam kernels, which update
    /// p -= stepSize · m / (sqrt(v) + epsilon) on the raw moments: PyTorch's update,
    /// p -= lr · m̂ / (sqrt(v̂) + ε) with m̂ = m / (1 - β1^t) and v̂ = v / (1 - β2^t), multiplied through by sqrt(1 - β2^t), so
    /// stepSize = lr · sqrt(1 - β2^t) / (1 - β1^t) and epsilon = ε · sqrt(1 - β2^t) (the same identity bitsandbytes' 8-bit
    /// Adam uses). ε added to the raw sqrt(v) unscaled (the "epsilon hat" form) would differ from PyTorch's while 1 - β2^t
    /// is small, in the first thousands of steps.
    /// </summary>
    protected static (float StepSize, float Epsilon) AdamCorrection(float learningRate, float beta1, float beta2, float epsilon, int step)
    {
        double second = Math.Sqrt(1 - PortableMath.Pow(beta2, step));
        return ((float)(learningRate * second / (1 - PortableMath.Pow(beta1, step))), (float)(epsilon * second));
    }

    /// <summary>A state tensor's values as a saved value.</summary>
    protected static OptimizerStateValue StateOf(Tensor tensor) => new([.. tensor.Shape], tensor.ToArray());

    /// <summary>
    /// The step count as a saved value: an integer kept exactly in the state's floats as two parts, the low 24 bits and the
    /// rest, shape [2] (one float holds every integer only up to 2^24, 16.7M steps). <see cref="LoadStep"/> reads this form
    /// and the earlier one (one float, shape [1]).
    /// </summary>
    protected static OptimizerStateValue StateOf(int step)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(step);
        return new([2], [step & StepLowMask, step >> StepLowBits]);
    }

    // The step's low part: the bits one float holds exactly.
    private const int StepLowBits = 24;
    private const int StepLowMask = (1 << StepLowBits) - 1;

    /// <summary>
    /// The state tensor <paramref name="name"/> of <paramref name="state"/> loaded into <paramref name="target"/> (made by
    /// <paramref name="create"/> when null), or <paramref name="target"/> disposed and null when the state has none.
    /// </summary>
    protected static Tensor? LoadStateTensor(IReadOnlyDictionary<string, OptimizerStateValue> state, string name, Tensor? target, Func<Tensor> create)
    {
        if (!state.TryGetValue(name, out var value))
        {
            target?.Dispose();
            return null;
        }

        target ??= create();
        if (!target.Shape.SequenceEqual(value.Shape) || value.Values.Length != target.Size)
        {
            throw new ArgumentException($"The saved optimizer state '{name}' has shape [{string.Join(", ", value.Shape)}], not [{string.Join(", ", target.Shape.ToArray())}].", nameof(state));
        }

        target.Load(value.Values);
        return target;
    }

    /// <summary>
    /// The saved step count <paramref name="name"/>: the integer form <see cref="StateOf(int)"/> writes (two exact parts),
    /// or the earlier one float (a checkpoint saved before it).
    /// </summary>
    protected static int LoadStep(IReadOnlyDictionary<string, OptimizerStateValue> state, string name = "step")
    {
        if (!state.TryGetValue(name, out var value))
        {
            throw new ArgumentException($"The saved optimizer state has no '{name}'.", nameof(state));
        }

        static bool Whole(float part) => part >= 0 && part <= int.MaxValue && part == MathF.Floor(part);
        return value.Values switch
        {
            [var single] when Whole(single) => (int)single,                                         // the earlier form
            [var low, var high] when Whole(low) && low <= StepLowMask && Whole(high) && high <= int.MaxValue >> StepLowBits =>
                (int)high << StepLowBits | (int)low,
            _ => throw new ArgumentException($"The saved optimizer state '{name}' is not a step count: [{string.Join(", ", value.Values.Select(v => v.ToString(System.Globalization.CultureInfo.InvariantCulture)))}] "
                + "(one whole number, or the low 24 bits and the rest).", nameof(state)),
        };
    }

    /// <summary>Set by a <see cref="ClipAndStep"/> that zeroed the gradients: the next <see cref="ZeroGrad"/> skips its pass.</summary>
    protected bool GradientsZeroed { get; set; }

    /// <summary>Global L2 norm of all gradients (one device synchronization).</summary>
    public double GradientNorm()
    {
        var withGrad = Parameters.Where(p => p.Grad is not null).ToList();
        if (withGrad.Count == 0)
        {
            return 0;
        }

        using var total = Tensor.Zeros([1], withGrad[0].Device);
        foreach (var p in withGrad)
        {
            total.Backend.SumSquares(p.Grad!.Storage, total.Storage, p.Size);
        }

        return Math.Sqrt(total.Item());
    }

    /// <summary>
    /// Scales all gradients down so their global L2 norm is at most <paramref name="maxNorm"/> (no change when
    /// already smaller). Prevents exploding gradients, especially in recurrent networks. Returns the norm before clipping.
    /// An <see cref="IScaledGradientStep"/> scales them as its next step reads them instead of in a pass of their own.
    /// </summary>
    public double ClipGradientNorm(float maxNorm)
    {
        double norm = GradientNorm();
        if (norm > maxNorm && norm > 0)
        {
            float factor = (float)(maxNorm / norm);
            if (_scaled is not null)
            {
                _scaled.GradientScale = factor;                     // applied as the next Step reads the gradients
                return norm;
            }

            foreach (var p in Parameters)
            {
                if (p.Grad is { } g)
                {
                    g.Backend.Affine(g.Storage, g.Storage, g.Size, factor, 0f);
                }
            }
        }

        return norm;
    }

    /// <summary>
    /// <see cref="ClipGradientNorm"/> without reading the norm on the host: the norm and the clipping factor are computed
    /// on the device and the gradients scaled there (by 1 when the norm is within <paramref name="maxNorm"/>), so a training
    /// step need not wait for the device. Returns nothing: reading the norm would be that wait.
    /// </summary>
    public void ClipGradientNormOnDevice(float maxNorm)
    {
        var withGrad = Parameters.Where(p => p.Grad is not null).ToList();
        if (withGrad.Count == 0)
        {
            return;
        }

        var backend = withGrad[0].Backend;
        using var factor = Tensor.PersistentZeros([1], withGrad[0].Device);
        foreach (var p in withGrad)
        {
            backend.SumSquares(p.Grad!.Storage, factor.Storage, p.Size);
        }

        backend.ClipFactor(factor.Storage, factor.Storage, maxNorm);
        foreach (var p in withGrad)
        {
            backend.GroupScaleShift(p.Grad!.Storage, factor.Storage, null, p.Grad.Storage, p.Size, 1, p.Size, false);
        }
    }

    /// <summary>Adds L2 weight decay to the gradients: g += decay · p.</summary>
    protected void ApplyCoupledWeightDecay(float decay)
    {
        if (decay == 0f)
        {
            return;
        }

        foreach (var p in Parameters)
        {
            if (p.Grad is { } g)
            {
                p.Backend.Axpy(p.Storage, g.Storage, p.Size, decay);
            }
        }
    }

    /// <summary>
    /// Decoupled weight decay (AdamW, Lion), in place: p -= <see cref="LearningRate"/> · decay · p for every parameter
    /// with a gradient. Call it at the start of <see cref="Step"/>, before the update.
    /// </summary>
    protected void ApplyDecoupledWeightDecay(float decay)
    {
        if (decay == 0f)
        {
            return;
        }

        foreach (var p in Parameters)
        {
            if (p.Grad is not null)
            {
                p.Backend.Affine(p.Storage, p.Storage, p.Size, 1f - LearningRate * decay, 0f);
            }
        }
    }

    /// <summary>
    /// Allocates a zeroed state buffer shaped like <paramref name="parameter"/>, outside any <see cref="TensorScope"/>.
    /// It is marked as optimizer state: when offloading, the first data to move to system memory.
    /// </summary>
    protected static Tensor CreateState(Tensor parameter)
    {
        using var streaming = TensorOffloading.StreamFor(parameter.Storage);  // the state of a streaming model's weight is its own
        return CreateState(parameter.Shape, parameter.Device);
    }

    /// <summary>Allocates a zeroed optimizer-state buffer of <paramref name="shape"/> (see <see cref="CreateState(Tensor)"/>).</summary>
    protected static Tensor CreateState(ReadOnlySpan<int> shape, Device device)
    {
        var state = Tensor.PersistentZeros(shape, device);
        TensorOffloading.MarkCold(state.Storage, OffloadPriority.OptimizerState);
        return state;
    }

    /// <summary>Releases optimizer state (moment buffers).</summary>
    public virtual void Dispose() => GC.SuppressFinalize(this);
}

/// <summary>One value of an optimizer's saved state (<see cref="IStatefulOptimizer.SaveState"/>): a tensor's shape and values.</summary>
/// <param name="Shape">The tensor's shape.</param>
/// <param name="Values">Its values (packed state, such as 8-bit moments, as the float32 words that hold it).</param>
public sealed record OptimizerStateValue(int[] Shape, float[] Values);

