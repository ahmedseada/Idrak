// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Abstraction.Training;

/// <summary>
/// <see cref="Sgd"/> with its momentum held in any element type that can be read and written: "sgd/bfloat16" in
/// <see cref="OptimizerKinds"/> takes about 2 bytes of state a parameter instead of 4, "sgd/int4" about half a byte. The
/// update is <see cref="Sgd"/>'s on float32 (g += λp; v = μv + g; p -= lr·v): a parameter's momentum is widened, updated
/// and stored again a part at a time, so the float32 values in memory are bounded (<see cref="ScratchValues"/>).
/// <para>
/// The momentum is stored in rows of <see cref="RowValues"/> values divided by the row's mean magnitude, kept beside it as
/// a float32, so a narrow type holds small values as well as large ones. A type rounds each value to its nearest, so a
/// change smaller than half its step is lost: bfloat16 follows float32 closely, fewer bits less so. Parameters of fewer than
/// <see cref="MinimumSize"/> values keep float32 momentum.
/// </para>
/// </summary>
public sealed class StoredSgd : Optimizer, IStatefulOptimizer, IInPlaceOptimizer
{
    private readonly StoredMoments?[] _moments;
    private readonly Tensor?[] _velocity;                                   // the small parameters', float32

    /// <summary>Creates the optimizer.</summary>
    /// <param name="parameters">The tensors it updates.</param>
    /// <param name="stateType">What the momentum is stored in; a plain integer type in its scaled form (<see cref="ScaledTypes"/>).</param>
    /// <param name="learningRate">The step size.</param>
    /// <param name="momentum">The momentum factor μ, more than 0 (with none there is nothing to store: use <see cref="Sgd"/>).</param>
    /// <param name="weightDecay">The L2 penalty λ added to the gradients.</param>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public StoredSgd(IEnumerable<Tensor> parameters, ElementType stateType, float learningRate = 0.01f, float momentum = 0.9f, float weightDecay = 0f)
        : base(parameters, learningRate)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(momentum, 0f);
        StateType = StoredMoments.TypeFor(stateType);
        (Momentum, WeightDecay) = (momentum, weightDecay);
        _moments = new StoredMoments?[Parameters.Count];
        _velocity = new Tensor?[Parameters.Count];
    }

    /// <summary>What the momentum is stored in.</summary>
    public ElementType StateType { get; }

    /// <summary>The momentum factor μ.</summary>
    public float Momentum { get; }

    /// <summary>The L2 penalty λ added to the gradients.</summary>
    public float WeightDecay { get; }

    /// <summary>Parameters of fewer values keep float32 momentum (4096 unless set, before the first step).</summary>
    public int MinimumSize { get; init; } = 4096;

    /// <summary>The values that share one float32 scale (256 unless set, before the first step), taken up to whole blocks of the type.</summary>
    public int RowValues { get; init; } = 256;

    /// <summary>
    /// The most values of a parameter widened to float32 at once (the update holds three times as many: the momentum and,
    /// where the parameter is larger, its part and the gradient's); null (the default): a sixteenth of the device's free
    /// memory at the parameter's first step.
    /// </summary>
    public int? ScratchValues { get; init; }

    /// <summary>Bytes the optimizer state occupies (momentum and scales).</summary>
    public long StateBytes => 4L * (_moments.Sum(m => m?.Words ?? 0) + _velocity.Sum(t => (long)(t?.Size ?? 0)));

    /// <inheritdoc />
    public override void Step()
    {
        ApplyCoupledWeightDecay(WeightDecay);
        using var _ = Autograd.NoGrad();
        for (int i = 0; i < Parameters.Count; i++)
        {
            var p = Parameters[i];
            if (p.Grad is null)
            {
                continue;
            }

            if (p.Size < MinimumSize)
            {
                var v = _velocity[i] ??= CreateState(p);
                p.Backend.SgdStep(p.Storage, p.Grad.Storage, v.Storage, p.Size, LearningRate, Momentum);
                continue;
            }

            var stored = _moments[i] ??= Create(p);
            if (stored.TryUpdateRows(p, (values, gradient, velocity, _) => CpuBackend.SgdMomentumLoop.Apply(values, gradient, velocity, LearningRate, Momentum)))
            {
                continue;
            }

            stored.Update(p, (values, gradient, moments, count) =>
            {
                p.Backend.SgdStep(values, gradient, moments[0].Storage, count, LearningRate, Momentum);
                return moments;
            });
        }
    }

    private StoredMoments Create(Tensor p) => StoredMoments.Create(p, StateType, 1, RowValues, ScratchValues, shape => CreateState(shape, p.Device));

    /// <inheritdoc />
    public IReadOnlyDictionary<string, OptimizerStateValue> SaveState()
    {
        var state = new Dictionary<string, OptimizerStateValue>(StringComparer.Ordinal);
        for (int i = 0; i < Parameters.Count; i++)
        {
            if (_moments[i] is { } moments)
            {
                moments.Save(state, i, "velocity");
            }
            else if (_velocity[i] is { } v)
            {
                state[$"velocity.{i}"] = StateOf(v);
            }
        }

        return state;
    }

    /// <inheritdoc />
    public void LoadState(IReadOnlyDictionary<string, OptimizerStateValue> state)
    {
        ArgumentNullException.ThrowIfNull(state);
        for (int i = 0; i < Parameters.Count; i++)
        {
            var p = Parameters[i];
            _velocity[i] = LoadStateTensor(state, $"velocity.{i}", _velocity[i], () => CreateState(p));
            if (StoredMoments.Holds(state, StateType, i, "velocity", plain: p.Size < MinimumSize))
            {
                (_moments[i] ??= Create(p)).Load(state, i, "velocity");
            }
            else
            {
                _moments[i]?.Dispose();
                _moments[i] = null;
            }
        }
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        foreach (var moments in _moments)
        {
            moments?.Dispose();
        }

        foreach (var v in _velocity)
        {
            v?.Dispose();
        }

        base.Dispose();
    }
}
