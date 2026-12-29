// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Training;

/// <summary>
/// Adam or AdamW with its moments held in any element type that can be read and written (<see cref="TypeUses.For"/>):
/// "adamw/fp8" in <see cref="OptimizerKinds"/> takes about 2 bytes of state a parameter instead of 8, "adamw/int4" about 1.
/// The update is <see cref="Adam"/>'s, on float32: a parameter's moments are widened, updated and stored again a part at a
/// time, so the float32 values in memory are bounded (<see cref="ScratchValues"/>) whatever the parameter's size.
/// <para>
/// What is stored is the first moment and the root of the second (half its range of exponents), each row of
/// <see cref="RowValues"/> values divided by its mean magnitude, kept beside it as a float32, so a narrow type holds small
/// moments as well as large ones. Rounding a small second moment to zero would make its step unbounded: after
/// widening, the second moment is at least what the first one implies (v ≥ m² · (1 - β1²/β2)(1 - β2)/(1 - β1)², which exact
/// moments always satisfy), so no step grows past what Adam could take.
/// </para>
/// A type rounds a moment to its nearest value, so a change smaller than half the type's step is lost: bfloat16 follows
/// float32 closely, 8 bits less so (as <c>adamw8bit</c>'s), and fewer bits are coarse.
/// Parameters of fewer than <see cref="MinimumSize"/> values (norms, biases) keep float32 moments.
/// </summary>
public sealed class StoredAdam : Optimizer, IStatefulOptimizer, IInPlaceOptimizer
{
    private readonly bool _decoupled;
    private readonly float _least;                                          // v ≥ m² · _least
    private readonly StoredMoments?[] _moments;
    private readonly Tensor?[] _m, _v;                                      // the small parameters', float32
    private int _step;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="parameters">The tensors it updates.</param>
    /// <param name="stateType">What the moments are stored in; a plain integer type in its scaled form (<see cref="ScaledTypes"/>).</param>
    /// <param name="learningRate">The step size.</param>
    /// <param name="beta1">Decay rate of the first moment.</param>
    /// <param name="beta2">Decay rate of the second moment.</param>
    /// <param name="epsilon">Term added to the denominator.</param>
    /// <param name="weightDecay">Weight decay: decoupled (AdamW) or an L2 term on the gradients.</param>
    /// <param name="decoupled">True for AdamW's decay, false for Adam's L2 term.</param>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public StoredAdam(IEnumerable<Tensor> parameters, ElementType stateType, float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f,
        float epsilon = 1e-8f, float weightDecay = 0f, bool decoupled = true)
        : base(parameters, learningRate)
    {
        StateType = StoredMoments.TypeFor(stateType);
        (Beta1, Beta2, Epsilon, WeightDecay, _decoupled) = (beta1, beta2, epsilon, weightDecay, decoupled);
        double rest = 1 - (double)beta1 * beta1 / beta2;
        _least = rest > 0 && beta1 < 1f ? (float)(rest * (1 - beta2) / ((1 - (double)beta1) * (1 - beta1))) : 0f;
        _least *= 1f - 1e-3f;                                               // exact moments pass it with room for float32's rounding
        _moments = new StoredMoments?[Parameters.Count];
        _m = new Tensor?[Parameters.Count];
        _v = new Tensor?[Parameters.Count];
    }

    /// <summary>What the moments are stored in.</summary>
    public ElementType StateType { get; }

    /// <summary>Decay rate of the first-moment estimate.</summary>
    public float Beta1 { get; }

    /// <summary>Decay rate of the second-moment estimate.</summary>
    public float Beta2 { get; }

    /// <summary>Term added to the denominator.</summary>
    public float Epsilon { get; }

    /// <summary>Weight decay factor.</summary>
    public float WeightDecay { get; }

    /// <summary>Parameters of fewer values keep float32 moments (4096 unless set, before the first step).</summary>
    public int MinimumSize { get; init; } = 4096;

    /// <summary>
    /// The values that share one float32 scale (256 unless set, before the first step), taken up to whole blocks of the type:
    /// fewer follow the moments' sizes more closely and take more memory (4 bytes a row).
    /// </summary>
    public int RowValues { get; init; } = 256;

    /// <summary>
    /// The most values of a parameter widened to float32 at once (the update holds four times as many: both moments and,
    /// where the parameter is larger, its part and the gradient's); null (the default): a sixteenth of the device's free
    /// memory at the parameter's first step.
    /// </summary>
    public int? ScratchValues { get; init; }

    /// <summary>Steps taken (for the bias corrections).</summary>
    public int StepCount => _step;

    /// <summary>Bytes the optimizer state occupies (moments and scales).</summary>
    public long StateBytes => 4L * (_moments.Sum(m => m?.Words ?? 0) + _m.Concat(_v).Sum(t => (long)(t?.Size ?? 0)));

    /// <inheritdoc />
    public override void Step()
    {
        _step++;
        if (WeightDecay != 0f)
        {
            if (_decoupled)
            {
                ApplyDecoupledWeightDecay(WeightDecay);
            }
            else
            {
                ApplyCoupledWeightDecay(WeightDecay);
            }
        }

        var (rate, epsilon) = AdamCorrection(LearningRate, Beta1, Beta2, Epsilon, _step);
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
                var m = _m[i] ??= CreateState(p);
                var v = _v[i] ??= CreateState(p);
                p.Backend.AdamStep(p.Storage, p.Grad.Storage, m.Storage, v.Storage, p.Size, rate, Beta1, Beta2, epsilon);
                continue;
            }

            var stored = _moments[i] ??= Create(p);
            if (stored.TryUpdateRows(p, (values, gradient, m, v) =>
                {
                    Widen(m, v);
                    CpuBackend.AdamLoop.Apply(values, gradient, m, v, rate, Beta1, Beta2, epsilon);
                    Roots(v);
                }))
            {
                continue;
            }

            stored.Update(p, (values, gradient, moments, count) =>
            {
                var (m, v) = (moments[0], moments[1].Square());
                if (_least > 0f)
                {
                    v = v.Maximum(m.Square() * _least);
                }

                p.Backend.AdamStep(values, gradient, m.Storage, v.Storage, count, rate, Beta1, Beta2, epsilon);
                return [m, v.Sqrt()];
            });
        }
    }

    // The second moment from its stored root, no less than the first allows.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Widen(ReadOnlySpan<float> m, Span<float> v)
    {
        float least = _least > 0f ? _least : 0f;
        var first = MemoryMarshal.Cast<float, Vector<float>>(m);
        var second = MemoryMarshal.Cast<float, Vector<float>>(v);
        for (int i = 0; i < second.Length; i++)
        {
            second[i] = Vector.Max(second[i] * second[i], first[i] * first[i] * least);
        }

        for (int i = second.Length * Vector<float>.Count; i < v.Length; i++)
        {
            v[i] = MathF.Max(v[i] * v[i], m[i] * m[i] * least);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Roots(Span<float> v)
    {
        var vectors = MemoryMarshal.Cast<float, Vector<float>>(v);
        for (int i = 0; i < vectors.Length; i++)
        {
            vectors[i] = Vector.SquareRoot(vectors[i]);
        }

        for (int i = vectors.Length * Vector<float>.Count; i < v.Length; i++)
        {
            v[i] = MathF.Sqrt(v[i]);
        }
    }

    private StoredMoments Create(Tensor p) => StoredMoments.Create(p, StateType, 2, RowValues, ScratchValues, shape => CreateState(shape, p.Device));

    /// <inheritdoc />
    public IReadOnlyDictionary<string, OptimizerStateValue> SaveState()
    {
        var state = new Dictionary<string, OptimizerStateValue>(StringComparer.Ordinal) { ["step"] = StateOf(_step) };
        for (int i = 0; i < Parameters.Count; i++)
        {
            if (_moments[i] is { } moments)
            {
                moments.Save(state, i, "m", "v");
            }
            else if (_m[i] is { } m && _v[i] is { } v)
            {
                state[$"m.{i}"] = StateOf(m);
                state[$"v.{i}"] = StateOf(v);
            }
        }

        return state;
    }

    /// <inheritdoc />
    public void LoadState(IReadOnlyDictionary<string, OptimizerStateValue> state)
    {
        ArgumentNullException.ThrowIfNull(state);
        _step = LoadStep(state);
        for (int i = 0; i < Parameters.Count; i++)
        {
            var p = Parameters[i];
            _m[i] = LoadStateTensor(state, $"m.{i}", _m[i], () => CreateState(p));
            _v[i] = LoadStateTensor(state, $"v.{i}", _v[i], () => CreateState(p));
            if (StoredMoments.Holds(state, StateType, i, "m", plain: p.Size < MinimumSize))
            {
                (_moments[i] ??= Create(p)).Load(state, i, "m", "v");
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

        foreach (var t in _m.Concat(_v))
        {
            t?.Dispose();
        }

        base.Dispose();
    }
}
