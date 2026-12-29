// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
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
    private const float SmallestNormal = 1.17549435e-38f;                   // the least divisor: a row of zeros stays zeros

    private readonly bool _decoupled;
    private readonly float _least;                                          // v ≥ m² · _least
    private readonly Moments?[] _moments;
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
        StateType = TypeUses.For(stateType, "an optimizer's moments");
        (Beta1, Beta2, Epsilon, WeightDecay, _decoupled) = (beta1, beta2, epsilon, weightDecay, decoupled);
        double rest = 1 - (double)beta1 * beta1 / beta2;
        _least = rest > 0 && beta1 < 1f ? (float)(rest * (1 - beta2) / ((1 - (double)beta1) * (1 - beta1))) : 0f;
        _least *= 1f - 1e-3f;                                               // exact moments pass it with room for float32's rounding
        _moments = new Moments?[Parameters.Count];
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

            Update(p, _moments[i] ??= Create(p), rate, epsilon);
        }
    }

    private void Update(Tensor p, Moments moments, float rate, float epsilon)
    {
        var backend = p.Backend;
        int row = moments.Row;
        for (int part = 0, start = 0; part < moments.Parts.Length; part++)
        {
            using var scope = new TensorScope();
            var (first, second, scales) = moments.Parts[part];
            int rows = first.Shape[0], values = rows * row, count = Math.Min(values, p.Size - start);
            var (m, v) = (Read(first, scales, 0), Read(second, scales, rows).Square());
            if (_least > 0f)
            {
                v = v.Maximum(m.Square() * _least);
            }

            if (count == p.Size)
            {
                backend.AdamStep(p.Storage, p.Grad!.Storage, m.Storage, v.Storage, count, rate, Beta1, Beta2, epsilon);
            }
            else
            {
                Tensor values32 = Tensor.Empty([count], p.Device), gradient = Tensor.Empty([count], p.Device);
                backend.Copy2D(p.Storage, start, count, values32.Storage, 0, count, 1, count, accumulate: false);
                backend.Copy2D(p.Grad!.Storage, start, count, gradient.Storage, 0, count, 1, count, accumulate: false);
                backend.AdamStep(values32.Storage, gradient.Storage, m.Storage, v.Storage, count, rate, Beta1, Beta2, epsilon);
                backend.Copy2D(values32.Storage, 0, count, p.Storage, start, count, 1, count, accumulate: false);
            }

            Write(m, first, scales, 0);
            Write(v.Sqrt(), second, scales, rows);
            start += count;
        }

        // The part's rows widened and each multiplied by its scale (`at`: the first moment's scales, then the second's).
        Tensor Read(Tensor stored, Tensor scales, int at)
        {
            int rows = stored.Shape[0];
            var x = Tensor.Empty([rows, row], p.Device);
            backend.KeyValueExpandStored(stored.Storage, x.Storage, rows, row, StateType);
            return x * scales.Narrow(0, at, rows).Expand(rows, row);
        }

        void Write(Tensor x, Tensor stored, Tensor scales, int at)
        {
            int rows = stored.Shape[0];
            var size = x.Abs().Mean(1, keepDim: true);                        // no host read: the scales stay on the device
            backend.Copy2D(size.Storage, 0, 1, scales.Storage, at, 1, rows, 1, accumulate: false);
            using var position = Tensor.Zeros([1], p.Device);
            backend.KeyValueWriteStored((x * size.Maximum(SmallestNormal).Pow(-1f).Expand(rows, row)).Storage, stored.Storage, position.Storage, 1, rows, rows, row, StateType);
        }
    }

    // The moments of a parameter, zero: rows of whole blocks, in parts of at most the scratch's values.
    private Moments Create(Tensor p)
    {
        TypeUses.Check(StateType, p.Device, "an optimizer's moments", written: true, Ops.KeyValueWriteStored, Ops.KeyValueExpandStored);
        int row = checked((Math.Max(1, RowValues) + StateType.BlockSize - 1) / StateType.BlockSize * StateType.BlockSize), words = StateType.RowWords(row);
        int rows = (p.Size + row - 1) / row;
        long scratch = ScratchValues ?? (p.Backend.AvailableMemory() is { } free ? free / 16 / (4 * sizeof(float)) : long.MaxValue);
        int per = (int)Math.Clamp(scratch / row, 1, rows);
        var parts = new (Tensor, Tensor, Tensor)[(rows + per - 1) / per];
        for (int i = 0; i < parts.Length; i++)
        {
            int count = Math.Min(per, rows - i * per);
            parts[i] = (Zero(count), Zero(count), CreateState([2 * count, 1], p.Device));
        }

        return new Moments(row, parts);

        // Zeros as the type stores them (a type's zero need not be all zero bits).
        Tensor Zero(int count)
        {
            var stored = CreateState([count, words], p.Device);
            using var zeros = Tensor.Zeros([count, row], p.Device);
            using var position = Tensor.Zeros([1], p.Device);
            p.Backend.KeyValueWriteStored(zeros.Storage, stored.Storage, position.Storage, 1, count, count, row, StateType);
            return stored;
        }
    }

    /// <inheritdoc />
    public IReadOnlyDictionary<string, OptimizerStateValue> SaveState()
    {
        var state = new Dictionary<string, OptimizerStateValue>(StringComparer.Ordinal) { ["step"] = StateOf(_step) };
        for (int i = 0; i < Parameters.Count; i++)
        {
            if (_moments[i] is { } moments)
            {
                state[$"{StateType.Name}.m.{i}"] = Joined(moments.Parts.Select(p => p.M));       // the parts joined: another run's scratch may cut others
                state[$"{StateType.Name}.v.{i}"] = Joined(moments.Parts.Select(p => p.V));
                state[$"{StateType.Name}.scales.{i}"] = Joined(moments.Parts.Select(p => p.Scales));
            }
            else if (_m[i] is { } m && _v[i] is { } v)
            {
                state[$"m.{i}"] = StateOf(m);
                state[$"v.{i}"] = StateOf(v);
            }
        }

        return state;

        static OptimizerStateValue Joined(IEnumerable<Tensor> parts)
        {
            Tensor[] all = [.. parts];
            var values = new float[all.Sum(t => t.Size)];
            int at = 0;
            foreach (var part in all)
            {
                part.CopyTo(values.AsSpan(at, part.Size));
                at += part.Size;
            }

            return new([all.Sum(t => t.Shape[0]), all[0].Shape[1]], values);
        }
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
            if (!state.ContainsKey($"{StateType.Name}.m.{i}"))
            {
                _moments[i]?.Dispose();
                _moments[i] = null;
                if (_m[i] is not null && p.Size >= MinimumSize
                    || state.Keys.FirstOrDefault(k => k.EndsWith($".m.{i}", StringComparison.Ordinal)) is not null)
                {
                    throw new ArgumentException($"The saved optimizer state holds parameter {i}'s moments in another type than {StateType.Name}: "
                        + $"it holds {string.Join(", ", state.Keys.Where(k => k.EndsWith($"m.{i}", StringComparison.Ordinal)))}.", nameof(state));
                }

                continue;
            }

            var moments = _moments[i] ??= Create(p);
            int words = moments.Parts[0].M.Shape[1], rows = moments.Parts.Sum(part => part.M.Shape[0]);
            Split($"{StateType.Name}.m.{i}", part => part.M, rows, words);
            Split($"{StateType.Name}.v.{i}", part => part.V, rows, words);
            Split($"{StateType.Name}.scales.{i}", part => part.Scales, 2 * rows, 1);

            void Split(string name, Func<(Tensor M, Tensor V, Tensor Scales), Tensor> of, int height, int width)
            {
                if (!state.TryGetValue(name, out var value) || !value.Shape.SequenceEqual([height, width]) || value.Values.Length != height * width)
                {
                    throw new ArgumentException($"The saved optimizer state '{name}' {(value is null ? "is missing" : $"has shape [{string.Join(", ", value.Shape)}]")}, not [{height}, {width}] "
                        + "(another block or row length than it was saved with?).", nameof(state));
                }

                int at = 0;
                foreach (var part in moments.Parts)
                {
                    var target = of(part);
                    target.Load(value.Values.AsSpan(at, target.Size).ToArray());
                    at += target.Size;
                }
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

    // Each part: m and sqrt(v) as [rows, words] stored rows, and their scales [2·rows, 1], m's first.
    private sealed record Moments(int Row, (Tensor M, Tensor V, Tensor Scales)[] Parts) : IDisposable
    {
        public long Words => Parts.Sum(p => (long)p.M.Size + p.V.Size + p.Scales.Size);

        public void Dispose()
        {
            foreach (var (m, v, scales) in Parts)
            {
                m.Dispose();
                v.Dispose();
                scales.Dispose();
            }
        }
    }
}
