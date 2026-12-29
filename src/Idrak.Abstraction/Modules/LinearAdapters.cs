// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Modules;

/// <summary>
/// A linear layer as its adapter (<see cref="ILinearAdapter"/>) sees it: the sizes, the frozen weight's values and the
/// product with that weight, however the layer stores it (float, packed int8/int4/bfloat16, FP8 for training).
/// </summary>
public interface ILinearLayer
{
    /// <summary>The input features (the weight's rows).</summary>
    int InFeatures { get; }

    /// <summary>The output features (the weight's columns).</summary>
    int OutFeatures { get; }

    /// <summary>The weight's values as floats, [in, out] row-major, on the host (packed weights expanded).</summary>
    float[] WeightValues();

    /// <summary>
    /// Writes the weights of outputs [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) alone to
    /// the host, each output's inputs after another ([<paramref name="count"/>, in]): the values <see cref="WeightValues"/>
    /// has in those columns, so what needs every weight once (an adapter's norms) never holds a large layer's as floats.
    /// False, having written nothing, when the layer gives them whole only (the default).
    /// </summary>
    /// <param name="first">The first output.</param>
    /// <param name="count">The outputs.</param>
    /// <param name="destination">Exactly their values.</param>
    bool ReadOutputs(int first, int count, Span<float> destination) => false;

    /// <summary><paramref name="input"/> [..., in] times the layer's own weight, without bias or adapter: [..., out].</summary>
    Tensor BaseProduct(Tensor input);
}

/// <summary>
/// An adapter in peft's layout (<c>adapter_model.safetensors</c> and <c>adapter_config.json</c>, which transformers,
/// peft and vLLM load): its type, rank and scale, and its tensors, A [in, rank] and B [rank, out] (stored transposed, as
/// lora_A [rank, in] and lora_B [out, rank]) and DoRA's magnitude per output. <see cref="LoraAdapter"/> and
/// <see cref="DoraAdapter"/> are the built-in ones.
/// </summary>
public interface IPeftAdapter : ILinearAdapter
{
    /// <summary>adapter_config.json's peft_type ("LORA"; a DoRA adapter is LoRA with <c>use_dora</c>).</summary>
    string PeftType { get; }

    /// <summary>The rank r.</summary>
    int Rank { get; }

    /// <summary>The scale of the low-rank term: alpha / r (alpha / √r with rank-stabilized scaling).</summary>
    float Scale { get; }

    /// <summary>[inFeatures, rank].</summary>
    Tensor A { get; }

    /// <summary>[rank, outFeatures].</summary>
    Tensor B { get; }

    /// <summary>The magnitude per output column, [outFeatures], of a DoRA adapter (<c>use_dora</c>); null for plain LoRA.</summary>
    Tensor? Magnitude { get; }

    /// <summary>
    /// The adapter with the same tensors and <paramref name="scale"/> (a loaded config's alpha / r); this one lets go of
    /// what it keeps besides the tensors (DoRA's cached norms) and is not used again.
    /// </summary>
    IPeftAdapter WithScale(float scale);
}

/// <summary>
/// A LoRA adapter: two small trainable matrices A [in, rank] and B [rank, out] whose product, times
/// <see cref="Scale"/> = alpha / rank, is added to a <c>Linear</c> layer's weight. B starts at zero, so adding
/// an adapter does not change the model's outputs until it is trained.
/// </summary>
/// <param name="A">[inFeatures, rank], small random values.</param>
/// <param name="B">[rank, outFeatures], zeros at creation.</param>
/// <param name="Rank">The rank r.</param>
/// <param name="Scale">alpha / r.</param>
public sealed record LoraAdapter(Tensor A, Tensor B, int Rank, float Scale) : IPeftAdapter
{
    /// <inheritdoc />
    public IReadOnlyList<Tensor> Parameters => [A, B];

    /// <inheritdoc />
    public string PeftType => "LORA";

    /// <inheritdoc />
    Tensor? IPeftAdapter.Magnitude => null;

    /// <inheritdoc />
    IPeftAdapter IPeftAdapter.WithScale(float scale) => this with { Scale = scale };

    /// <inheritdoc />
    public Tensor Forward(ILinearLayer layer, Tensor input, Tensor product) => Tensor.AddLowRank(product, input, A, B, Scale);

    /// <inheritdoc />
    public Tensor Merge(ILinearLayer layer, Tensor weight) => weight + A.MatMul(B) * Scale;

    /// <inheritdoc />
    public ILinearAdapter MoveTo(Func<Tensor, Tensor> move) => this with { A = move(A), B = move(B) };

    /// <inheritdoc />
    public ILinearAdapter ForOutputs(int first, int count) => this with { B = B.Narrow(1, first, count) };

    /// <inheritdoc />
    public ILinearAdapter ForInputs(int first, int count) => this with { A = A.Narrow(0, first, count) };
}

/// <summary>
/// An adapter on a <c>Linear</c> layer (<c>Linear.Adapter</c>): trainable tensors that change the layer's
/// product x·W, and the weight they fold into. <see cref="LoraAdapter"/> and <see cref="DoraAdapter"/> are the built-in
/// ones; another kind (IA3, VeRA …) implements this interface with ordinary tensor operations.
/// </summary>
public interface ILinearAdapter
{
    /// <summary>The adapter's trainable tensors (after the layer's own in <c>Linear.Parameters</c>).</summary>
    IReadOnlyList<Tensor> Parameters { get; }

    /// <summary>
    /// The adapted product for <paramref name="input"/> [..., in], given <paramref name="product"/> = input·W [..., out]
    /// computed with the layer's own weights (a fresh result the adapter may overwrite); the bias is added afterwards.
    /// </summary>
    Tensor Forward(ILinearLayer layer, Tensor input, Tensor product);

    /// <summary>The weight with the adapter folded in, from the layer's float <paramref name="weight"/> [in, out] (called without gradients).</summary>
    Tensor Merge(ILinearLayer layer, Tensor weight);

    /// <summary>The adapter with each of its tensors replaced by <paramref name="move"/>(tensor) (the layer moves to another device).</summary>
    ILinearAdapter MoveTo(Func<Tensor, Tensor> move);

    /// <summary>
    /// The adapter of outputs [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) alone, whose
    /// <see cref="Merge"/> takes those columns of the weight ([in, count]) and gives those columns of the merged one: so a
    /// large weight kept in its file's format is merged and saved a piece at a time, never whole. Its tensors may be parts of
    /// this one's or this one's own; it is not disposed. Null (the default) when an output's merge needs the others: the
    /// weight is then merged whole.
    /// </summary>
    ILinearAdapter? ForOutputs(int first, int count) => null;

    /// <summary>
    /// The same of inputs [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>): its
    /// <see cref="Merge"/> takes those rows of the weight ([count, out]) and gives those of the merged one, so a file that
    /// stores the inputs outermost (ONNX) is written in order. Null (the default) when an input's merge needs the others, as an
    /// output's norm does (DoRA): such a file is then written by <see cref="ForOutputs"/>.
    /// </summary>
    ILinearAdapter? ForInputs(int first, int count) => null;
}

/// <summary>
/// A DoRA adapter (weight-decomposed low-rank adaptation; Liu et al. 2024, "DoRA: Weight-Decomposed Low-Rank
/// Adaptation", arXiv:2402.09353, computed as peft's <c>DoraLinearLayer</c>): the weight is split into a magnitude per
/// output and a direction, LoRA adapts the direction and the magnitude trains on its own:
/// <c>W' = m ⊙ (W + s·A·B) / ‖W + s·A·B‖</c>, the norm taken per output column over the inputs. The output is
/// <c>(x·W + s·x·A·B) ⊙ m / ‖W + s·A·B‖ + b</c>. As in the paper (section 4.3) and peft, the norm is treated as a constant
/// in the backward pass (no gradient through it), which saves memory and changes the gradients only slightly. The norm
/// is computed each forward pass without forming W + s·A·B: ‖W‖² (once, the base is frozen) + 2s·Σ_r B ⊙ (Aᵀ·W) +
/// s²·Σ_r B ⊙ (AᵀA·B), so a packed base (a frozen int4 or int8 one, QLoRA-style, or a weight kept as stored) is read through its
/// own product, and ‖W‖² a piece of outputs at a time (<see cref="SquaredNorms"/>): never expanded. The magnitude starts as
/// ‖W‖ and B at zero, so adding the adapter does not change the outputs.
/// </summary>
public sealed class DoraAdapter : IPeftAdapter, IDisposable
{
    private Tensor? _squaredNorms;

    /// <summary>Creates the adapter from its tensors (see the properties).</summary>
    public DoraAdapter(Tensor a, Tensor b, Tensor magnitude, int rank, float scale)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(magnitude);
        if (a.Rank != 2 || b.Rank != 2 || a.Shape[1] != rank || b.Shape[0] != rank || magnitude.Size != b.Shape[1])
        {
            throw new ArgumentException($"DoRA needs A [in, {rank}], B [{rank}, out] and a magnitude [out]; got {Tensor.FormatShape(a.Shape)}, "
                                        + $"{Tensor.FormatShape(b.Shape)} and {Tensor.FormatShape(magnitude.Shape)}.");
        }

        (A, B, Magnitude, Rank, Scale) = (a, b, magnitude, rank, scale);
    }

    /// <summary>[inFeatures, rank], small random values.</summary>
    public Tensor A { get; }

    /// <summary>[rank, outFeatures], zeros at creation.</summary>
    public Tensor B { get; }

    /// <summary>[outFeatures]: the adapted weight's norm per output column (‖W‖ at creation).</summary>
    public Tensor Magnitude { get; }

    /// <summary>The rank r.</summary>
    public int Rank { get; }

    /// <summary>alpha / r (alpha / √r with rank-stabilized scaling).</summary>
    public float Scale { get; }

    /// <inheritdoc />
    public IReadOnlyList<Tensor> Parameters => [A, B, Magnitude];

    /// <inheritdoc />
    public string PeftType => "LORA";

    /// <inheritdoc />
    Tensor? IPeftAdapter.Magnitude => Magnitude;

    /// <inheritdoc />
    IPeftAdapter IPeftAdapter.WithScale(float scale)
    {
        var scaled = new DoraAdapter(A, B, Magnitude, Rank, scale);
        Dispose();
        return scaled;
    }

    /// <inheritdoc />
    public Tensor Forward(ILinearLayer layer, Tensor input, Tensor product)
    {
        var adapted = Tensor.AddLowRank(product, input, A, B, Scale);       // x·W + s·x·A·B
        Tensor inverse;
        using (Autograd.NoGrad())
        {
            inverse = InverseNorms(layer);                                  // 1 / ‖W + s·A·B‖, a constant for the backward pass
        }

        var factor = Magnitude * inverse;                                   // the magnitude's gradient flows through here
        return adapted.GroupAffine(factor, null, layer.OutFeatures, 1);
    }

    /// <inheritdoc />
    public Tensor Merge(ILinearLayer layer, Tensor weight)
    {
        var dense = weight + A.MatMul(B) * Scale;
        var inverse = ((dense * dense).Sum(0).Log() * -0.5f).Exp();
        return dense.GroupAffine(Magnitude * inverse, null, dense.Shape[1], 1);
    }

    /// <inheritdoc />
    /// <remarks>Each output's column is scaled by its own norm and magnitude: a part of them needs no other.</remarks>
    public ILinearAdapter ForOutputs(int first, int count) => new DoraAdapter(A, B.Narrow(1, first, count), Magnitude.Narrow(0, first, count), Rank, Scale);

    /// <inheritdoc />
    public ILinearAdapter MoveTo(Func<Tensor, Tensor> move)
    {
        _squaredNorms?.Dispose();
        _squaredNorms = null;
        return new DoraAdapter(move(A), move(B), move(Magnitude), Rank, Scale);
    }

    /// <summary>
    /// The squared norm of each output column of the layer's frozen weight W (computed on the host): the weights are read a
    /// piece of outputs at a time (<see cref="ILinearLayer.ReadOutputs"/>, <see cref="ComputeResources.WeightPieceBytes"/>),
    /// so a layer kept as stored or packed is never expanded. Each output's squares are added in the order of its inputs, in
    /// double precision, whatever the piece.
    /// </summary>
    public static float[] SquaredNorms(ILinearLayer layer)
    {
        ArgumentNullException.ThrowIfNull(layer);
        int inputs = layer.InFeatures, outputs = layer.OutFeatures;
        var squared = new float[outputs];
        if (inputs == 0 || outputs == 0)
        {
            return squared;
        }

        int piece = Math.Min(outputs, ComputeResources.WeightPieceRows((long)inputs * sizeof(float), outputs));
        float[] weights = ArrayPool<float>.Shared.Rent(checked(piece * inputs));
        try
        {
            for (int first = 0; first < outputs; first += piece)
            {
                int count = Math.Min(piece, outputs - first);
                var rows = weights.AsSpan(0, count * inputs);
                if (!layer.ReadOutputs(first, count, rows))
                {
                    if (first > 0)
                    {
                        throw new InvalidOperationException($"{layer}: the weights of outputs [{first}, {first + count}) could not be read after those before them.");
                    }

                    AddSquaresAcross(layer.WeightValues(), inputs, squared);   // a layer that gives them whole only (it has no ReadOutputs)
                    break;
                }

                AddSquares(rows, inputs, squared.AsSpan(first, count));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(weights);
        }

        return squared;
    }

    // The sum of squares of each row, in double precision in the row's order: four rows at once, which the processor adds side
    // by side, and the rows shared among the threads.
    private static unsafe void AddSquares(ReadOnlySpan<float> rows, int columns, Span<float> squared)
    {
        fixed (float* values = rows, results = squared)
        {
            nint from = (nint)values, to = (nint)results;
            HostParallel.For(squared.Length, Math.Max(1, Devices.Cpu.CpuTuning.ParallelElements / columns), (first, last) =>
            {
                int r = first;
                for (; r <= last - 4; r += 4)
                {
                    float* a = (float*)from + (long)r * columns, b = a + columns, c = b + columns, d = c + columns;
                    double sa = 0, sb = 0, sc = 0, sd = 0;
                    for (int i = 0; i < columns; i++)
                    {
                        double x = a[i], y = b[i], z = c[i], w = d[i];
                        sa += x * x;
                        sb += y * y;
                        sc += z * z;
                        sd += w * w;
                    }

                    var at = (float*)to + r;
                    (at[0], at[1], at[2], at[3]) = ((float)sa, (float)sb, (float)sc, (float)sd);
                }

                for (; r < last; r++)
                {
                    float* row = (float*)from + (long)r * columns;
                    double sum = 0;
                    for (int i = 0; i < columns; i++)
                    {
                        double x = row[i];
                        sum += x * x;
                    }

                    ((float*)to)[r] = (float)sum;
                }
            });
        }
    }

    // The same sums over a matrix [inputs, outputs] as it lies, so that it is not transposed into a second one: each output's
    // squares are added in the order of its inputs here too. The outputs are shared among the threads.
    private static unsafe void AddSquaresAcross(ReadOnlySpan<float> weights, int inputs, Span<float> squared)
    {
        int outputs = squared.Length;
        if (weights.Length != (long)inputs * outputs)
        {
            throw new InvalidOperationException($"The layer gave {weights.Length} weights for its [{inputs}, {outputs}].");
        }

        fixed (float* values = weights, results = squared)
        {
            nint from = (nint)values, to = (nint)results;
            HostParallel.For(outputs, Math.Max(1, Devices.Cpu.CpuTuning.ParallelElements / inputs), (first, last) =>
            {
                double[] sums = ArrayPool<double>.Shared.Rent(last - first);
                try
                {
                    var sum = sums.AsSpan(0, last - first);
                    sum.Clear();
                    for (int i = 0; i < inputs; i++)
                    {
                        var row = new ReadOnlySpan<float>((float*)from + (long)i * outputs + first, sum.Length);
                        int c = 0;
                        for (; c <= sum.Length - System.Numerics.Vector<float>.Count; c += System.Numerics.Vector<float>.Count)
                        {
                            System.Numerics.Vector.Widen(new System.Numerics.Vector<float>(row[c..]), out var low, out var high);
                            var upper = sum[(c + System.Numerics.Vector<double>.Count)..];
                            (new System.Numerics.Vector<double>(sum[c..]) + low * low).CopyTo(sum[c..]);
                            (new System.Numerics.Vector<double>(upper) + high * high).CopyTo(upper);
                        }

                        for (; c < sum.Length; c++)
                        {
                            double x = row[c];
                            sum[c] += x * x;
                        }
                    }

                    for (int c = 0; c < sum.Length; c++)
                    {
                        ((float*)to)[first + c] = (float)sum[c];
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(sums);
                }
            });
        }
    }

    // 1 / ‖W + s·A·B‖ per output column, from ‖W‖², Aᵀ·W (the layer's own product of Aᵀ) and AᵀA·B.
    private Tensor InverseNorms(ILinearLayer layer)
    {
        _squaredNorms ??= Tensor.Persistent(SquaredNorms(layer), [layer.OutFeatures], A.Device, requiresGrad: false);
        var transposed = A.Transpose();                                     // [r, in], on the device
        var crossTerms = layer.BaseProduct(transposed);                     // Aᵀ·W [r, out]
        var gram = A.MatMul(A, transposeA: true).MatMul(B);                 // AᵀA·B [r, out]
        var squared = _squaredNorms + (B * crossTerms).Sum(0) * (2f * Scale) + (B * gram).Sum(0) * (Scale * Scale);
        return (squared.Log() * -0.5f).Exp();
    }

    /// <summary>Releases the cached norms of the base weight (the parameters belong to the layer).</summary>
    public void Dispose()
    {
        _squaredNorms?.Dispose();
        _squaredNorms = null;
    }
}
