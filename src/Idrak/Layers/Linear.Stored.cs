// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Layers;

// A linear layer over a weight as its checkpoint stores it: [out, in] of any type (IElementType), never widened, multiplied
// by the device's product of stored weights (Backend.StoredMatMul), which reads the type through its description.
public sealed partial class Linear
{
    // The weight as stored, [out, in] of its own type, or null.
    private Tensor? _stored;

    /// <summary>
    /// A layer y = x · Wᵀ (+ b) around <paramref name="stored"/>, W as its checkpoint stores it: [out, in] of any type
    /// (<see cref="Tensor.Stored(IElementType, ReadOnlySpan{byte}, ReadOnlySpan{int}, Device?)"/>), never widened; the device's
    /// product of stored weights computes it. The stored weight takes no gradient; the input's passes through it (an adapter
    /// trained on the layer, the layers before it), as <see cref="StoredProduct"/> records it. The layer takes ownership.
    /// </summary>
    /// <param name="stored">W [out, in].</param>
    /// <param name="bias">The bias [out], or null.</param>
    /// <exception cref="ArgumentException">W is not [out, in], or the bias is not [out].</exception>
    public static Linear FromStored(Tensor stored, Tensor? bias = null)
    {
        ArgumentNullException.ThrowIfNull(stored);
        if (stored.Rank != 2 || (bias is not null && (bias.Rank != 1 || bias.Shape[0] != stored.Shape[0])))
        {
            throw new ArgumentException($"A stored weight is [out, in] with a bias [out]; got {Tensor.FormatShape(stored.Shape)} and {(bias is null ? "no bias" : Tensor.FormatShape(bias.Shape))}.");
        }

        return new Linear(stored.Shape[1], stored.Shape[0], null, bias) { _stored = stored };
    }

    /// <summary>The weight as its checkpoint stores it ([out, in] of its type: <see cref="FromStored"/>), or null for a float32 weight [in, out].</summary>
    public Tensor? Stored => _stored;

    // The layer's weight replaced by `stored` ([out, in] of its type), its float weight or earlier stored one released: a
    // weights file's layer of another type read into the layer (ModuleFiles).
    internal void HoldStored(Tensor stored)
    {
        if (stored.Rank != 2 || stored.Shape[0] != OutFeatures || stored.Shape[1] != InFeatures)
        {
            throw new ArgumentException($"A stored weight of {this} is [{OutFeatures}, {InFeatures}], not {Tensor.FormatShape(stored.Shape)}.", nameof(stored));
        }

        var (weight, kept) = (_weight, _stored);
        (_weight, _stored) = (null, stored);
        weight?.Dispose();
        kept?.Dispose();
    }

    // The layer's bias replaced by `bias` ([out] of its type), the earlier one released: a weights file's bias of another
    // type read into the layer (an ONNX initializer).
    internal void HoldStoredBias(Tensor bias)
    {
        if (bias.Rank != 1 || bias.Shape[0] != OutFeatures)
        {
            throw new ArgumentException($"A bias of {this} is [{OutFeatures}], not {Tensor.FormatShape(bias.Shape)}.", nameof(bias));
        }

        var old = Bias;
        Bias = bias;
        old?.Dispose();
    }

    // Whether the float32 weight is a master made only so its device can compute (a float32 weight kept as stored where
    // the device's products read no float32 rows: CheckpointWeights.ComputesAsMaster, Linear.MoveTo): it takes no gradient
    // until a trainer makes it (TrainStored), as a weight kept as stored takes none.
    private bool _computeMaster;

    /// <summary>Whether the layer's float32 weight is a master made only so its device can compute, untrainable until a trainer converts it.</summary>
    internal bool ComputeMaster => _computeMaster;

    // The layer's weight marked a master made only so its device can compute, taking no gradient (a direct load onto a
    // device whose products read no float32 rows).
    internal Linear AsComputeMaster()
    {
        if (_weight is { } w)
        {
            w.RequiresGrad = false;
            _computeMaster = true;
        }

        return this;
    }

    /// <inheritdoc />
    bool IStoredWeights.HoldsStored => _stored is not null || _computeMaster || !FloatBias(this);

    /// <inheritdoc />
    /// <remarks>The weight's float32 master [in, out] from the stored [out, in] values, and a bias kept as stored made float32 too.</remarks>
    void IStoredWeights.TrainStored()
    {
        if (_stored is { Storage: { Evicted: true, Recompute: { } restore } } evicted)
        {
            // Unread on its device (a parameters shard's deferred model, DeferredTensors.StayDeferred): its master unread as
            // well, made from the stored rows on its first restore, so a rank reads only the weights it holds.
            var device = evicted.Device;
            var type = evicted.Type;
            int outputs = OutFeatures, inputs = InFeatures;
            _weight = Tensor.Evicted([inputs, outputs], device, requiresGrad: true, storage =>
            {
                using var rows = Tensor.Empty([outputs, inputs], type, device, track: false);
                restore(rows.Storage);
                storage.Backend.Upload(HostParallel.Transpose(rows.ToArray(), outputs, inputs), storage);
            });
            _stored = null;
            evicted.Dispose();
        }
        else if (_computeMaster && _weight is { } master)
        {
            master.RequiresGrad = true;                                    // trained now: the master takes gradients
            _computeMaster = false;
        }
        else if (_stored is { } stored)
        {
            _weight = Tensor.Persistent(WeightValues(), [InFeatures, OutFeatures], stored.Device, requiresGrad: true);
            _stored = null;
            stored.Dispose();
        }

        if (Bias is { } bias && !FloatBias(this))
        {
            Bias = Tensor.Persistent(bias.ToArray(), [OutFeatures], bias.Device, requiresGrad: true);
            bias.Dispose();
        }
    }

    /// <summary>A weight kept as stored of its own, no bias, adapter, cap or tie: the layer is x · Wᵀ, which fused operations over stored weights may compute themselves.</summary>
    internal static bool PlainStored(Linear layer) => layer._stored is not null && layer.Bias is null && layer.Adapter is null && layer._softcap is null && layer._tiedTo is null;

    // x · Wᵀ for a stored W [n, k] (a layer's own, or a tied table of another type): x as [m, k] rows, y [.., n]; with
    // gradients recorded, the input's gradient dy · W.
    internal static Tensor StoredProduct(Tensor input, Tensor stored)
    {
        int n = stored.Shape[0], k = stored.Shape[1];
        if (input.Shape[^1] != k)
        {
            throw new ArgumentException($"The input's rows are {input.Shape[^1]} values; the stored weight's are {k}.", nameof(input));
        }

        var x = input.Contiguous();
        int m = x.Size / Math.Max(1, k);
        var y = Tensor.Empty([.. input.Shape[..^1], n], input.Device);
        input.Backend.StoredMatMul(x.Storage, stored.Storage, y.Storage, m, n, k);
        if (Autograd.IsEnabled && x.RequiresGrad)
        {
            // The input's gradient through the frozen weight, dx = dy · W (W [n, k] as stored), never a widened copy of W:
            // over float32's own words the device's product reads them where they are; over any type but float32 the
            // device's gradient product (Backend.StoredGradient) reads W by its description and adds to the gradient, where
            // the device's own kernel takes it (StoredGradientTakes) or the type is not read a value at a time (blocks, rows
            // with their scales, int8: the GGUF types among them); else, over a type read a value at a time (float16,
            // bfloat16, the float8s), the device's product of a B kept as stored reads each value through its type where
            // the term uses it, written beside and added to the gradient.
            y.Record("stored_matmul", g =>
            {
                var backend = input.Backend;
                if (Idrak.Abstraction.Devices.Cpu.CpuBackend.NativeFloats(stored.Storage))
                {
                    backend.BatchedMatMul(g.Storage, stored.Storage, x.GradStorage(), 1, m, k, n, false, false, 1f);
                    return;
                }

                if (!Idrak.Abstraction.Devices.Cpu.CpuBackend.ElementReadable(stored.Storage) || backend.StoredGradientTakes(stored.Storage, m, n, k))
                {
                    backend.StoredGradient(g.Storage, stored.Storage, x.GradStorage(), m, n, k);
                    return;
                }

                var part = backend.Allocate(checked(m * k), zeroed: false);
                try
                {
                    backend.BatchedMatMul(g.Storage, stored.Storage, part, 1, m, k, n, false, false, 0f);
                    backend.Axpy(part, x.GradStorage(), m * k, 1f);
                }
                finally
                {
                    part.Release();
                }
            }, x);
        }

        return y;
    }

    /// <summary>
    /// The products of 2 or 3 layers over weights as stored, of one type, no bias, adapter or cap, reading the same input
    /// (the queries, keys and values), in one device pass (Backend.StoredMatMulMany); null where the layers do not fit or
    /// the device has no such pass for them (the caller runs each on its own).
    /// </summary>
    internal static Tensor[]? StoredMany(Tensor input, Linear[] layers)
    {
        int k = input.Shape[^1], m = input.Size / Math.Max(1, k);
        var description = layers[0]._stored?.Storage.Description;
        foreach (var layer in layers)
        {
            if (layer._stored is not { } w || layer.Bias is not null || layer.Adapter is not null || layer._softcap is not null || layer._tiedTo is not null
                || w.Shape[1] != k || w.Device != input.Device || description is null || !Equals(w.Storage.Description, description))
            {
                return null;
            }
        }

        if (m == 0)
        {
            return null;
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var x = input.Contiguous();
        var outputs = new Tensor[layers.Length];
        for (int j = 0; j < layers.Length; j++)
        {
            outputs[j] = Tensor.Empty([.. input.Shape[..^1], layers[j]._stored!.Shape[0]], input.Device);
        }

        var (a, b) = (layers[0]._stored!, layers[1]._stored!);
        bool done = layers.Length == 2
            ? input.Backend.StoredMatMulMany(x.Storage, m, k, [(a.Storage, outputs[0].Storage, a.Shape[0]), (b.Storage, outputs[1].Storage, b.Shape[0])])
            : input.Backend.StoredMatMulMany(x.Storage, m, k, [(a.Storage, outputs[0].Storage, a.Shape[0]), (b.Storage, outputs[1].Storage, b.Shape[0]),
                (layers[2]._stored!.Storage, outputs[2].Storage, layers[2]._stored!.Shape[0])]);
        if (!done)
        {
            foreach (var output in outputs)
            {
                output.Dispose();
            }

            return null;
        }

        for (int j = 0; j < outputs.Length; j++)
        {
            outputs[j] = Tensor.Traced("matmul_stored_many", outputs[j], start);
        }

        return outputs;
    }

    /// <summary>
    /// act(gate) · up of a feed-forward block's gate and up projections (<paramref name="gateUp"/>: the two layers, each over
    /// a weight as stored, of one type and shape, no bias, adapter or cap), their products and the activation in one device
    /// pass (Backend.StoredMatMulGatedPair) where the device has one for the type and shape; null otherwise and while
    /// gradients are recorded (the caller composes them: the products, then <see cref="Tensor.GatedActivation"/>).
    /// </summary>
    internal static Tensor? StoredGatedPair(Tensor input, Linear[] gateUp, FeedForwardActivation activation)
    {
        if (!Checkpointing.Inference || gateUp is not [var gate, var up] || gate._stored is not { } g || up._stored is not { } u || !Plain(gate) || !Plain(up)
            || g.Storage.Description is not { } description || !Equals(description, u.Storage.Description) || g.Shape[0] != u.Shape[0] || g.Shape[1] != u.Shape[1]
            || input.Shape[^1] != g.Shape[1] || g.Device != input.Device || u.Device != input.Device)
        {
            return null;
        }

        int n = g.Shape[0], k = g.Shape[1], m = input.Size / Math.Max(1, k);
        if (m == 0 || input.Backend.StoredEpilogueFused(0, (int)activation, description, m, n, k) == false)
        {
            return null;
        }

        using var gathered = ForwardHooks.Listening ? Offloading.Gather(gateUp) : null;   // a sharded run's weights of both layers (plan 23, C6)
        using var offload = Offloading.EnterMany(gateUp, input);         // offloaded weights of both staged together
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var x = input.Contiguous();
        var gateOut = Tensor.Empty([m * n], input.Device, track: false);
        var upOut = Tensor.Empty([m * n], input.Device, track: false);
        var hidden = Tensor.Empty([.. input.Shape[..^1], n], input.Device);
        bool done = input.Backend.StoredMatMulGatedPair((int)activation, x.Storage, m, k, [(g.Storage, gateOut.Storage, n), (u.Storage, upOut.Storage, n)], hidden.Storage);
        gateOut.Dispose();                                               // the products' room: freed once the pass read it
        upOut.Dispose();
        if (!done)
        {
            hidden.Dispose();
            return null;
        }

        return Tensor.Traced("matmul_gated_pair_stored", hidden, start);

        static bool Plain(Linear layer) => layer.Bias is null && layer.Adapter is null && layer._softcap is null && layer._tiedTo is null;
    }

    /// <summary>
    /// Whether the device offers <paramref name="layer"/>'s product over <paramref name="m"/> rows with a residual addition
    /// and an RMS norm as one pass (<see cref="StoredAddRmsNorm"/>): a weight as stored of its own, no bias, adapter, cap or
    /// tie, while nothing records gradients, and the device has the pass for the type and shape and has not measured the
    /// composition faster (Backend.StoredEpilogueFused, kind 1). Asked before anything is computed.
    /// </summary>
    internal static bool StoredAddNormOffered(Linear layer, int m, Device device) =>
        Checkpointing.Inference && m > 0 && PlainStored(layer) && layer._stored!.Storage.Description is { } description && layer._stored.Device == device
        && device.Backend.StoredEpilogueFused(1, 0, description, m, layer._stored.Shape[0], layer._stored.Shape[1]) != false;

    /// <summary>
    /// residual + x · Wᵀ and its RMS norm with <paramref name="norm"/>'s gain (a decoder block's output or down projection
    /// with its residual addition and the next norm) in one device pass (Backend.StoredMatMulAddRmsNorm) where the device
    /// offers it (<see cref="StoredAddNormOffered"/>; it measures that pass against the product then the addition and norm,
    /// once a shape); null otherwise (the caller composes: the projection, then <see cref="Tensor.AddRmsNormAffine"/>).
    /// </summary>
    internal static (Tensor Sum, Tensor Normalized)? StoredAddRmsNorm(Tensor input, Linear layer, Tensor residual, RMSNorm norm)
    {
        int k = input.Shape[^1], m = input.Size / Math.Max(1, k);
        if (!StoredAddNormOffered(layer, m, input.Device) || layer._stored is not { } w || w.Shape[1] != k || residual.Device != input.Device
            || norm.Gain.Device != input.Device || residual.Size != (long)m * w.Shape[0] || norm.Features != w.Shape[0])
        {
            return null;
        }

        int n = w.Shape[0];
        using var gathered = ForwardHooks.Enter(layer);                  // a sharded run's weights (plan 23, C6)
        using var offload = Offloading.Enter(layer, input);              // an offloaded weight staged on the device
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var x = input.Contiguous();
        var product = Tensor.Empty([m * n], input.Device, track: false);
        var sum = Tensor.Empty(residual.Shape, input.Device);
        var normalized = Tensor.Empty(residual.Shape, input.Device);
        bool done = input.Backend.StoredMatMulAddRmsNorm(x.Storage, w.Storage, product.Storage, m, n, k, residual.Storage, sum.Storage, norm.Gain.Storage,
            normalized.Storage, norm.Epsilon, norm.Offset);
        product.Dispose();                                               // the product's room: freed once the pass read it
        if (!done)
        {
            sum.Dispose();
            normalized.Dispose();
            return null;
        }

        return (sum, Tensor.Traced("matmul_add_rms_norm_stored", normalized, start));
    }

    // Whether a tensor is stored in a type of its own (a tied table, a bias kept as stored): its operations read it as stored.
    private static bool StoredTable(Tensor table) => table.Storage.Typed && table.Type.Native != NativeKind.Float32;
}
