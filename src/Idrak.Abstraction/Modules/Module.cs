// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Text;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;
using Idrak.Abstraction.Modules;

namespace Idrak.Abstraction;

/// <summary>
/// Base class for network building blocks. A module maps an input tensor to an output tensor
/// and owns the trainable parameters it uses (<see cref="ITensorOwner"/>): a container's are its children's; a leaf that
/// holds tensors overrides <see cref="Parameters"/>, <see cref="Buffers"/> and <see cref="MoveTo"/> for them (and
/// <see cref="Dispose"/> when it holds others), so all of them see the same tensors.
/// </summary>
public abstract class Module : ITensorOwner
{
    /// <summary>An optional name shown in summaries and telemetry.</summary>
    public string? Name { get; set; }

    /// <summary>The name, or a description of the module when no name was set.</summary>
    public string DisplayName => Name ?? ToString() ?? GetType().Name;

    /// <summary>
    /// True in training mode (the default), false in evaluation mode. Layers such as
    /// <c>Dropout</c> behave differently in each. Change it with <see cref="Train"/> and <see cref="Eval"/>.
    /// </summary>
    public bool IsTraining { get; private set; } = true;

    /// <summary>
    /// Whether its model streams its weights: what a full device has no room for lives in system memory and is staged for each
    /// pass, for this model alone (<see cref="TensorOffloading.Stream"/>). True for every module made while such a model loads.
    /// </summary>
    public bool StreamsWeights { get; protected set; } = TensorOffloading.Streaming;

    // The loaded model it belongs to and its part of the device (ModelShare.Add), or null.
    internal ModelShare? Share;

    /// <summary>
    /// Computes the module's output for a batch of inputs, recording gradients when autograd is on.
    /// Publishes a <see cref="LayerForward"/> event when <see cref="TelemetryLevel.Layers"/> is enabled. A module of a loaded
    /// model sharing its device runs once its memory is there (<see cref="ModelShare"/>).
    /// </summary>
    public Tensor Forward(Tensor input)
    {
        // One field read for a module of no loaded model, one thread-static more within a request of its model.
        if (Share is { } share && !share.IsEntered)
        {
            return ForwardIn(share, input);
        }

        // A model that streams its weights does so for its own passes only (one field read for every other).
        using var streaming = StreamsWeights ? TensorOffloading.Stream() : default;

        // A sharded run's layer gathers its weights from the ranks that hold them (one thread-static read
        // when nobody listens).
        using var gathered = ForwardHooks.Enter(this);

        // Weights offloaded to system memory are staged on the device around the forward (Idrak's layers do it; only
        // devices that offload, and only while something is offloaded or offloading is on, return a scope).
        using var offload = input.Device.Backend.Offload is not null ? TensorOffloading.Hooks?.EnterForward(this, input) : null;
        if (!Telemetry.IsEnabled(TelemetryLevel.Layers))
        {
            return ForwardCore(input);
        }

        int depth = Telemetry.EnterLayer();
        long start = Stopwatch.GetTimestamp();
        Tensor output;
        try
        {
            output = ForwardCore(input);
        }
        catch
        {
            Telemetry.LeaveLayer(depth);
            throw;
        }

        Telemetry.LayerForward(this, input, output, start, depth);
        return output;
    }

    /// <summary>Implements the forward computation. Override this in custom layers.</summary>
    protected abstract Tensor ForwardCore(Tensor input);

    /// <summary>
    /// Runs inference: evaluation mode, no gradient recording. Publishes an <see cref="InferenceCompleted"/>
    /// event when <see cref="TelemetryLevel.Inference"/> is enabled.
    /// </summary>
    public Tensor Predict(Tensor input)
    {
        bool wasTraining = IsTraining;
        long start = Telemetry.Start(TelemetryLevel.Inference);
        Eval();
        try
        {
            Tensor output;
            using (Autograd.NoGrad())
            using (var scope = new TensorScope())
            {
                // Intermediate activations are released immediately; only the result survives.
                output = Forward(input);
                if (!ReferenceEquals(output, input))
                {
                    scope.Keep(output);
                }
            }

            if (start != 0)
            {
                output.Device.Synchronize();
                Telemetry.Inference(new InferenceCompleted(DisplayName, input.Rank > 0 ? input.Shape[0] : 1,
                    input.Shape.ToArray(), output.Shape.ToArray(), output.Device, Stopwatch.GetElapsedTime(start)));
            }

            return output;
        }
        finally
        {
            Train(wasTraining);
        }
    }

    /// <summary>
    /// The device of the module's first parameter or, for a module without parameters (a fixed normalization), of its
    /// first buffer; null when it has neither. Where inputs for it must go.
    /// </summary>
    public Device? WeightsDevice => Parameters().FirstOrDefault()?.Device ?? Buffers().FirstOrDefault()?.Device;

    /// <summary>Predicts a batch given as a [rows, features] array and returns [rows, outputs].</summary>
    public float[,] Predict(float[,] input)
    {
        var device = WeightsDevice ?? Device.Default;
        using var x = Tensor.From(input, device);
        using var y = Predict(x);
        return y.ToArray2D();
    }

    /// <summary>Switches this module and its children to training (true) or evaluation (false) mode.</summary>
    public void Train(bool training = true)
    {
        IsTraining = training;
        foreach (var child in Children())
        {
            child.Train(training);
        }
    }

    /// <summary>Switches to evaluation mode (same as <c>Train(false)</c>).</summary>
    public void Eval() => Train(false);

    /// <summary>Direct sub-modules, for containers. Leaf layers return none.</summary>
    public virtual IEnumerable<Module> Children() => [];

    /// <summary>The trainable tensors of this module and its children, in a stable order.</summary>
    public virtual IEnumerable<Tensor> Parameters() => Children().SelectMany(c => c.Parameters());

    /// <summary>
    /// Non-trainable state of this module and its children (e.g. BatchNorm running statistics).
    /// Buffers are saved with <c>ModuleFiles.Save</c> (Idrak) and moved by <see cref="To"/>, but not optimized.
    /// </summary>
    public virtual IEnumerable<Tensor> Buffers() => Children().SelectMany(c => c.Buffers());

    /// <summary>Creates a trainable parameter (outside any <see cref="TensorScope"/>).</summary>
    protected static Tensor CreateParameter(float[] values, int[] shape, Device device) =>
        Tensor.Persistent(values, shape, device, requiresGrad: true);

    /// <summary>Creates a non-trainable buffer (outside any <see cref="TensorScope"/>).</summary>
    protected static Tensor CreateBuffer(float[] values, int[] shape, Device device) =>
        Tensor.Persistent(values, shape, device, requiresGrad: false);

    /// <summary>
    /// Returns <paramref name="tensor"/> on <paramref name="device"/>, disposing the original when it had to be copied (inside
    /// <see cref="KeptTensors.Move"/>, one kept there is taken again and the original may be kept).
    /// </summary>
    protected static Tensor MoveTensor(Tensor tensor, Device device)
    {
        if (tensor.Device == device)
        {
            return tensor;
        }

        var kept = KeptTensors.Moving;
        if (kept?.TakeBack(tensor, device) is { } before)
        {
            tensor.Dispose();
            return before;
        }

        // A deferred tensor is read from its source here, or stays unread on the device inside
        // DeferredTensors.StayDeferred; one a loaded model gave back is read from system memory, where it waits.
        var moved = Idrak.Abstraction.Devices.DeferredTensors.TryMove(tensor, device) ?? MovedAway(tensor, device)
            ?? (tensor.IsFloat32 ? Tensor.Persistent(tensor.ToArray(), tensor.Shape, device, tensor.RequiresGrad) : MovedWords(tensor, device));
        if (kept is null || !kept.Keep(tensor, moved))
        {
            tensor.Dispose();
        }

        return moved;
    }

    // A pass of its own on a shared device (apart: the closure is made only here, not at every layer's call).
    private Tensor ForwardIn(ModelShare share, Tensor input) => share.Run(() => Forward(input), trains: IsTraining);

    // A tensor whose values wait in system memory (ModelShare), made on `device` from them; null when it is not one.
    private static Tensor? MovedAway(Tensor tensor, Device device)
    {
        if (!tensor.Held.Away)
        {
            return null;
        }

        var moved = Tensor.Empty(tensor.Shape, device, tensor.ElementType, track: false);
        if (!HostCopy.TryCopy(tensor, moved))
        {
            moved.Dispose();
            return null;
        }

        moved.RequiresGrad = tensor.RequiresGrad;
        return moved;
    }

    // A tensor of another element type than float32 (stored weights, a stored table, an expert placed apart) moved as its
    // words: its values stay in their type, never widened to float32 on the way.
    private static Tensor MovedWords(Tensor tensor, Device device)
    {
        var moved = Tensor.Empty(tensor.Shape, device, tensor.ElementType, track: false);
        try
        {
            if (tensor.Storage is Idrak.Abstraction.Devices.DeferredStorage deferred)
            {
                Idrak.Abstraction.Devices.DeferredTensors.Fill(deferred, moved.Storage);      // read from its source now
            }
            else
            {
                tensor.Backend.CopyTo(tensor.Storage, moved.Storage, tensor.Storage.Length);
            }

            return moved;
        }
        catch
        {
            moved.Dispose();
            throw;
        }
    }

    /// <summary>Uniform values in [-bound, bound).</summary>
    protected static float[] UniformValues(int count, float bound, Random random)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = (random.NextSingle() * 2f - 1f) * bound;
        }

        return values;
    }

    /// <summary>A table of layers and parameter counts.</summary>
    public string Summary()
    {
        var sb = new StringBuilder();
        void Walk(Module m, int depth)
        {
            long own = m.Children().Any() ? 0 : m.ParameterCount;
            sb.Append(new string(' ', depth * 2)).Append(m.DisplayName);
            sb.Append(own > 0 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"  [{own:N0} params]") : "").AppendLine();
            foreach (var child in m.Children())
            {
                Walk(child, depth + 1);
            }
        }

        Walk(this, 0);
        sb.Append(System.Globalization.CultureInfo.InvariantCulture, $"Total trainable parameters: {ParameterCount:N0}");
        return sb.ToString();
    }

    /// <summary>The total number of trainable values.</summary>
    public long ParameterCount => Parameters().Sum(p => (long)p.Size);

    /// <summary>Moves every parameter to <paramref name="device"/> and returns this module.</summary>
    public Module To(Device device)
    {
        MoveTo(device);
        Share?.Changed();                                                     // a loaded model's: what it holds on its device is counted again
        return this;
    }

    /// <summary>Moves this module's own parameters; by default forwards the call to the children.</summary>
    protected virtual void MoveTo(Device device)
    {
        foreach (var child in Children())
        {
            child.MoveTo(device);
        }
    }

    void ITensorOwner.MoveTo(Device device) => MoveTo(device);

    /// <summary>
    /// Releases the device memory held by the parameters and buffers, and disposes the children, each of which may hold more than
    /// those (tables shared by several layers, masks).
    /// </summary>
    public virtual void Dispose()
    {
        List<Tensor> tensors = [.. Parameters(), .. Buffers()];               // listed first: a disposed child may name none
        foreach (var child in Children())
        {
            child.Dispose();
        }

        foreach (var tensor in tensors)
        {
            tensor.Dispose();
        }

        Share?.PartDisposed(this);                                            // the last network of a loaded model: it leaves its device
        GC.SuppressFinalize(this);
    }
}
