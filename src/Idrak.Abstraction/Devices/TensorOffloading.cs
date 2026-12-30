// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// Weight offloading as tensors and modules see it (see <see cref="IMemoryOffload"/>, which devices implement). The library
/// that ships the layers (Idrak) stages their weights between device and system memory; tensors only record which layer
/// produced them, and modules and tensors call the hooks (<see cref="ITensorOffloadingHooks"/>) that library registers
/// when the device registry fills (<see cref="Register"/>). <see cref="Hooks"/> is null until then (always, without
/// Idrak), and costs a field read.
/// </summary>
public static class TensorOffloading
{
    [ThreadStatic]
    private static object? t_layer;

    // How many streaming scopes are open on this thread (Stream), and whether any was ever opened in the process.
    [ThreadStatic]
    private static int t_streams;

    private static bool s_streamed;

    private static ITensorOffloadingHooks? s_hooks;

    /// <summary>The registered hooks, or null when none are (nothing stages weights).</summary>
    public static ITensorOffloadingHooks? Hooks => s_hooks;

    /// <summary>Registers the hooks modules and tensors call (one set: a later registration replaces it).</summary>
    public static void Register(ITensorOffloadingHooks hooks)
    {
        ArgumentNullException.ThrowIfNull(hooks);
        Volatile.Write(ref s_hooks, hooks);
    }

    /// <summary>
    /// The layer (an opaque group: a module, or modules one fused pass computes) whose forward runs on this thread with
    /// its weights staged; tensors produced meanwhile record it, so the backward pass can stage the same weights.
    /// </summary>
    public static object? CurrentLayer
    {
        get => t_layer;
        set => t_layer = value;
    }

    /// <summary>
    /// Whether a model that streams its weights loads, computes or trains on this thread (inside <see cref="Stream"/> or
    /// <see cref="StreamFor(Module)"/>). The modules and storages made meanwhile are that model's
    /// (<see cref="Module.StreamsWeights"/>, <see cref="Storage.Streamed"/>).
    /// </summary>
    public static bool Streaming => t_streams > 0;

    // Whether anything ever streamed in this process: what a pass that does not stream checks before it looks further.
    internal static bool EverStreamed => Volatile.Read(ref s_streamed);

    /// <summary>
    /// Whether what a full device has no room for may go to system memory here: for every model with
    /// <see cref="ComputeResources.OffloadToHostMemory"/> (the user's setting, which nothing else changes), else only for the
    /// model that streams on this thread (<see cref="Streaming"/>).
    /// </summary>
    public static bool Allowed => t_streams > 0 || ComputeResources.OffloadToHostMemory;

    /// <summary>
    /// Opens a scope in which one model streams its weights: until it is disposed (on the same thread), what a full device has
    /// no room for goes to system memory, and the modules and storages made are the model's, which streams from then on wherever
    /// it computes. A load whose placement streams opens it; other models keep their own behaviour.
    /// </summary>
    public static StreamingScope Stream()
    {
        if (!s_streamed)
        {
            Volatile.Write(ref s_streamed, true);
        }

        t_streams++;
        return new StreamingScope(open: true);
    }

    /// <summary>
    /// <see cref="Stream"/> when <paramref name="model"/> streams its weights (<see cref="Module.StreamsWeights"/>), else a scope
    /// that does nothing: around work for a model outside its own passes (its caches, a sampler, a training step).
    /// </summary>
    public static StreamingScope StreamFor(Module model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return model.StreamsWeights ? Stream() : default;
    }

    /// <summary><see cref="Stream"/> when <paramref name="storage"/> is a streaming model's (<see cref="Storage.Streamed"/>), else a scope that does nothing.</summary>
    public static StreamingScope StreamFor(Storage storage)
    {
        ArgumentNullException.ThrowIfNull(storage);
        return storage.Streamed ? Stream() : default;
    }

    // Ends one scope of this thread (StreamingScope.Dispose).
    internal static void EndStream() => t_streams--;

    /// <summary>
    /// Whether weights are staged here on a device that can offload: offloading is allowed (<see cref="Allowed"/>), or something
    /// lives in system memory already that is no streaming model's (<see cref="IMemoryOffload.OffloadedOutsideStreams"/>).
    /// </summary>
    public static bool Active(IMemoryOffload offload) => Allowed || offload.OffloadedOutsideStreams > 0;

    /// <summary>
    /// Raises a storage's offload priority (frozen weights, optimizer state go to system memory first); never lowers it. Marked
    /// while a model streams (<see cref="Streaming"/>), it is that model's from then on (<see cref="Storage.Streamed"/>): a weight
    /// replaced after the load (packed, merged) included.
    /// </summary>
    public static void MarkCold(Storage storage, OffloadPriority priority)
    {
        bool taken = t_streams > 0 && !storage.Streamed;
        if ((taken || storage.OffloadPriority < priority) && storage.Backend.Offload is { } offload)
        {
            storage.Streamed |= taken;
            offload.SetPriority(storage, storage.OffloadPriority < priority ? priority : storage.OffloadPriority);
        }
    }

    /// <summary>
    /// Before an inference pass of <paramref name="model"/> (a generation's prompt, an image encoder's images): with
    /// offloading active, the model's frozen weights are marked cold (they are, before any layer has run), the device
    /// rebalances as between steps, then keeps its headroom free (<see cref="IMemoryOffload.KeepFree"/>), so a model that
    /// did not fit computes with its activations and staged weights on the device.
    /// </summary>
    public static void BeforeInference(Device device, Module model)
    {
        using var streaming = StreamFor(model);
        if (device.Backend.Offload is { } offload && Active(offload))
        {
            Hooks?.MarkFrozen(model);
            offload.Rebalance();
            offload.KeepFree();
        }
    }

    /// <summary>Between optimizer steps: cold data makes room for the next step, or offloaded tensors come back.</summary>
    public static void StepBoundary(Device device)
    {
        if (device.Backend.Offload is { } offload && Active(offload))
        {
            offload.Rebalance();
        }
    }
}

/// <summary>The scope of a model that streams its weights (<see cref="TensorOffloading.Stream"/>); dispose it once, on the thread that opened it. The default one does nothing.</summary>
public readonly struct StreamingScope : IDisposable
{
    private readonly bool _open;

    internal StreamingScope(bool open) => _open = open;

    /// <summary>Ends the scope.</summary>
    public void Dispose()
    {
        if (_open)
        {
            TensorOffloading.EndStream();
        }
    }
}

/// <summary>
/// What modules and tensors call to offload weights (<see cref="TensorOffloading.Register"/>): the library that ships the
/// layers implements it.
/// </summary>
public interface ITensorOffloadingHooks
{
    /// <summary>Stages a module's offloaded weights before its forward; the result (if any) is disposed after it.</summary>
    IDisposable? EnterForward(Module module, Tensor input);

    /// <summary>A parameter's trainability changed on a device that offloads (frozen weights may move to system memory).</summary>
    void TrainableChanged(Tensor parameter, bool trainable);

    /// <summary>
    /// Stages offloaded weights back during a backward pass on a device with offloaded storages, given the layer each
    /// node of the backward order was recorded under (<see cref="TensorOffloading.CurrentLayer"/>, null for none); null
    /// when there is nothing to stage.
    /// </summary>
    IBackwardStaging? ForBackward(Device device, IReadOnlyList<object?> layers);

    /// <summary>Marks a model's frozen weights cold (the weights its layers only read while they compute).</summary>
    void MarkFrozen(Module model);
}

/// <summary>Brings offloaded weights back group by group during a backward pass (<see cref="ITensorOffloadingHooks.ForBackward"/>).</summary>
public interface IBackwardStaging : IDisposable
{
    /// <summary>Before the node at <paramref name="index"/> of the backward order runs.</summary>
    void Before(int index);
}
