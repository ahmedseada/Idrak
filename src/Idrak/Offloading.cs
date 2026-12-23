// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Layers;
using Idrak.Layers.Abstractions;

namespace Idrak;

/// <summary>
/// Where the library meets <see cref="IMemoryOffload"/> (implemented by the CUDA, Vulkan or HIP backends that can keep tensors in system
/// memory): layers stage their offloaded weights on the device while they compute, forward and backward, with the next
/// layer's copied in the background; frozen weights and optimizer state are marked cold; offloaded tensors move between
/// steps. A device without offload support (the CPU) skips all of it, and with nothing offloaded each hook is one check.
/// </summary>
internal static class Offloading
{
    // Tensors live in Idrak.Abstraction and reach the offloading of Idrak's layers through these hooks: connected when this
    // assembly loads (before any of its layers runs), with no registry. One object made and one field written, so the
    // module initializer is cheap and order-free; the hooks do nothing until a device offloads.
#pragma warning disable CA2255 // the hooks must be in place before Idrak's first layer runs, whoever loads the assembly
    [ModuleInitializer]
#pragma warning restore CA2255
    internal static void ConnectTensors() => TensorOffloading.Register(new TensorHooks());

    // The hooks tensors and modules call (ITensorOffloadingHooks), Idrak's staging behind each.
    private sealed class TensorHooks : ITensorOffloadingHooks
    {
        public IDisposable? EnterForward(Module module, Tensor input) => Offloading.EnterForward(module, input);

        public void TrainableChanged(Tensor parameter, bool trainable) => Offloading.TrainableChanged(parameter, trainable);

        public IBackwardStaging? ForBackward(Device device, IReadOnlyList<object?> layers) => Offloading.ForBackward(device, layers);

        public void MarkFrozen(Module model) => Offloading.MarkFrozen(model);
    }

    // Module.Forward's hook: a scope only when the layer was entered, the one the layer keeps (no allocation per layer once
    // warm); nothing otherwise.
    private static IDisposable? EnterForward(Module module, Tensor input) => Enter(module, input) is { Entered: true } scope ? ForwardScope.Of(StateOf(module), scope) : null;

    // A layer's scope as Module.Forward disposes it: the one kept on the layer's offloading state (LayerState.Spare), taken
    // for the layer's forward and given back when it ends; a forward of the same layer meanwhile (another thread's) makes
    // one of its own, which then becomes the spare.
    private sealed class ForwardScope : IDisposable
    {
        private LayerState? _owner;
        private LayerScope _scope;
        private bool _open;

        public static ForwardScope Of(LayerState owner, LayerScope scope)
        {
            var taken = Interlocked.Exchange(ref owner.Spare, null) ?? new ForwardScope();
            (taken._owner, taken._scope, taken._open) = (owner, scope, true);
            return taken;
        }

        public void Dispose()
        {
            if (!_open)
            {
                return;
            }

            var (scope, owner) = (_scope, _owner);
            (_scope, _owner, _open) = (default, null, false);
            scope.Dispose();
            if (owner is not null)
            {
                Volatile.Write(ref owner.Spare, this);                      // the layer's spare again
            }
        }
    }

    // The layer whose forward runs on this thread (tagged on the autograd nodes it records, for the backward pass), and
    // the layer staged before it (to learn which layer follows which).
    // A layer (Module) or layers computed in one fused pass (LayerGroup). Kept in TensorOffloading.CurrentLayer, where the
    // tensors (in Idrak.Abstraction) read it.

    [ThreadStatic]
    private static object? t_previous;

    // What the offloading keeps for a layer, held by the layer (a module: Module.OffloadingState; a fused group: its own):
    // its weights as last found, the layer that ran after it last time (its weights are copied while this one computes),
    // and (a module) the group of layers it heads.
    private sealed class LayerState
    {
        public LayerWeights? Weights;
        public object? Next;
        public LayerGroup? Group;

        // The scope Module.Forward disposes, kept for the layer's next forward (ForwardScope), or null while one is taken.
        public ForwardScope? Spare;
    }

    // The state of a layer (a module or a fused group), made the first time.
    private static LayerState StateOf(object layer) => layer switch
    {
        LayerGroup group => group.State,
        Module module => module.OffloadingState as LayerState ?? (LayerState)(module.OffloadingState = new LayerState()),
        _ => new LayerState(),
    };

    // Layers one fused pass computes together (q/k/v, gate/up): staged as one unit; one object per set, kept with its
    // first layer, so the order learned and the backward tags see the same unit every pass.
    private sealed class LayerGroup(Module[] layers)
    {
        public readonly Module[] Layers = layers;
        public readonly LayerState State = new();
    }

    private static LayerGroup GroupOf(IReadOnlyList<Module> layers)
    {
        var state = StateOf(layers[0]);
        if (state.Group is { } group && group.Layers.Length == layers.Count)
        {
            bool same = true;
            for (int i = 1; i < layers.Count && same; i++)
            {
                same = ReferenceEquals(group.Layers[i], layers[i]);
            }

            if (same)
            {
                return group;
            }
        }

        group = new LayerGroup([.. layers]);
        state.Group = group;
        return group;
    }

    /// <summary>Off: layers read offloaded weights over PCIe as they compute instead of staging them (for --bench-offload).</summary>
    internal static bool StageWeights = true;

    // The devices whose layers in system memory some pass reads in place (their weight placement measured it faster than
    // staging, or was asked to: WeightPlan.Staged, PromptStaged false), by their offload, with which passes: a decoding
    // step's (at most the device's few-row products' rows) and a longer one's. Few, found by reference, the array replaced
    // whole under the lock.
    private static (IMemoryOffload Offload, bool Step, bool Longer)[] s_inPlace = [];
    private static readonly Lock s_inPlaceLock = new();

    /// <summary>
    /// How <paramref name="offload"/>'s device reads the layers it keeps in system memory from now on: staged before each
    /// layer computes (the default), or read in place where they live, by a pass of at most the device's few-row products'
    /// rows (<paramref name="step"/>: a decoding step's) and by a longer one (<paramref name="longer"/>: a prompt's), as the
    /// weight placement measured (<see cref="Models.Abstractions.WeightPlan.Staged"/>, <see cref="Models.Abstractions.WeightPlan.PromptStaged"/>).
    /// </summary>
    internal static void ReadInPlace(IMemoryOffload offload, bool step, bool longer = false)
    {
        lock (s_inPlaceLock)
        {
            var others = s_inPlace.Where(e => !ReferenceEquals(e.Offload, offload));
            Volatile.Write(ref s_inPlace, step || longer ? [.. others, (offload, step, longer)] : [.. others]);
        }
    }

    /// <summary>Whether <paramref name="offload"/>'s device reads its layers in system memory in place for a pass of a few rows (tests and diagnostics).</summary>
    internal static bool ReadsInPlace(IMemoryOffload offload) => Entry(Volatile.Read(ref s_inPlace), offload) is { Step: true };

    /// <summary>Whether it does for a longer pass (a prompt's; tests and diagnostics).</summary>
    internal static bool LongerPassesReadInPlace(IMemoryOffload offload) => Entry(Volatile.Read(ref s_inPlace), offload) is { Longer: true };

    private static (IMemoryOffload Offload, bool Step, bool Longer)? Entry((IMemoryOffload Offload, bool Step, bool Longer)[] listed, IMemoryOffload offload)
    {
        foreach (var entry in listed)
        {
            if (ReferenceEquals(entry.Offload, offload))
            {
                return entry;
            }
        }

        return null;
    }

    // Whether this pass reads `offload`'s layers in system memory in place: its device chose to (ReadInPlace) for a pass of
    // its rows: at most the rows of the device's few-row products (a decoding step's), as the placement's one-row reading
    // measured, or more (a prompt's), as its reading at a prompt's pass's rows measured.
    private static bool InPlace(IMemoryOffload offload, Tensor input)
    {
        var listed = Volatile.Read(ref s_inPlace);
        if (listed.Length == 0 || Entry(listed, offload) is not { } entry || input.Rank == 0)
        {
            return false;
        }

        long rows = input.Size / Math.Max(1, input.Shape[^1]);
        return rows <= Math.Max(1, input.Device.Backend.Capabilities.FewRows) ? entry.Step : entry.Longer;
    }

    /// <summary>The layer (or fused layers) whose forward runs on this thread while weights are offloaded (null otherwise).</summary>
    public static object? Current => TensorOffloading.CurrentLayer;

    private static bool Active(IMemoryOffload offload) => TensorOffloading.Active(offload);

    /// <summary>
    /// Called by <see cref="Module.Forward"/>: for a layer without sub-layers, marks its frozen weights cold, stages its
    /// offloaded ones on the device and starts copying the next layer's. Dispose the result after the forward.
    /// </summary>
    public static LayerScope Enter(Module module, Tensor input)
    {
        if (input.Device.Backend.Offload is not { } offload || !Active(offload))
        {
            return default;
        }

        var weights = WeightsOf(module, mark: true);
        if (!weights.Leaf)
        {
            return default;
        }

        if (!StageWeights || InPlace(offload, input))
        {
            CountMapped(module, offload);
            return default;
        }

        return Enter(module, weights, offload);
    }

    // Staging off (--bench-offload): the layer's offloaded weights are read over the bus as it computes (W0's telemetry).
    private static void CountMapped(Module module, IMemoryOffload offload)
    {
        if (offload.OffloadedCount == 0)
        {
            return;
        }

        long bytes = 0;
        var weights = WeightsOf(module, mark: false);
        foreach (var storage in weights.Storages)
        {
            if (offload.IsOffloaded(storage))
            {
                bytes += (long)storage.Length * sizeof(float);
            }
        }

        if (bytes > 0)
        {
            OffloadTraffic.CountMapped(bytes);
            OffloadTraffic.CountLayer(weights.Traffic ??= OffloadTraffic.Layer(LayerName(module)), staged: false, mapped: true);
        }
    }

    // A layer's name in the telemetry: its type and its name ("Linear gate"), the members' for layers one pass computes.
    private static string LayerName(object layer) => layer switch
    {
        LayerGroup group => string.Join(" + ", group.Layers.Select(m => LayerName(m))),
        Module m => string.IsNullOrEmpty(m.Name) ? m.GetType().Name : $"{m.GetType().Name} {m.Name}",
        _ => layer.GetType().Name,
    };

    /// <summary>
    /// <see cref="Enter(Module, Tensor)"/> for layers one fused pass computes together (q/k/v, gate/up, a projection with its
    /// residual and normalization): their offloaded weights are staged as one unit, forward and backward.
    /// </summary>
    public static LayerScope EnterMany(IReadOnlyList<Module> layers, Tensor input)
    {
        if (input.Device.Backend.Offload is not { } offload || !Active(offload) || layers.Count == 0)
        {
            return default;
        }

        if (!StageWeights || InPlace(offload, input))
        {
            foreach (var layer in layers)
            {
                CountMapped(layer, offload);
            }

            return default;
        }

        if (layers.Count == 1)
        {
            return Enter(layers[0], input);
        }

        var group = GroupOf(layers);
        return Enter(group, WeightsOf(group, mark: true), offload);
    }

    private static LayerScope Enter(object layer, LayerWeights weights, IMemoryOffload offload)
    {
        var storages = weights.Storages;
        if (storages.Length == 0)
        {
            return default;                                                // no weights (activations, dropout): not a step in the order
        }

        var previous = TensorOffloading.CurrentLayer;
        TensorOffloading.CurrentLayer = layer;
        if (t_previous is { } before && !ReferenceEquals(before, layer) && StateOf(before) is var previousState && !ReferenceEquals(previousState.Next, layer))
        {
            previousState.Next = layer;                                    // only when the order changed: nothing a pass once warm
        }

        t_previous = layer;
        if (offload.OffloadedCount == 0)
        {
            return new LayerScope(null, previous, entered: true);
        }

        // W0's telemetry (OffloadTraffic): whether this pass copied the layer's weights in or read them over the bus.
        long mappedBefore = OffloadTraffic.MappedBytes;
        var token = offload.Stage(storages);
        bool mapped = OffloadTraffic.MappedBytes != mappedBefore;
        if (token is not null || mapped)
        {
            OffloadTraffic.CountLayer(mapped ? (weights.Traffic ??= OffloadTraffic.Layer(LayerName(layer))) : null, token is not null, mapped);
        }

        if (StateOf(layer).Next is { } next)
        {
            offload.Prefetch(WeightsOf(next, mark: false).Storages);
        }

        return new LayerScope(token, previous, entered: true);
    }

    /// <summary>
    /// Enters every layer of a fused pass through <see cref="ForwardHooks"/> (a sharded run gathers each one's weights,
    /// plan 23 phase C6); the result ends them all, last first. Null when none had anything to do.
    /// </summary>
    public static IDisposable? Gather(IReadOnlyList<Module> layers)
    {
        List<IDisposable>? scopes = null;
        foreach (var layer in layers)
        {
            if (ForwardHooks.Enter(layer) is { } scope)
            {
                (scopes ??= []).Add(scope);
            }
        }

        return scopes is null ? null : new Scopes(scopes);
    }

    private sealed class Scopes(List<IDisposable> scopes) : IDisposable
    {
        public void Dispose()
        {
            for (int i = scopes.Count - 1; i >= 0; i--)
            {
                scopes[i].Dispose();
            }

            scopes.Clear();
        }
    }

    /// <summary>Ends a layer's forward: unstages its weights and restores the enclosing layer.</summary>
    public readonly struct LayerScope(IDisposable? token, object? previous, bool entered) : IDisposable
    {
        /// <summary>Whether the layer was entered (its weights staged or its order recorded); false for the empty scope.</summary>
        public bool Entered => entered;

        public void Dispose()
        {
            token?.Dispose();
            if (entered)
            {
                TensorOffloading.CurrentLayer = previous;
            }
        }
    }

    // The tensors a layer only reads while it computes: its parameters (changed by optimizer steps, between passes), as the
    // layer says (IOffloadableLayer; else its parameters). Embedding
    // tables are left out: a lookup reads only the rows it needs, which system memory serves without copying the whole
    // table. With `mark`, frozen ones are marked cold.
    private static List<(Tensor Tensor, Storage Storage)> ReadOnlyTensors(object layer, bool mark)
    {
        var tensors = new List<(Tensor, Storage)>();
        if (layer is LayerGroup group)
        {
            foreach (var member in group.Layers)
            {
                tensors.AddRange(ReadOnlyTensors(member, mark));
            }

            return tensors;
        }

        var module = (Module)layer;
        var offloadable = module as IOffloadableLayer;
        foreach (var p in offloadable?.StagedParameters() ?? module.Parameters())
        {
            tensors.Add((p, p.Storage));
            if (mark && !p.RequiresGrad)
            {
                MarkCold(p.Storage, OffloadPriority.Frozen);
            }
        }

        foreach (var b in offloadable?.StagedBuffers() ?? [])
        {
            tensors.Add((b, b.Storage));
            if (mark)
            {
                MarkCold(b.Storage, OffloadPriority.Frozen);
            }
        }

        return tensors;
    }

    // A layer's read-only tensors and their storages, found once (rule 75: no list a layer and token once warm) and checked
    // on each use: every tensor alive with the same storage, else found again (a weight replaced: merged, moved).
    // Leaf: the layer has no sub-layers (only those stage their own weights); a group's members are leaves.
    private sealed class LayerWeights(Tensor[] tensors, Storage[] storages, bool leaf, bool marked)
    {
        public readonly Tensor[] Tensors = tensors;

        // The layer's count in the bus telemetry (OffloadTraffic.CountLayer), made when a pass first reads its weights in
        // place and kept by the weights found again.
        public OffloadedLayer? Traffic;
        public readonly Storage[] Storages = storages;
        public readonly bool Leaf = leaf;

        // Whether its frozen weights were marked cold when found (a layer first met as the next one, to prefetch, is not).
        public readonly bool Marked = marked;

        public bool Current()
        {
            for (int i = 0; i < Tensors.Length; i++)
            {
                if (Tensors[i].IsDisposed || !ReferenceEquals(Tensors[i].Storage, Storages[i]))
                {
                    return false;
                }
            }

            return true;
        }
    }

    // The layer's read-only storages (cached, see LayerWeights); with `mark`, frozen ones are marked cold when found.
    private static LayerWeights WeightsOf(object layer, bool mark)
    {
        var state = StateOf(layer);
        if (state.Weights is { } known && (known.Marked || !mark) && known.Current())
        {
            return known;
        }

        bool leaf = layer is LayerGroup || !((Module)layer).Children().Any();
        var found = leaf ? ReadOnlyTensors(layer, mark) : new List<(Tensor Tensor, Storage Storage)>();
        known = new LayerWeights([.. found.Select(t => t.Tensor)], [.. found.Select(t => t.Storage)], leaf, mark || !leaf) { Traffic = state.Weights?.Traffic };
        state.Weights = known;
        return known;
    }

    // Marks the frozen weights of every layer of `root` cold, as staging a layer does when it first computes (before any
    // pass, so the first one can already make room).
    private static void MarkFrozen(Module root)
    {
        foreach (var module in root.Descendants().Prepend(root))
        {
            if (module is IOffloadableLayer || !module.Children().Any())
            {
                ReadOnlyTensors(module, mark: true);
            }
        }
    }

    /// <summary>Marks <paramref name="storage"/> as moving to system memory before hotter data (never lowers a priority).</summary>
    public static void MarkCold(Storage storage, OffloadPriority priority) => TensorOffloading.MarkCold(storage, priority);

    /// <summary>A parameter's <see cref="Tensor.RequiresGrad"/> changed: frozen weights are cold, trained ones hot.</summary>
    public static void TrainableChanged(Tensor parameter, bool trainable)
    {
        var storage = parameter.Storage;
        if (storage.Backend.Offload is not { } offload)
        {
            return;
        }

        if (!trainable && storage.OffloadPriority == OffloadPriority.Hot)
        {
            offload.SetPriority(storage, OffloadPriority.Frozen);
        }
        else if (trainable && storage.OffloadPriority == OffloadPriority.Frozen)
        {
            offload.SetPriority(storage, OffloadPriority.Hot);
        }
    }

    /// <summary>Between optimizer steps: makes room by moving cold data out, or brings offloaded tensors back (see <see cref="IMemoryOffload.Rebalance"/>).</summary>
    public static void StepBoundary(Device device) => TensorOffloading.StepBoundary(device);

    /// <summary>
    /// Stages each layer's offloaded weights during the backward pass, in the order its nodes run (<paramref name="layers"/>:
    /// the layer whose forward recorded each node), and copies the next layer's in the background. Null when nothing is
    /// offloaded on <paramref name="device"/>.
    /// </summary>
    public static BackwardStaging? ForBackward(Device device, IReadOnlyList<object?> layers)
    {
        if (device.Backend.Offload is not { OffloadedCount: > 0 } offload || !StageWeights)
        {
            return null;
        }

        var groups = new List<(int Index, object Layer)>();
        for (int i = 0; i < layers.Count; i++)
        {
            if (layers[i] is { } layer && (groups.Count == 0 || !ReferenceEquals(groups[^1].Layer, layer)))
            {
                groups.Add((i, layer));
            }
        }

        return groups.Count == 0 ? null : new BackwardStaging(offload, groups);
    }

    internal sealed class BackwardStaging(IMemoryOffload offload, List<(int Index, object Layer)> groups) : IBackwardStaging
    {
        private int _group = -1;
        private IDisposable? _token;

        /// <summary>Before the node at <paramref name="index"/> of the order runs.</summary>
        public void Before(int index)
        {
            if (_group + 1 >= groups.Count || groups[_group + 1].Index > index)
            {
                return;
            }

            while (_group + 1 < groups.Count && groups[_group + 1].Index <= index)
            {
                _group++;                                                  // a skipped node may have started a group
            }

            _token?.Dispose();
            _token = offload.Stage(WeightsOf(groups[_group].Layer, mark: false).Storages);
            for (int g = _group + 1; g < groups.Count; g++)
            {
                if (!ReferenceEquals(groups[g].Layer, groups[_group].Layer))
                {
                    offload.Prefetch(WeightsOf(groups[g].Layer, mark: false).Storages);
                    break;
                }
            }
        }

        public void Dispose()
        {
            _token?.Dispose();
            _token = null;
        }
    }
}
