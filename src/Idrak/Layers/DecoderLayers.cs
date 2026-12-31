// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Where a built decoder's layers are and what they are: the first <see cref="DeviceLayers"/> on the
/// device, the rest on the host (the CPU) when the model is split; each layer built on its first use when the load is lazy
/// (<see cref="LazyLayer"/>); and, when the placement follows the memory, layers moved between the device and the host at
/// step boundaries (<see cref="DecodingContext.StepEnded"/>) as the measured free memory changes, through the placement's
/// <see cref="IWeightPlacement.Adjust"/>. Moving a layer moves its weights and its key/value cache; the next norms computed
/// ahead with a block (<see cref="DecoderLayer.NextNorm"/>) and the crossings are linked again after each change.
/// </summary>
internal sealed class DecoderLayers
{
    private readonly Module[] _slots;
    private readonly Module?[] _norms;
    private readonly Module _finalNorm;
    private readonly Func<int, Device, DecoderLayer>? _build;
    private readonly ConditionalWeakTable<DecodingContext, object> _watched = new();
    private DecodingContext? _lastWatched;

    /// <summary>The layers' manager over <paramref name="slots"/> (a block, or a lazy layer standing for one, per layer).</summary>
    /// <param name="slots">The layers in order: <see cref="DecoderLayer"/>s, or <see cref="LazyLayer"/>s when <paramref name="build"/> is given.</param>
    /// <param name="norms">Each layer's attention norm when the blocks are built lazily (made at load: the block before reads it), else null.</param>
    /// <param name="finalNorm">The norm after the last layer.</param>
    /// <param name="device">The model's device.</param>
    /// <param name="host">Where the layers past <paramref name="deviceLayers"/> compute.</param>
    /// <param name="deviceLayers">The layers on the device now.</param>
    /// <param name="build">Builds layer i on a device (a lazy load), or null.</param>
    public DecoderLayers(Module[] slots, Module?[] norms, Module finalNorm, Device device, Device host, int deviceLayers, Func<int, Device, DecoderLayer>? build)
    {
        (_slots, _norms, _finalNorm, Device, Host, _build) = (slots, norms, finalNorm, device, host, build);
        DeviceLayers = device == host ? slots.Length : Math.Clamp(deviceLayers, 0, slots.Length);
        foreach (var slot in slots)
        {
            if (slot is DecoderLayer block)
            {
                block.Layers = this;
            }
            else if (slot is LazyLayer lazy)
            {
                lazy.Layers = this;
            }
        }
    }

    /// <summary>The model's device.</summary>
    public Device Device { get; }

    /// <summary>Where the layers past <see cref="DeviceLayers"/> compute.</summary>
    public Device Host { get; }

    /// <summary>The layers on the device now (the first ones).</summary>
    public int DeviceLayers { get; private set; }

    /// <summary>The decoder's layers.</summary>
    public int Count => _slots.Length;

    /// <summary>The layers built so far (all, unless the load is lazy).</summary>
    public int Built => _slots.Count(s => s is DecoderLayer);

    /// <summary>The model holding the layers (a lazy layer is replaced in it by the block it builds), set once it is made.</summary>
    public Sequential? Model { get; set; }

    /// <summary>The placement the layers follow the memory with, its request at load (the working memory), or null: they stay.</summary>
    public (IWeightPlacement Placement, WeightPlacementRequest Request)? Follows { get; set; }

    /// <summary>The device layer <paramref name="i"/> computes on now.</summary>
    public Device Target(int i) => i >= DeviceLayers ? Host : Device;

    /// <summary>Layer <paramref name="i"/>'s block, built now on its device when the load is lazy and it was not yet.</summary>
    public DecoderLayer Block(int i)
    {
        lock (_slots)
        {
            if (_slots[i] is DecoderLayer built)
            {
                return built;
            }

            var lazy = (LazyLayer)_slots[i];
            using var streaming = TensorOffloading.StreamFor(lazy);        // built after the load, for the same model
            var block = _build!(i, Target(i));
            block.Name = lazy.Name;
            block.Layers = this;
            _slots[i] = block;
            Model?.Replace(lazy, block);
            if (Model is { } model)
            {
                ModelShare.Of(model)?.Adopt(block);
            }

            Relink();
            return block;
        }
    }

    /// <summary>Builds every layer not built yet (a lazy load read whole).</summary>
    public void BuildAll()
    {
        for (int i = 0; i < _slots.Length; i++)
        {
            Block(i);
        }
    }

    /// <summary>
    /// Links the built blocks to where they compute: a host layer's input moves there (<see cref="DecoderLayer.PlacedOn"/>),
    /// the last layer's output comes back to the device for the final norm and head when it is the host's
    /// (<see cref="DecoderLayer.OutputTo"/>), and a block computes the next norm ahead only when that norm is on its device.
    /// </summary>
    public void Relink()
    {
        int count = _slots.Length;
        for (int i = 0; i < count; i++)
        {
            if (_slots[i] is not DecoderLayer block)
            {
                continue;
            }

            var target = Target(i);
            block.PlacedOn = target == Device ? null : target;
            block.OutputTo = i == count - 1 && target != Device ? Device : null;
            var next = i + 1 < count ? NormOf(i + 1) : _finalNorm;
            var nextTarget = i + 1 < count ? Target(i + 1) : Device;
            block.NextNorm = next is not null && nextTarget == target ? next as RMSNorm : null;
        }
    }

    // Layer i's attention norm: its block's, or the one made at load for a lazy layer.
    private Module? NormOf(int i) => _slots[i] is DecoderLayer block ? block.FirstNorm : _norms[i];

    /// <summary>A cached pass of <paramref name="context"/> reached a layer: the layers follow the memory at its step boundaries.</summary>
    public void Watch(DecodingContext context)
    {
        if (Follows is null || ReferenceEquals(_lastWatched, context))
        {
            return;
        }

        _lastWatched = context;
        if (!_watched.TryGetValue(context, out _))
        {
            _watched.Add(context, this);
            context.StepEnded += StepEnded;
        }
    }

    // A step boundary: the placement says how many layers the device holds now; the ones to move go with their caches.
    private void StepEnded(DecodingContext context)
    {
        if (Follows is not { } follows || Device == Host)
        {
            return;
        }

        // Beside other loaded models the device's sharing decides who gives under pressure (ModelShare; GiveUp when nobody else
        // can), and under a limit of the user's a refused step does: the placement only brings layers back to the device, into
        // room asked for first.
        if (Model is { } model && ModelShare.Of(model) is { MakesRoom: true } share)
        {
            if (DeviceLayers < Count && share.IsSole)
            {
                var beside = Measured(follows.Request, context) with { AvailableBytes = share.RoomNow() };
                beside = beside with { WorkingBytes = share.WorkLeft ?? beside.WorkingBytes };
                int more = Math.Clamp(follows.Placement.Adjust(beside, DeviceLayers), 0, Count) - DeviceLayers;
                if (more > 0 && share.Take(more * (beside.LayerBytes + beside.LayerCacheBytes) + beside.WorkingBytes))
                {
                    MoveTo(DeviceLayers + more, context);
                    share.Changed();
                }
            }

            return;
        }

        var request = Measured(follows.Request, context);
        int target = follows.Placement.Adjust(request, DeviceLayers);
        if (target != DeviceLayers)
        {
            MoveTo(Math.Clamp(target, 0, Count), context);
        }
    }

    /// <summary>
    /// Layers leave the device for the host so that about <paramref name="bytes"/> of it are free, with their caches in every
    /// context of the model, between steps (<see cref="ModelShare.Shrink"/>: a device other loaded models have filled for
    /// good). The bytes freed: 0 when the placement does not follow the memory, or a cache cannot move.
    /// </summary>
    public long GiveUp(long bytes)
    {
        if (Follows is not { } follows || follows.Request.DeviceLayers is not null || Device == Host || DeviceLayers == 0)
        {
            return 0;
        }

        var contexts = _watched.Select(w => w.Key).ToList();
        if (contexts.Exists(c => c.InStep || c.Pages is not null || c.SlidingWindowSteps > 0 || c.MemoryBytes > 0))
        {
            return 0;
        }

        long freed = 0;
        int target = DeviceLayers;
        lock (_slots)
        {
            while (target > 0 && freed < bytes)
            {
                target--;
                freed += _slots[target] is DecoderLayer block ? Bytes(block) + contexts.Sum(c => c.BytesOf(Holders(block))) : 0;
            }
        }

        int before = DeviceLayers;
        MoveTo(target, null);
        return DeviceLayers == target ? freed : freed / (before - target) * (before - DeviceLayers);   // system memory took fewer
    }

    // The request now: the device's free memory measured (within the user's limit), one built layer's weights and cache as held.
    private WeightPlacementRequest Measured(WeightPlacementRequest atLoad, DecodingContext context)
    {
        var backend = Device.Backend;
        long? free = backend.AvailableMemory();
        var usage = backend.GetMemoryUsage();
        if (usage.Limit is { } limit)
        {
            free = Math.Min(free ?? long.MaxValue, Math.Max(0, limit - usage.InUse));
        }

        long layerBytes = atLoad.LayerBytes, cacheBytes = atLoad.LayerCacheBytes;
        var block = _measured;
        if (block is null)
        {
            // A built block's weights, measured once (rule 75): the layers of a decoder take alike.
            foreach (var slot in _slots)
            {
                if (slot is DecoderLayer built)
                {
                    (_measured, _measuredBytes, block) = (built, Bytes(built), built);
                    break;
                }
            }
        }

        if (block is not null)
        {
            layerBytes = _measuredBytes;
            cacheBytes = context.BytesOf(Holders(block)) is > 0 and var held ? held : cacheBytes;     // grows with the context
        }

        return atLoad with { AvailableBytes = free, LayerBytes = layerBytes, LayerCacheBytes = cacheBytes };
    }

    private DecoderLayer? _measured;
    private long _measuredBytes;

    // A block's parts that may keep a cache or a state in a context, itself included.
    private static IEnumerable<Module> Holders(Module block) => block.Descendants().Prepend(block);

    // The bytes a block's weights take (its parameters and packed buffers).
    private static long Bytes(Module block) =>
        block.Parameters().Concat(block.Buffers()).Sum(t => (long)t.Storage.Length * sizeof(float));

    // The contexts whose caches for a block move with it: `context` (which must be able to), and every other one the model
    // decoded in that stands between two steps and whose caches can move.
    private List<DecodingContext> Moving(DecodingContext? context)
    {
        var moving = _watched.Select(w => w.Key).Where(c => !ReferenceEquals(c, context) && !c.InStep && c.Pages is null && c.SlidingWindowSteps == 0 && c.MemoryBytes == 0).ToList();
        if (context is not null)
        {
            moving.Insert(0, context);
        }

        return moving;
    }

    /// <summary>
    /// Moves layers so that the first <paramref name="deviceLayers"/> are the device's (between steps of
    /// <paramref name="context"/>, or before any): each moved block's weights go to its new device and its key/value cache
    /// to <paramref name="context"/>'s counterpart there, as do those of the other contexts the model decoded in (a kept
    /// conversation's); a layer not built yet is built where it then belongs. Counted as bus traffic
    /// (<see cref="OffloadTraffic.CountMoved"/>). Layers whose new device then refuses memory stay where they were, whole.
    /// </summary>
    public void MoveTo(int deviceLayers, DecodingContext? context)
    {
        deviceLayers = Math.Clamp(deviceLayers, 0, Count);
        lock (_slots)
        {
            // The device's layers are the first ones: they come in order and leave from the last, so a move that ends early
            // leaves that true.
            bool arrive = deviceLayers > DeviceLayers;
            var (destination, origin) = arrive ? (Device, Host) : (Host, Device);
            var contexts = Moving(context);
            for (int n = 0, count = Math.Abs(deviceLayers - DeviceLayers); n < count; n++)
            {
                int i = arrive ? DeviceLayers + n : DeviceLayers - 1 - n;
                if (_slots[i] is not DecoderLayer block)
                {
                    continue;                                            // built where it belongs when first used
                }

                long bytes = Bytes(block);
                try
                {
                    block.To(destination);
                    bytes += contexts.Sum(c => Holders(block).Sum(part => c.MoveCache(part, destination)));
                }
                catch (ResourceLimitExceededException) when (Device != Host)
                {
                    // Less room than was reported: this layer goes back whole, the ones moved before it stay moved.
                    block.To(origin);
                    foreach (var held in contexts)
                    {
                        foreach (var part in Holders(block))
                        {
                            held.MoveCache(part, origin);
                        }
                    }

                    deviceLayers = arrive ? i : i + 1;
                    break;
                }

                OffloadTraffic.CountMoved(bytes);
            }

            DeviceLayers = deviceLayers;
            Relink();
        }
    }
}

/// <summary>
/// A decoder layer not built yet (a lazy load): its weights are read and its block built on its first forward
/// (<see cref="DecoderLayers.Block"/>), which then takes its place in the model; until then it holds no memory.
/// </summary>
internal sealed class LazyLayer(int index) : Module, ICachedModule
{
    /// <summary>The layer's index in the decoder.</summary>
    public int Index { get; } = index;

    /// <summary>The layers it belongs to.</summary>
    public DecoderLayers Layers { get; set; } = null!;

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [];

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Layers.Block(Index).Forward(input);

    /// <inheritdoc />
    public Tensor ForwardCached(Tensor input, DecodingContext context) => Layers.Block(Index).ForwardCached(input, context);

    /// <inheritdoc />
    public override string ToString() => $"LazyLayer({Name}: read on first use)";
}
