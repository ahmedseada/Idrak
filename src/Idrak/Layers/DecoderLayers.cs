// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Where a built decoder's layers are and what they are (plan 37, W1 and W2): the first <see cref="DeviceLayers"/> on the
/// device, the rest on the host (the CPU) when the model is split; each layer built on its first use when the load is lazy
/// (<see cref="LazyLayer"/>); and, when the placement follows the memory, layers moved between the device and the host at
/// step boundaries (<see cref="DecodingContext.StepEnded"/>) as the measured free memory changes, through the placement's
/// <see cref="IWeightPlacement.Adjust"/>. Moving a layer moves its weights and its key/value cache; the next norms computed
/// ahead with a block (<see cref="DecoderBlock.NextNorm"/>) and the crossings are linked again after each change.
/// </summary>
internal sealed class DecoderLayers
{
    private readonly Module[] _slots;
    private readonly Module?[] _norms;
    private readonly Module _finalNorm;
    private readonly Func<int, Device, DecoderBlock>? _build;
    private DecodingContext? _lastWatched;

    /// <summary>The decoding context whose step boundaries the layers follow now (the last run's), or null before any.</summary>
    internal DecodingContext? Watched => _lastWatched;

    /// <summary>The layers' manager over <paramref name="slots"/> (a block, or a lazy layer standing for one, per layer).</summary>
    /// <param name="slots">The layers in order: <see cref="DecoderBlock"/>s, or <see cref="LazyLayer"/>s when <paramref name="build"/> is given.</param>
    /// <param name="norms">Each layer's attention norm when the blocks are built lazily (made at load: the block before reads it), else null.</param>
    /// <param name="finalNorm">The norm after the last layer.</param>
    /// <param name="device">The model's device.</param>
    /// <param name="host">Where the layers past <paramref name="deviceLayers"/> compute.</param>
    /// <param name="deviceLayers">The layers on the device now.</param>
    /// <param name="build">Builds layer i on a device (a lazy load), or null.</param>
    public DecoderLayers(Module[] slots, Module?[] norms, Module finalNorm, Device device, Device host, int deviceLayers, Func<int, Device, DecoderBlock>? build)
    {
        (_slots, _norms, _finalNorm, Device, Host, _build) = (slots, norms, finalNorm, device, host, build);
        DeviceLayers = device == host ? slots.Length : Math.Clamp(deviceLayers, 0, slots.Length);
        foreach (var slot in slots)
        {
            if (slot is DecoderBlock block)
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
    public int Built => _slots.Count(s => s is DecoderBlock);

    /// <summary>The model holding the layers (a lazy layer is replaced in it by the block it builds), set once it is made.</summary>
    public Sequential? Model { get; set; }

    /// <summary>The placement the layers follow the memory with, its request at load (the working memory), or null: they stay.</summary>
    public (IWeightPlacement Placement, WeightPlacementRequest Request)? Follows { get; set; }

    /// <summary>The device layer <paramref name="i"/> computes on now.</summary>
    public Device Target(int i) => i >= DeviceLayers ? Host : Device;

    /// <summary>Layer <paramref name="i"/>'s block, built now on its device when the load is lazy and it was not yet.</summary>
    public DecoderBlock Block(int i)
    {
        lock (_slots)
        {
            if (_slots[i] is DecoderBlock built)
            {
                return built;
            }

            var lazy = (LazyLayer)_slots[i];
            var block = _build!(i, Target(i));
            block.Name = lazy.Name;
            block.Layers = this;
            _slots[i] = block;
            Model?.Replace(lazy, block);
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
    /// Links the built blocks to where they compute: a host layer's input moves there (<see cref="DecoderBlock.PlacedOn"/>),
    /// the last layer's output comes back to the device for the final norm and head when it is the host's
    /// (<see cref="DecoderBlock.OutputTo"/>), and a block computes the next norm ahead only when that norm is on its device.
    /// </summary>
    public void Relink()
    {
        int count = _slots.Length;
        for (int i = 0; i < count; i++)
        {
            if (_slots[i] is not DecoderBlock block)
            {
                continue;
            }

            var target = Target(i);
            block.PlacedOn = target == Device ? null : target;
            block.OutputTo = i == count - 1 && target != Device ? Device : null;
            var next = i + 1 < count ? NormOf(i + 1) : _finalNorm;
            var nextTarget = i + 1 < count ? Target(i + 1) : Device;
            block.NextNorm = next is not null && nextTarget == target ? next as RMSNorm : null;
            block.NextReaders = block.NextNorm is not null && i + 1 < count && _slots[i + 1] is DecoderBlock { Mixer: CausalSelfAttention nextAttention } ? nextAttention.Projections : null;
        }
    }

    // Layer i's attention norm: its block's, or the one made at load for a lazy layer.
    private Module? NormOf(int i) => _slots[i] is DecoderBlock block ? block.AttentionNorm : _norms[i];

    /// <summary>A cached pass of <paramref name="context"/> reached a layer: the layers follow the memory at its step boundaries.</summary>
    public void Watch(DecodingContext context)
    {
        if (Follows is null || ReferenceEquals(_lastWatched, context))
        {
            return;
        }

        _lastWatched = context;
        if (context.AddWatcher(this))                                      // the context keeps its watchers: subscribed once
        {
            context.StepEnded += StepEnded;
        }
    }

    // A step boundary: the placement says how many layers the device holds now; the ones to move go with their caches. With
    // the experts' caches elastic, room short of the working memory comes out of them first (TakeFromExperts), and room
    // beside the run's need goes back into them.
    private void StepEnded(DecodingContext context)
    {
        if (Follows is not { } follows || Device == Host)
        {
            return;
        }

        var request = Measured(follows.Request, context);
        int target = follows.Placement.Adjust(request, DeviceLayers);
        if (target < DeviceLayers && ComputeResources.ElasticExpertCaches && request.AvailableBytes is { } tight
            && TakeFromExperts(request.WorkingBytes - tight))
        {
            return;                                                  // the experts' caches gave the room: every layer stays
        }

        if (target != DeviceLayers)
        {
            MoveTo(Math.Clamp(target, 0, Count), context);
        }
        else if (ComputeResources.ElasticExpertCaches && request.AvailableBytes is { } free)
        {
            // Room beside the run's need (and the experts' room a shortage took): the experts' caches take it back.
            GrowExperts(ExpertCaches(), free - request.WorkingBytes - _expertsNeed);
        }
    }

    /// <summary>The caches of the experts placed apart in the layers on the device (built ones), in layer order.</summary>
    public IReadOnlyList<ExpertCache> ExpertCaches()
    {
        var caches = new List<ExpertCache>();
        lock (_slots)
        {
            for (int i = 0; i < DeviceLayers && i < _slots.Length; i++)
            {
                if (_slots[i] is DecoderBlock { FeedForward: MixtureOfExperts { Cache: { } cache } } && cache.Device == Device && cache.Host != Device)
                {
                    caches.Add(cache);
                }
            }
        }

        return caches;
    }

    /// <summary>
    /// A run that met a shortage of the device's memory: each cache of experts placed apart in the device's layers holds a
    /// quarter fewer experts (at least one), the least used going back to the host (an expert read in place from its
    /// file takes no copy back). The room taken stands as the run's need for the caches alone: a step boundary grows them
    /// only into room beside it, and the layers follow the memory as before (it is not their working memory).
    /// Returns the experts of room taken from the caches (their capacities' drop), the bytes the experts going back freed,
    /// and the most a cache holds now (none taken where every cache holds one).
    /// </summary>
    public (int Experts, long Bytes, int Capacity) GiveBackExperts()
    {
        var caches = ExpertCaches();
        long room = caches.Sum(c => (long)c.Capacity * c.ExpertBytes);
        var given = GiveBackExperts(caches);
        _expertsNeed += room - caches.Sum(c => (long)c.Capacity * c.ExpertBytes);
        return given;
    }

    /// <summary>Each of <paramref name="caches"/> holds a quarter fewer experts (at least one): what <see cref="GiveBackExperts()"/> does to its own.</summary>
    public static (int Experts, long Bytes, int Capacity) GiveBackExperts(IEnumerable<ExpertCache> caches)
    {
        ArgumentNullException.ThrowIfNull(caches);
        int experts = 0, most = 0;
        long bytes = 0;
        foreach (var cache in caches)
        {
            if (cache.Capacity > 1)
            {
                int capacity = cache.Capacity;
                bytes += cache.Shrink(capacity - Math.Max(1, capacity / 4));
                experts += capacity - cache.Capacity;
            }

            most = Math.Max(most, cache.Capacity);
        }

        return (experts, bytes, most);
    }

    // `room` beside the run's need: each cache grows by its share of it in experts, up to the size it was placed at.
    // A step boundary `shortfall` bytes short of the run's working memory: the experts' caches give it where they hold that
    // much beside one expert each, a resident expert at a time from the cache holding the most (the least used of it going
    // back to the host), as few as cover it; a cache not full drops to what it holds first. The room taken stands as the
    // caches' need (they grow back only beside it), so the next boundary neither takes again nor grows into it. False, with
    // nothing taken, where they cannot cover it: layers go back as before.
    private bool TakeFromExperts(long shortfall)
    {
        var caches = ExpertCaches();
        if (shortfall <= 0 || caches.Count == 0 || caches.Sum(c => (long)Math.Max(0, c.Resident - 1) * c.ExpertBytes) < shortfall)
        {
            return false;
        }

        var capacities = new int[caches.Count];
        for (int i = 0; i < caches.Count; i++)
        {
            capacities[i] = Math.Min(caches[i].Capacity, caches[i].Resident);
        }

        for (long freed = 0; freed < shortfall;)
        {
            int most = 0;
            for (int i = 1; i < caches.Count; i++)
            {
                if (capacities[i] > capacities[most])
                {
                    most = i;
                }
            }

            capacities[most]--;
            freed += caches[most].ExpertBytes;
        }

        long room = caches.Sum(c => (long)c.Capacity * c.ExpertBytes);
        for (int i = 0; i < caches.Count; i++)
        {
            if (capacities[i] < caches[i].Capacity)
            {
                caches[i].Shrink(capacities[i]);
            }
        }

        _expertsNeed += room - caches.Sum(c => (long)c.Capacity * c.ExpertBytes);
        return true;
    }

    private static void GrowExperts(IReadOnlyList<ExpertCache> caches, long room)
    {
        if (caches.Count == 0 || room <= 0)
        {
            return;
        }

        long share = room / caches.Count;
        foreach (var cache in caches)
        {
            if (cache.Capacity < cache.PlacedCapacity && cache.ExpertBytes > 0)
            {
                cache.Grow(cache.Capacity + (int)Math.Min(cache.PlacedCapacity, share / cache.ExpertBytes));
            }
        }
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
                if (slot is DecoderBlock built)
                {
                    (_measured, _measuredBytes, block) = (built, Bytes(built), built);
                    break;
                }
            }
        }

        if (block is not null)
        {
            layerBytes = _measuredBytes;
            cacheBytes = block.Mixer.CachedBytes(context) is > 0 and var held ? held : cacheBytes;    // grows with the context (a state: fixed)
        }

        return atLoad with { AvailableBytes = free, LayerBytes = layerBytes, LayerCacheBytes = cacheBytes };
    }

    private DecoderBlock? _measured;

    // The experts' room a shortage took from the caches: kept free beside the working memory when they grow back.
    private long _expertsNeed;
    private long _measuredBytes;

    // The bytes a block's weights take (its parameters and packed buffers).
    private static long Bytes(Module block) =>
        block.Parameters().Concat(block.Buffers()).Sum(t => (long)t.Storage.Length * sizeof(float));

    /// <summary>
    /// Moves layers so that the first <paramref name="deviceLayers"/> are the device's (between steps of
    /// <paramref name="context"/>, or before any): each moved block's weights go to its new device and its key/value cache
    /// to <paramref name="context"/>'s counterpart there; a layer not built yet is built where it then belongs. Counted as
    /// bus traffic (<see cref="OffloadTraffic.CountMoved"/>).
    /// </summary>
    public void MoveTo(int deviceLayers, DecodingContext? context) => Move(deviceLayers, context);

    /// <summary>
    /// A run that met a shortage of the device's memory (a prompt's pass): the last <paramref name="layers"/> of the
    /// device's layers given back to the host with their caches in <paramref name="context"/>, where the layers follow the
    /// memory (<see cref="Follows"/>); their bytes join the working memory the layers follow it with, so a step boundary
    /// does not bring them back while the run's need stands. Returns the layers given back and their bytes (none where
    /// the layers stay, or the device holds none).
    /// </summary>
    public (int Layers, long Bytes) GiveBack(int layers, DecodingContext? context)
    {
        if (Follows is not { } follows || Device == Host || DeviceLayers == 0 || layers <= 0)
        {
            return (0, 0);
        }

        int target = Math.Max(0, DeviceLayers - layers), given = DeviceLayers - target;
        long bytes = Move(target, context);
        Follows = (follows.Placement, follows.Request with { WorkingBytes = follows.Request.WorkingBytes + bytes });
        return (given, bytes);
    }

    // MoveTo, returning the bytes moved (weights and caches).
    private long Move(int deviceLayers, DecodingContext? context)
    {
        deviceLayers = Math.Clamp(deviceLayers, 0, Count);
        long moved = 0;
        lock (_slots)
        {
            int from = Math.Min(DeviceLayers, deviceLayers), to = Math.Max(DeviceLayers, deviceLayers);
            var destination = deviceLayers > DeviceLayers ? Device : Host;
            for (int i = from; i < to; i++)
            {
                if (_slots[i] is not DecoderBlock block)
                {
                    continue;                                            // built where it belongs when first used
                }

                long bytes = Bytes(block);
                block.To(destination);
                if (context is not null)
                {
                    bytes += block.Mixer.MoveTo(context, destination);
                }

                OffloadTraffic.CountMoved(bytes);
                moved += bytes;
            }

            DeviceLayers = deviceLayers;
            Relink();
        }

        return moved;
    }
}

/// <summary>
/// A decoder layer not built yet (a lazy load, plan 37 W2): its weights are read and its block built on its first forward
/// (<see cref="DecoderLayers.Block"/>), which then takes its place in the model; until then it holds no memory.
/// </summary>
internal sealed class LazyLayer(int index) : Module, ICachedModule, IHandingLayer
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

    // The runner's hand-off (Sequential): to the block built for this layer, as given.
    HandedRun IHandingLayer.Run(Tensor input, HandedNorm? handed, bool handOn, DecodingContext? context, bool lastRow) =>
        ((IHandingLayer)Layers.Block(Index)).Run(input, handed, handOn, context, lastRow);

    /// <inheritdoc />
    public override string ToString() => $"LazyLayer({Name}: read on first use)";
}
