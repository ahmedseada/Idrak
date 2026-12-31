// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// How one loaded model shares its device with the others (the load options' <c>Share</c>): its name, who gives back first,
/// and what it may keep. Everything is optional; a model loaded without options shares as every other.
/// </summary>
public sealed record ShareOptions
{
    /// <summary>The variable with the options of every load that gives none: "IDRAK_MODEL_SHARE" ("priority=1,least=2000,most=6000,keep"; MiB).</summary>
    public const string EnvironmentVariable = "IDRAK_MODEL_SHARE";

    /// <summary>The model's name in listings, telemetry and errors; null: its file's or folder's.</summary>
    public string? Name { get; init; }

    /// <summary>Who gives back first and who waits first: a model of lower priority (0 by default) before one of higher.</summary>
    public int Priority { get; init; }

    /// <summary>The bytes on the device it never gives back; null: none.</summary>
    public long? LeastBytes { get; init; }

    /// <summary>The most bytes of the device it is placed in: a decoder computes the layers past it on the CPU; null: what the device has.</summary>
    public long? MostBytes { get; init; }

    /// <summary>Never give anything back: the model stays on the device whole, and the others do with the rest.</summary>
    public bool Keep { get; init; }

    /// <summary>The options <see cref="EnvironmentVariable"/> gives (all defaults when it is not set).</summary>
    /// <exception cref="ArgumentException">The variable holds something else.</exception>
    public static ShareOptions Default => Parse(Environment.GetEnvironmentVariable(EnvironmentVariable), EnvironmentVariable);

    /// <summary>
    /// Options written "priority=2,least=2000,most=6000,keep" (bytes in MiB, each part optional, "name=" too);
    /// <paramref name="where"/> names the setting in the error.
    /// </summary>
    /// <exception cref="ArgumentException">An unknown part, or a value that is no number.</exception>
    public static ShareOptions Parse(string? text, string where)
    {
        var options = new ShareOptions();
        foreach (string part in (text ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int equals = part.IndexOf('=', StringComparison.Ordinal);
            string key = (equals < 0 ? part : part[..equals]).Trim().ToLowerInvariant(), value = equals < 0 ? "" : part[(equals + 1)..].Trim();
            long megabytes = 0;
            bool size = long.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out megabytes) && megabytes <= long.MaxValue >> 20;
            options = key switch
            {
                "name" when value.Length > 0 => options with { Name = value },
                "priority" when int.TryParse(value, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int priority) => options with { Priority = priority },
                "least" when size => options with { LeastBytes = megabytes << 20 },
                "most" when size => options with { MostBytes = megabytes << 20 },
                "keep" when equals < 0 || value.ToLowerInvariant() is "1" or "true" or "yes" or "on" => options with { Keep = true },
                "keep" when value.ToLowerInvariant() is "0" or "false" or "no" or "off" => options with { Keep = false },
                _ => throw new ArgumentException($"{where} '{text}': '{part}' is none of priority=N, least=MiB, most=MiB, keep and name=TEXT."),
            };
        }

        return options;
    }
}

/// <summary>What the loaded models of the process hold on their devices, for an app to show and to steer (<see cref="ModelShare"/>).</summary>
/// <example>
/// <code>
/// foreach (var model in DeviceShares.On(Device.Default))
/// {
///     Console.WriteLine(model);                                   // chat: idle, 4.7 GiB on cuda:0, 0 B away in system memory
/// }
///
/// DeviceShares.GiveBack();                                        // every model without a request leaves its device now
/// </code>
/// </example>
public static class DeviceShares
{
    /// <summary>The models loaded on <paramref name="device"/> (every device in use when null), in the order they were loaded.</summary>
    public static IReadOnlyList<ModelShareState> On(Device? device = null)
    {
        var states = new List<ModelShareState>();
        foreach (var room in DeviceRoom.All(device))
        {
            room.States(states);
        }

        return states;
    }

    /// <summary>
    /// Every model without an open request on <paramref name="device"/> (every device when null) gives its device memory back
    /// now, except what its options keep, and the freed blocks go to the driver: for another program, or a job outside the
    /// loaded models. The models stay loaded and take their memory back at their next request. Returns the bytes given back.
    /// </summary>
    public static long GiveBack(Device? device = null)
    {
        long given = 0;
        foreach (var room in DeviceRoom.All(device))
        {
            given += room.GiveBackIdle(TimeSpan.Zero);
        }

        return given;
    }
}

/// <summary>
/// One loaded model's part in its device. Each model a loader reads joins its device; from then on:
/// <list type="bullet">
/// <item>a request opens a run (<see cref="Open(CancellationToken)"/>; a module's forward outside one is a run of its own): what the model gave
/// back returns first, and the room the request needs is taken from models that run no step, as the device's policy says
/// (<see cref="SharingPolicies"/>). Nothing is ever taken from a model while one of its steps runs;</item>
/// <item>a request that finds the device held by running models waits for its turn: long answers stop between two steps
/// (<see cref="ShareRun.Boundary"/>), so it waits a turn and not a whole answer;</item>
/// <item>a step refused memory is run again once room was made (<see cref="ShareRun.MakeRoom"/>): it fails only when the
/// model has no room on the device by itself.</item>
/// </list>
/// What is given back keeps its values in system memory word for word (<see cref="Storage.Away"/>), so results never depend on
/// it. A model alone on its device is asked for nothing: it pays one lock a request.
/// </summary>
public sealed class ModelShare : IDisposable
{
    private static long s_ids;

    // The shares whose runs this thread is inside, outermost first: a model that runs another inside its own step never waits for it.
    [ThreadStatic]
    private static List<ModelShare>? t_inside;

    private readonly List<WeakReference<Module>> _networks = [];           // the model holds them; its share only looks
    private readonly List<WeakReference<IHeldMemory>> _held = [];
    private readonly List<Storage> _away = [];
    private ShareOptions _options;

    // Under the room's lock.
    internal int Active, OpenRuns;
    internal bool Loading, Paused, LastWasPass, Measuring, Trains, Estimated, WaitingNow;
    internal long LastEnd = Stopwatch.GetTimestamp(), TurnStart = Stopwatch.GetTimestamp(), Expected, HeldAtMark, InUseAtMark, WeightBytes, ContextBytes, AwayBytes, Requests, Given, Taken, GradientPasses;
    internal int LastThread;
    internal TimeSpan Waited;

    // What its runs took beside its weights, as measured; and while one is measured, its weights when it began and the most it took
    // before the last time another model gave (the device's peak starts again then).
    internal long Beside, WeightsAtMark, TookAtMost;

    // For the step that is refused now: the most its layers gave at once, and whether the device's cache was emptied for it.
    internal long Shed;
    internal bool Emptied;
    private bool _changed = true;
    private bool _left;

    private ModelShare(string name, Device device, ShareOptions options)
    {
        (Name, Device, _options, Id) = (name, device, options, Interlocked.Increment(ref s_ids));
        Room = DeviceRoom.Of(device);
    }

    internal DeviceRoom Room { get; }

    /// <summary>The share's number in this process.</summary>
    public long Id { get; }

    /// <summary>The model's name.</summary>
    public string Name { get; }

    /// <summary>The device it runs on.</summary>
    public Device Device { get; }

    /// <summary>Its options; set them to change its priority or what it keeps from the next request on.</summary>
    public ShareOptions Options
    {
        get => Volatile.Read(ref _options);
        set => Volatile.Write(ref _options, value ?? throw new ArgumentNullException(nameof(value)));
    }

    /// <summary>The model as it is now.</summary>
    public ModelShareState State
    {
        get
        {
            lock (Room.Sync)
            {
                return Room.StateOf(this);
            }
        }
    }

    /// <summary>The share <paramref name="network"/> belongs to (it, or a network holding it, was loaded), or null.</summary>
    public static ModelShare? Of(Module network)
    {
        ArgumentNullException.ThrowIfNull(network);
        return network.Share;
    }

    /// <summary>
    /// Joins a model to <paramref name="device"/> under <paramref name="name"/> (<see cref="ShareOptions.Name"/> wins): call it before
    /// the model is built, so its load finds room (<see cref="Load{T}"/>), then <see cref="Add"/> its networks; dispose it with
    /// the model. Null on the CPU, whose memory is the system's.
    /// </summary>
    public static ModelShare? Join(string name, Device device, ShareOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (device.Type == DeviceType.Cpu)
        {
            return null;
        }

        options ??= ShareOptions.Default;
        var share = new ModelShare(options.Name ?? (string.IsNullOrWhiteSpace(name) ? "model" : name), device, options);
        share.Room.Enter(share);
        return share;
    }

    /// <summary>
    /// A model of an app's own, already built on a device: its networks share the device from now on (inference; a network that
    /// trains keeps its memory while it does). Null when they are on the CPU. Dispose the share before the networks.
    /// </summary>
    public static ModelShare? Join(string name, ShareOptions? options, params ReadOnlySpan<Module> networks)
    {
        Device? device = null;
        foreach (var network in networks)
        {
            device ??= network.WeightsDevice;
        }

        var share = device is null ? null : Join(name, device, options);
        foreach (var network in networks)
        {
            share?.Add(network);
        }

        return share;
    }

    /// <summary>
    /// A name for the model at <paramref name="path"/>: the file's without its extension, or the folder's (the one above for a
    /// folder named by a content hash, as a download cache keeps).
    /// </summary>
    public static string NameOf(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        string full = Path.TrimEndingDirectorySeparator(path);
        string name = Path.HasExtension(full) && File.Exists(full) ? Path.GetFileNameWithoutExtension(full) : Path.GetFileName(full);
        return name.Length >= 8 && !name.AsSpan().ContainsAnyExcept("0123456789abcdefABCDEF") && Path.GetFileName(Path.GetDirectoryName(full)) is { Length: > 0 } above ? above : name;
    }

    /// <summary>Adds a network of the model: its weights are the share's, and each forward of it or of a part of it runs within the share.</summary>
    public void Add(Module network)
    {
        ArgumentNullException.ThrowIfNull(network);
        lock (Room.Sync)
        {
            _networks.Add(new WeakReference<Module>(network));
            network.Share = this;
            Adopt(network);
            if (Active == 0 || Loading)
            {
                Recount();
            }
        }
    }

    /// <summary>A part built after its network was added (a layer read on first use, a container of networks added one by one): it runs within the share too.</summary>
    public void Adopt(Module part)
    {
        ArgumentNullException.ThrowIfNull(part);
        AdoptAll(part);
        Changed();
    }

    private void AdoptAll(Module part)
    {
        part.Share ??= this;
        foreach (var inner in part.Children())
        {
            AdoptAll(inner);
        }
    }

    // A part of the model was disposed: once every network of it is, the model leaves the device.
    internal void PartDisposed(Module part)
    {
        Changed();
        if (_left)
        {
            return;
        }

        bool top = false, gone = true;
        lock (Room.Sync)
        {
            foreach (var weak in _networks)
            {
                if (weak.TryGetTarget(out var network))
                {
                    top |= ReferenceEquals(network, part) || network.Children().Contains(part);
                }
            }

            if (!top || Loading)
            {
                return;                                                    // a layer, or a network that failed to load
            }

            foreach (var weak in _networks)
            {
                gone &= !weak.TryGetTarget(out var network) || network.Parameters().Concat(network.Buffers()).All(t => t.IsDisposed);
            }
        }

        if (gone)
        {
            Dispose();
        }
    }

    /// <summary>
    /// Moves layers of the model off the device for good so that about the bytes asked for are free (they compute elsewhere), and
    /// returns the bytes freed; null when the model has no such way. Asked last, when nobody else can give.
    /// </summary>
    public Func<long, long>? Shrink { get; set; }

    /// <summary>
    /// What <paramref name="memory"/> holds on the device is the share's too: given back with the weights while the model does not
    /// run. A decoding context a model of the share computes in is held already. Held for as long as it lives.
    /// </summary>
    public void Hold(IHeldMemory memory)
    {
        ArgumentNullException.ThrowIfNull(memory);
        var context = memory as DecodingContext;
        if (context?.Share is { _left: false })
        {
            return;
        }

        lock (Room.Sync)
        {
            if (context is not null)
            {
                context.Share = this;
            }

            _held.RemoveAll(w => !w.TryGetTarget(out _));
            if (!_held.Exists(w => w.TryGetTarget(out var held) && ReferenceEquals(held, memory)))
            {
                _held.Add(new WeakReference<IHeldMemory>(memory));
            }
        }
    }

    /// <summary>Weights of the model were moved between devices or built: they are counted again at its next step boundary.</summary>
    public void Changed() => Volatile.Write(ref _changed, true);

    /// <summary>What a run of the model is expected to take on the device in all, weights included, until its first run measured it.</summary>
    public void Expect(long bytes)
    {
        lock (Room.Sync)
        {
            if (Expected == 0 || Estimated)
            {
                (Expected, Estimated) = (Math.Max(0, bytes), true);
            }
        }
    }

    /// <summary>
    /// The device memory a load of this model may count on: what is free, what the other models would give it by the
    /// device's policy (each when it runs no step), within <see cref="ShareOptions.MostBytes"/>. Null when the device reports none.
    /// </summary>
    public long? RoomToLoad()
    {
        lock (Room.Sync)
        {
            return Room.Potential(this, all: true);
        }
    }

    /// <summary>
    /// The device memory this model may count on while it runs: what is free less what the other running models still expect to
    /// take, and what the models that run nothing would give. Null when the device reports none.
    /// </summary>
    public long? RoomNow()
    {
        lock (Room.Sync)
        {
            return Room.Potential(this, all: false);
        }
    }

    /// <summary>Whether another model is loaded on the device: only then is anything asked of anyone.</summary>
    public bool HasCompany => Room.Count > 1;

    /// <summary>
    /// Whether a step the device refuses memory is run again after room was made (<see cref="ShareRun.Step"/>): beside other
    /// models, and for a model alone whose layers can move (<see cref="Shrink"/>) under a limit of the user's
    /// (<see cref="ComputeResources.DeviceMemoryLimit"/>), which may be less than the device had for its load.
    /// </summary>
    public bool MakesRoom => HasCompany || (Shrink is not null && ComputeResources.DeviceMemoryLimit(Device) is not null);

    /// <summary>Whether one thread alone is inside a step of the model: only then may its layers move between two steps.</summary>
    public bool IsSole
    {
        get
        {
            lock (Room.Sync)
            {
                return Active <= 1;
            }
        }
    }

    /// <summary>
    /// The device memory its runs take beside the model's weights (caches and working memory), as measured; null before the first
    /// measured run.
    /// </summary>
    public long? MeasuredWork
    {
        get
        {
            lock (Room.Sync)
            {
                return Expected == 0 || Estimated ? null : Beside;
            }
        }
    }

    /// <summary>
    /// Of <see cref="MeasuredWork"/>, what the run under way has yet to take (its caches grow with its answer); null before the
    /// first measured run.
    /// </summary>
    public long? WorkLeft => Room.WorkLeft(this);

    /// <summary>
    /// Makes sure <paramref name="bytes"/> are free for this running model, taking them from models that run nothing; false when
    /// they are not to be had now. Between two steps only.
    /// </summary>
    public bool Take(long bytes)
    {
        lock (Room.Sync)
        {
            return Room.Free(this, bytes);
        }
    }

    /// <summary>
    /// The model gives back <paramref name="bytes"/> of its device memory now (everything its options let go when null), its
    /// values kept in system memory for its next request; the bytes given, 0 while a request of it is open.
    /// </summary>
    public long GiveBack(long? bytes = null)
    {
        lock (Room.Sync)
        {
            return OpenRuns > 0 || Active > 0 ? 0 : Room.Give(this, bytes ?? long.MaxValue, null);
        }
    }

    /// <summary>
    /// Opens a request: the model's memory returns to the device and the room its runs take is made, waiting for other models'
    /// steps when it must. Compute between this and <see cref="IDisposable.Dispose"/> on the thread that opened it; an answer
    /// whose reader holds a chunk rests meanwhile (<see cref="ShareRun.Rest"/>).
    /// </summary>
    /// <param name="cancellationToken">Stops waiting.</param>
    public ShareRun Open(CancellationToken cancellationToken = default) => new(this, cancellationToken);

    /// <summary>A request of the model <paramref name="network"/> belongs to (<see cref="Open(CancellationToken)"/>), or null when it shares no device.</summary>
    public static ShareRun? Open(Module network, CancellationToken cancellationToken = default) => Of(network)?.Open(cancellationToken);

    /// <summary>Whether this thread is inside a run of the model already.</summary>
    public bool IsEntered => t_inside is { Count: > 0 } inside && inside.Contains(this);

    /// <summary>
    /// Runs <paramref name="work"/> as a run of the model, once its memory is on the device: a computation without side effects
    /// (an encoder's pass), run again after room was made when the device refused it memory. Inside a run of the model it
    /// just runs.
    /// </summary>
    /// <exception cref="ResourceLimitExceededException">The model does not fit the device by itself; the message says who holds what.</exception>
    /// <param name="work">The computation.</param>
    /// <param name="trains">Whether it trains the model when gradients are recorded: the model then keeps its memory until a run without them.</param>
    public T Run<T>(Func<T> work, bool trains = false)
    {
        ArgumentNullException.ThrowIfNull(work);
        if (IsEntered)
        {
            return work();
        }

        Room.Start(this, pass: true, CancellationToken.None);
        Push();
        Trains = trains && Autograd.IsEnabled;
        GradientPasses += Autograd.IsEnabled ? 1 : 0;
        try
        {
            for (int failures = 0; ; failures++)
            {
                try
                {
                    return MakesRoom && !Autograd.IsEnabled && !ComputeGraph.IsCapturing ? Attempt(work) : work();
                }
                catch (ResourceLimitExceededException e) when (!Autograd.IsEnabled && !ComputeGraph.IsCapturing)
                {
                    if (!Room.MakeRoom(this, e.RequestedBytes, failures, CancellationToken.None))
                    {
                        throw Room.Explain(this, e);
                    }
                }
            }
        }
        finally
        {
            Pop();
            Room.End(this, pass: true);
        }
    }

    // One attempt: what a failed one made is freed at once, what one that ends made stays its caller's as without sharing.
    internal static T Attempt<T>(Func<T> work)
    {
        using var scope = new TensorScope();
        var result = work();
        scope.HandOver();
        return result;
    }

    /// <summary>
    /// Loads a model as part of this share: <paramref name="expected"/> bytes of room are made first, and a load the device
    /// refused memory is run again after more was made.
    /// </summary>
    /// <exception cref="ResourceLimitExceededException">The model does not fit the device by itself.</exception>
    public T Load<T>(long expected, Func<T> load)
    {
        ArgumentNullException.ThrowIfNull(load);
        bool inside = IsEntered;                                           // a part loaded within a request of the model
        lock (Room.Sync)
        {
            Loading = true;
            if (expected > 0)
            {
                (Expected, Estimated) = (Math.Max(Expected, HeldBytes + expected), true);
            }
        }

        try
        {
            if (!inside)
            {
                Room.Start(this, pass: false, CancellationToken.None);
            }
        }
        catch
        {
            Loading = false;
            throw;
        }

        Push();
        try
        {
            for (int failures = 0; ; failures++)
            {
                try
                {
                    return load();
                }
                catch (ResourceLimitExceededException e)
                {
                    // What the failed load built is reachable from nowhere: its memory comes back with the collector.
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                    if (!Room.MakeRoom(this, e.RequestedBytes, failures, CancellationToken.None))
                    {
                        throw Room.Explain(this, e);
                    }
                }
            }
        }
        finally
        {
            Pop();
            Loading = false;
            if (!inside)
            {
                Room.End(this, pass: false);
            }
        }
    }

    /// <summary>
    /// The model leaves the device: nothing is asked of it anymore, and what the device's pool keeps free goes back to the driver.
    /// Disposing the last of its networks does this; call it for a load that failed, or for networks that go on alone.
    /// </summary>
    public void Dispose()
    {
        if (_left)
        {
            return;
        }

        _left = true;
        Room.Leave(this);
    }

    // ---------------------------------------------------------------- the thread's runs

    internal void Push() => (t_inside ??= []).Add(this);

    internal void Pop()
    {
        if (t_inside is { } inside && inside.LastIndexOf(this) is >= 0 and var at)
        {
            inside.RemoveAt(at);
        }
    }

    // Whether this thread runs inside another model's step: it must not wait for anybody.
    internal static bool InsideAny => t_inside is { Count: > 0 };

    // The model of `room` whose run this thread is inside, the innermost; null outside any.
    internal static ModelShare? InnermostIn(DeviceRoom room) => t_inside?.FindLast(s => ReferenceEquals(s.Room, room));

    // The number of the model of `backend` whose load or run this thread is inside, the innermost; 0 outside any.
    internal static long IdInsideOn(Backend backend)
    {
        for (int i = (t_inside?.Count ?? 0) - 1; i >= 0; i--)
        {
            if (ReferenceEquals(t_inside![i].Device.Backend, backend))
            {
                return t_inside[i].Id;
            }
        }

        return 0;
    }

    // Whether another model's run on this thread is outside this one's.
    internal bool InsideAnother => t_inside is { Count: > 0 } inside && !ReferenceEquals(inside[0], this);

    // ---------------------------------------------------------------- its memory (under the room's lock)

    internal long HeldBytes => WeightBytes + ContextBytes;

    internal long DeviceBytes => Math.Max(0, HeldBytes - AwayBytes);

    internal long HostBytes()
    {
        long bytes = 0;
        foreach (var (storage, _) in Storages())
        {
            bytes += storage.Copy?.HostBytes ?? 0;
        }

        return bytes;
    }

    // What it may give back when it runs nothing.
    internal long Spare => Options is { Keep: false } options && !Trains && !Loading ? Math.Max(0, DeviceBytes - (options.LeastBytes ?? 0)) : 0;

    // The storages it holds on its device, each once: its networks' weights, then its caches, with whether only a counted
    // in-place write changes them. Enumerated by its own thread, or while it runs nothing.
    internal IEnumerable<(Storage Storage, bool Frozen)> Storages()
    {
        var seen = new HashSet<Storage>(ReferenceEqualityComparer.Instance);
        foreach (var weak in _networks)
        {
            if (!weak.TryGetTarget(out var network))
            {
                continue;
            }

            foreach (var tensor in network.Parameters().Concat(network.Buffers()))
            {
                if (tensor.IsDisposed || tensor.Device != Device || tensor.Held is not { Alive: true, Length: > 0 } storage || !seen.Add(storage))
                {
                    continue;
                }

                yield return (storage, true);
            }
        }

        foreach (var storage in CacheStorages(seen))
        {
            yield return (storage, false);
        }
    }

    private IEnumerable<Storage> CacheStorages(HashSet<Storage> seen)
    {
        foreach (var weak in _held)
        {
            if (weak.TryGetTarget(out var memory))
            {
                foreach (var storage in memory.HeldStorages())
                {
                    if (storage.Alive && ReferenceEquals(storage.Backend, Device.Backend) && seen.Add(storage))
                    {
                        yield return storage;
                    }
                }
            }
        }
    }

    // Counts what it holds: its weights when its networks changed, its caches each time.
    internal void Recount()
    {
        ForgetGone();
        if (Volatile.Read(ref _changed))
        {
            _changed = false;
            long before = WeightBytes;
            WeightBytes = 0;
            var offload = Device.Backend.Offload;
            foreach (var (storage, weight) in Storages())
            {
                WeightBytes += weight && offload?.IsOffloaded(storage) != true ? storage.ByteLength : 0;
            }

            Expected += Expected > 0 && !Estimated ? WeightBytes - before : 0;     // a run takes as much beside other weights
        }

        ContextBytes = 0;
        foreach (var storage in CacheStorages(new HashSet<Storage>(ReferenceEqualityComparer.Instance)))
        {
            ContextBytes += storage.ByteLength;
        }
    }

    // Gives back up to `bytes`: weights whose copy is still right first (nothing is copied), then the other weights, then
    // its caches. `kept`: storages another model holds too.
    internal long Give(long bytes, HashSet<Storage> kept, out long copied)
    {
        copied = 0;
        long most = Spare, given = 0;
        bytes = Math.Min(bytes, most);
        if (bytes <= 0)
        {
            return 0;
        }

        var offload = Device.Backend.Offload;
        var mine = Storages().Where(s => !s.Storage.Evicted && s.Storage.PendingViews is null && !kept.Contains(s.Storage) && offload?.IsOffloaded(s.Storage) != true)
            .OrderBy(s => !s.Frozen ? 2 : s.Storage.Copy is { Holds: true } ? 0 : 1).ToList();
        foreach (var (storage, frozen) in mine)
        {
            if (given >= bytes)
            {
                break;
            }

            if (given + storage.ByteLength > most)
            {
                continue;                                                  // it would leave less than the model keeps
            }

            long one = HostCopy.Give(storage, frozen, GradientPasses, this, out long down);
            if (one > 0)
            {
                _away.Add(storage);
                given += one;
                copied += down;
            }
        }

        if (given > 0)
        {
            AwayBytes += given;
            Given += given;
            foreach (var weak in _held)
            {
                if (weak.TryGetTarget(out var memory))
                {
                    memory.StoragesMoved();                                // a step recorded on it reads the addresses given up, of the weights too
                }
            }
        }

        return given;
    }

    // Takes everything back; what does not fit stays away (its values safe) and the device's refusal is thrown.
    internal long TakeBack(bool keepCopies)
    {
        long taken = 0;
        int at = 0;
        try
        {
            for (; at < _away.Count; at++)
            {
                var storage = _away[at];
                long bytes = HostCopy.TakeBack(storage, keepCopies, this);
                taken += bytes;
                AwayBytes -= storage.ByteLength;                           // back, or gone with what held it
            }
        }
        finally
        {
            _away.RemoveRange(0, at);
            AwayBytes = _away.Count == 0 ? 0 : Math.Max(0, AwayBytes);
            Taken += taken;
        }

        return taken;
    }

    // What of it is away is freed by its owner: a storage released meanwhile (a layer moved to the CPU) is no longer counted.
    internal void ForgetGone()
    {
        for (int i = _away.Count - 1; i >= 0; i--)
        {
            if (!_away[i].Alive || !_away[i].Evicted)
            {
                AwayBytes -= _away[i].ByteLength;
                _away.RemoveAt(i);
            }
        }

        AwayBytes = _away.Count == 0 ? 0 : Math.Max(0, AwayBytes);
    }
}

/// <summary>
/// One request of a loaded model on a shared device (<see cref="ModelShare.Open(CancellationToken)"/>). While it is open and does not rest,
/// nothing of the model leaves the device. The loop of an answer calls <see cref="Boundary"/> between its steps (one
/// field read when nobody waits), <see cref="Rest"/> before it hands a chunk to its reader and <see cref="Resume"/> after, and
/// <see cref="MakeRoom"/> when a step was refused memory.
/// </summary>
/// <example>
/// <code>
/// using var run = ModelShare.Open(model.Network, cancellation);    // null when the model shares no device
/// while (more)
/// {
///     run?.Boundary();                                             // another model may have its turn here
///     var logits = run is null ? Step() : run.Step(Step);          // withdrawn and run again when the device refused it memory
/// }
/// </code>
/// </example>
public sealed class ShareRun : IDisposable
{
    private readonly ModelShare _share;
    private readonly CancellationToken _cancellation;
    private bool _nested, _resting, _ended;
    private int _failures;

    internal ShareRun(ModelShare share, CancellationToken cancellation)
    {
        (_share, _cancellation) = (share, cancellation);
        _nested = share.IsEntered;                                         // a request inside another of the same model is part of it
        if (!_nested)
        {
            share.Room.Start(share, pass: false, cancellation, opens: true);
        }

        share.Push();
    }

    /// <summary>The model's share.</summary>
    public ModelShare Share => _share;

    /// <summary>
    /// Between two steps: when another model waits for room and this one's turn is over, it gives the room, waits for its next
    /// turn and takes its memory back. True when that happened (a step recorded before reads addresses that changed).
    /// When nobody waits, one field read.
    /// </summary>
    public bool Boundary()
    {
        _failures = 0;
        return _share.Room.SomeoneWaits && !_nested && !_resting && _share.Room.Boundary(_share, _cancellation);
    }

    /// <summary>
    /// The request goes on later (its reader has a chunk): the model runs no step until <see cref="Resume"/>, and another may use
    /// the device when that takes longer than moving would.
    /// </summary>
    public void Rest()
    {
        if (_nested || _resting || _ended)
        {
            return;
        }

        _resting = true;
        _share.Pop();
        _share.Room.Rest(_share);
    }

    /// <summary>
    /// One step of the request, run again after room was made (<see cref="MakeRoom"/>) when the device refused it memory: it must
    /// leave nothing behind when it throws (a decoding context withdraws its step by itself; what the attempt made is freed).
    /// Alone on the device it just runs (but for <see cref="ModelShare.MakesRoom"/>).
    /// </summary>
    /// <exception cref="ResourceLimitExceededException">Nothing more could be given; the message says who holds the device's memory.</exception>
    public T Step<T>(Func<T> step)
    {
        ArgumentNullException.ThrowIfNull(step);
        if (!_share.MakesRoom || ComputeGraph.IsCapturing)
        {
            return step();                                                  // a recording is made again as a whole
        }

        while (true)
        {
            try
            {
                var result = ModelShare.Attempt(step);
                _failures = 0;
                return result;
            }
            catch (ResourceLimitExceededException e)
            {
                if (!MakeRoom(e))
                {
                    _cancellation.ThrowIfCancellationRequested();
                    throw Explain(e);
                }
            }
        }
    }

    /// <summary>The request goes on, on this thread: what was given back meanwhile returns first (not for a cancelled one, which runs no step more).</summary>
    public void Resume()
    {
        if (!_resting || _ended)
        {
            return;
        }

        _share.Room.Start(_share, pass: false, _cancellation, resumes: true);
        _resting = false;
        _share.Push();
    }

    /// <summary>
    /// A step was refused memory and withdrawn: room is made for it, from models that run nothing, else waiting for those that do,
    /// else by moving layers of this model to the CPU where it can. True: run the step again. False: nothing is left to give.
    /// </summary>
    /// <param name="failure">The device's refusal.</param>
    public bool MakeRoom(ResourceLimitExceededException failure)
    {
        ArgumentNullException.ThrowIfNull(failure);
        return !_resting && !_ended && !_cancellation.IsCancellationRequested && _share.Room.MakeRoom(_share, failure.RequestedBytes, _failures++, _cancellation);
    }

    /// <summary>The refusal with who holds the device's memory said, for a step nothing more could be done for.</summary>
    public ResourceLimitExceededException Explain(ResourceLimitExceededException failure) => _share.Room.Explain(_share, failure);

    /// <summary>The request ended.</summary>
    public void Dispose()
    {
        if (_ended)
        {
            return;
        }

        _ended = true;
        if (!_resting)
        {
            _share.Pop();
        }

        if (!_nested)
        {
            _share.Room.End(_share, pass: false, resting: _resting, closes: true);
        }
    }
}
