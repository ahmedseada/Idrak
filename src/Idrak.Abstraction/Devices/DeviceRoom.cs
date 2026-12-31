// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Runtime.CompilerServices;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction.Devices;

// The loaded models of one device and its memory (ModelShare is the public face).
//
// - A model's state changes under the room's lock (Sync). Its steps run outside it: a share is Active while a thread computes
//   with it, and nothing is taken from an active share.
// - A request is admitted (Admit) once what it gave back and what its runs are expected to take are free: free memory, less
//   what other active models still expect, plus what models that run nothing give (the policy says who and how much). While
//   that is not enough and an active model could still give, it waits (Monitor.Wait gives the lock up): for the end of a
//   request, or for a step boundary of a long one whose turn is over.
// - Only a share without an active run waits, so a waiting one can always be taken from: no two wait for each other. A model
//   run inside another's step (nested: a draft model, an encoder within a step) never waits at all.
// - Expected amounts are measured (Backend.MarkMemoryPeak) and may be wrong for a request larger than any before: then the
//   device refuses an allocation. Models that run nothing give at once (Allocate, at the tensors' level: no lock of the
//   device is held there); where only running ones could, the step is withdrawn, room is made (MakeRoom) and it runs again.
//
// Lock order: Sync, then a storage's copy (HostCopy), then the device's own locks. No operation of the device calls in here;
// an allocation, whose caller may hold a lock of its own, enters for a bounded time only and is refused otherwise.
internal sealed class DeviceRoom
{
    private static readonly ConditionalWeakTable<Backend, DeviceRoom> Rooms = [];

    private readonly Device _device;
    private readonly List<WeakReference<ModelShare>> _members = [];      // weak: a model nobody disposed is still collected
    private readonly List<ModelShare> _live = [];
    private readonly List<Waiter> _waiters = [];
    private int _waiting, _count;
    private int _relieved;                                                // allocations given room since a model was admitted
    private double _downRate, _upRate;                                    // bytes a second as measured by this device's moves; 0 before
    private Timer? _idle;

    // Waiting is on Monitor pulses; this bounds one wait, so a limit the user changed meanwhile is seen too.
    private static readonly TimeSpan LongestWait = TimeSpan.FromSeconds(1);

    private sealed record Waiter(ModelShare Share, int Priority)
    {
        public long Bytes { get; set; }
    }

    private DeviceRoom(Device device) => _device = device;

    public object Sync { get; } = new();

    /// <summary>The models on the device.</summary>
    public int Count => Volatile.Read(ref _count);

    /// <summary>Whether a request waits for room (read at every step boundary, without the lock).</summary>
    public bool SomeoneWaits => Volatile.Read(ref _waiting) > 0;

    public static DeviceRoom Of(Device device) => Rooms.GetValue(device.Backend, _ => new DeviceRoom(device));

    public static IEnumerable<DeviceRoom> All(Device? device)
    {
        if (device is not null)
        {
            return device.Type == DeviceType.Cpu ? [] : [Of(device)];
        }

        return [.. Rooms.Select(r => r.Value).OrderBy(r => r._device.ToString(), StringComparer.Ordinal)];
    }

    private ISharingPolicy Policy => SharingPolicies.For(_device);

    private static double Seconds(long since) => Stopwatch.GetElapsedTime(since).TotalSeconds;

    // The models still there (the ones nobody holds anymore dropped).
    private List<ModelShare> Live()
    {
        _live.Clear();
        for (int i = 0; i < _members.Count; i++)
        {
            if (_members[i].TryGetTarget(out var share))
            {
                _live.Add(share);
            }
            else
            {
                _members.RemoveAt(i--);
            }
        }

        Volatile.Write(ref _count, _members.Count);
        return _live;
    }

    private List<ModelShare> Others(ModelShare me) => [.. Live().Where(s => !ReferenceEquals(s, me))];

    // ---------------------------------------------------------------- joining and leaving

    public void Enter(ModelShare share)
    {
        lock (Sync)
        {
            _members.Add(new WeakReference<ModelShare>(share));
            Volatile.Write(ref _count, _members.Count);
        }

        Report(share, DeviceShareAction.Joined, 0, 0, null);
    }

    public void Leave(ModelShare share)
    {
        lock (Sync)
        {
            _members.RemoveAll(w => !w.TryGetTarget(out var s) || ReferenceEquals(s, share));
            Volatile.Write(ref _count, _members.Count);
            Monitor.PulseAll(Sync);                                       // its room is free
        }

        _device.Backend.ReleaseCachedMemory();
        Report(share, DeviceShareAction.Left, share.HeldBytes, 0, null);
    }

    // ---------------------------------------------------------------- what an app sees

    public void States(List<ModelShareState> states)
    {
        lock (Sync)
        {
            foreach (var share in Live())
            {
                states.Add(StateOf(share));
            }
        }
    }

    public ModelShareState StateOf(ModelShare share)
    {
        if (share.Active == 0)
        {
            share.Recount();
        }

        return StateOf(share, share.Active > 0 ? 0 : share.Spare) with { HostBytes = share.Active > 0 ? 0 : share.HostBytes() };
    }

    private static ModelShareState StateOf(ModelShare share, long canGive) => new(share.Id, share.Name, share.Device,
        share.WaitingNow ? ShareActivity.Waiting : share.Active > 0 ? share.Loading ? ShareActivity.Loading : ShareActivity.Running : share.OpenRuns > 0 ? ShareActivity.Resting : ShareActivity.Idle,
        share.Options.Priority, share.DeviceBytes, share.AwayBytes, canGive, share.Expected, 0,
        share.Active > 0 || share.OpenRuns > 0 ? TimeSpan.Zero : Stopwatch.GetElapsedTime(share.LastEnd), share.Requests, share.Given, share.Taken, share.Waited);

    // ---------------------------------------------------------------- allocations

    /// <summary>
    /// A tensor's memory on <paramref name="device"/> (of elements of <paramref name="type"/>, float32 when null). What the device
    /// refuses is asked of loaded models that run nothing first, for a step of a model and for work outside them alike.
    /// </summary>
    /// <exception cref="ResourceLimitExceededException">Nobody has anything to give.</exception>
    public static Storage Allocate(Device device, ElementType? type, int size, bool zeroed)
    {
        for (int refusals = 0; ; refusals++)
        {
            try
            {
                return type is null ? device.Backend.Allocate(size, zeroed) : device.Backend.Allocate(type, size, zeroed);
            }
            catch (ResourceLimitExceededException e)
            {
                // In the handler, not a filter: the device's own locks are given up by now.
                if (device.Type == DeviceType.Cpu || ComputeGraph.IsCapturing || !Rooms.TryGetValue(device.Backend, out var room) || !room.Relieve(e.RequestedBytes, refusals))
                {
                    throw;
                }
            }
        }
    }

    // Models that run nothing give `requested` bytes, more at each refusal within a run; false when none has anything.
    private bool Relieve(long requested, int refusals)
    {
        var me = ModelShare.InnermostIn(this);
        if (Count <= (me is null ? 0 : 1) || !Monitor.TryEnter(Sync, LongestWait * 10))
        {
            return false;
        }

        try
        {
            if (MadeMeanwhile(requested, refusals))
            {
                return true;
            }

            var others = Live().Where(s => !ReferenceEquals(s, me)).ToList();
            var idle = others.Where(o => o.Active == 0).ToList();
            idle.ForEach(o => o.Recount());
            var givers = me is null ? idle : Givers(me, out _);
            givers = givers.Exists(g => g.Spare > 0) ? givers : idle;      // one that only rests gives before a step fails
            long bytes = Math.Max(requested, 1);
            if (me is not null)
            {
                bytes = Math.Max(bytes, bytes << Math.Min(_relieved++, 20));
                if (others.Count == idle.Count)
                {
                    // It runs alone: what the others do not hold is its own, and its next request asks for it at once.
                    long used = _device.Backend.GetMemoryUsage().InUse - others.Sum(o => o.DeviceBytes) + requested;
                    (me.Expected, me.Beside, me.Estimated) = (Math.Max(me.Expected, used), Math.Max(me.Beside, used - me.WeightBytes), false);
                }
            }

            return TakeFrom(me, bytes, givers) > 0;
        }
        finally
        {
            Monitor.Exit(Sync);
        }
    }

    // Whether what was refused is free by now: another thread made room between the refusal and this one's turn at the lock.
    // Believed a few times only: memory free in pieces is refused again.
    private bool MadeMeanwhile(long requested, int refusals) => refusals < 4 && requested > 0 && _device.Backend.AvailableMemory() >= requested;

    // ---------------------------------------------------------------- runs

    /// <summary>A run of <paramref name="me"/> begins on this thread (or goes on after a rest): admitted, its memory on the device.</summary>
    /// <param name="me">The model.</param>
    /// <param name="pass">One pass alone (a module's forward), which may be one of a series, instead of a request its caller opened.</param>
    /// <param name="token">Stops waiting.</param>
    /// <param name="opens">A request opens (it is counted, and its turn begins).</param>
    /// <param name="resumes">A request goes on: when it was cancelled it ends by itself, without its memory.</param>
    public void Start(ModelShare me, bool pass, CancellationToken token, bool opens = false, bool resumes = false)
    {
        bool nested = ModelShare.InsideAny;
        lock (Sync)
        {
            if (opens)
            {
                me.OpenRuns++;
            }

            try
            {
                me.Requests += opens || pass ? 1 : 0;
                if (me.Active == 0)
                {
                    if (_waiters.Count == 0 && me.AwayBytes == 0 && Count <= 1)
                    {
                        me.TurnStart = Stopwatch.GetTimestamp();           // alone: nothing to count or to give
                    }
                    else
                    {
                        me.Recount();                                      // nothing of it runs: its networks and caches can be read
                        bool fresh = !resumes && Seconds(me.LastEnd) > MoveSeconds(me.Spare, me.Spare);    // not one of a series of passes
                        if (fresh || (opens && _waiters.Count == 0))
                        {
                            me.TurnStart = Stopwatch.GetTimestamp();
                        }

                        if (_waiters.Count > 0 && !nested)
                        {
                            HandOver(me, token, begins: opens || fresh);   // requests one after another: whoever waits goes first
                        }
                    }
                }

                Admit(me, token, nested, goesOn: resumes);
            }
            catch (OperationCanceledException) when (resumes && token.IsCancellationRequested)
            {
                // Cancelled while it waited: it runs no step more, so what is away stays away.
            }
            catch
            {
                me.OpenRuns -= opens ? 1 : 0;
                Monitor.PulseAll(Sync);
                throw;
            }

            if (me.Active++ == 0 && !me.Measuring)
            {
                Mark(me);
            }

            _relieved = 0;
        }
    }

    /// <summary>A run of <paramref name="me"/> ended (or, resting, its request closes).</summary>
    public void End(ModelShare me, bool pass, bool resting = false, bool closes = false)
    {
        lock (Sync)
        {
            if (!resting)
            {
                me.Active--;
                (me.LastEnd, me.LastThread, me.LastWasPass) = (Stopwatch.GetTimestamp(), Environment.CurrentManagedThreadId, pass);
            }

            if (closes)
            {
                me.OpenRuns--;
            }

            if (me.Active == 0)
            {
                if (Count > 1 || me.Measuring)
                {
                    me.Recount();
                }

                if (me.OpenRuns == 0)
                {
                    Measured(me);
                }

                if (ComputeResources.SharingIdleRelease is { } idle)
                {
                    (_idle ??= new Timer(static room => ((DeviceRoom)room!).IdlePassed(), this, Timeout.Infinite, Timeout.Infinite)).Change(idle, Timeout.InfiniteTimeSpan);
                }
            }

            if (_waiters.Count > 0)
            {
                Monitor.PulseAll(Sync);
            }
        }
    }

    /// <summary>The request of <paramref name="me"/> rests between two steps.</summary>
    public void Rest(ModelShare me)
    {
        lock (Sync)
        {
            me.Active--;
            (me.LastEnd, me.LastThread, me.LastWasPass) = (Stopwatch.GetTimestamp(), Environment.CurrentManagedThreadId, false);
            if (_waiters.Count > 0)
            {
                me.Recount();
                Monitor.PulseAll(Sync);
            }
        }
    }

    /// <summary>A step boundary of <paramref name="me"/> while someone waits: its turn may be over. True when its memory moved.</summary>
    public bool Boundary(ModelShare me, CancellationToken token)
    {
        lock (Sync)
        {
            if (_waiters.Count == 0)
            {
                return false;
            }

            long moved = me.Given;
            me.Active--;                                                   // its memory goes once every request of it stands between steps
            (me.LastEnd, me.LastThread, me.LastWasPass) = (Stopwatch.GetTimestamp(), Environment.CurrentManagedThreadId, false);
            try
            {
                if (me.Active == 0)
                {
                    me.Recount();
                }

                if (HandOver(me, token, begins: false))
                {
                    Admit(me, token, nested: false);
                    me.TurnStart = Stopwatch.GetTimestamp();
                }
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
                // The answer ends here: nothing more is computed, so what is away stays away.
            }
            finally
            {
                me.Active++;
            }

            return me.Given != moved;
        }
    }

    // Under the lock, this request of `me` between two steps: when a model waits for what this one holds, and this one's turn is
    // over, lets it go first. A request that only begins gives way at once where that is all the waiting one needs: requests
    // that follow each other without a pause would keep it waiting for good.
    private bool HandOver(ModelShare me, CancellationToken token, bool begins)
    {
        if (_waiters.Find(w => !ReferenceEquals(w.Share, me)) is not { } first || me.Spare <= 0)
        {
            return false;
        }

        var mine = StateOf(me, me.Spare) with { Activity = ShareActivity.Running };
        var need = Need(first.Share, first.Bytes, [mine]);
        bool goesFirst = begins && me.Active == 0 && first.Priority >= me.Options.Priority && Promised(first.Share, first.Bytes, [.. Givers(first.Share, out _), me]) >= first.Bytes;
        if (!goesFirst && (Policy.Turn(mine, need) is not { } turn || Stopwatch.GetElapsedTime(me.TurnStart) < turn || !Counts(me, first)))
        {
            return false;
        }

        me.Paused = true;
        long start = Stopwatch.GetTimestamp();
        using var stop = token.CanBeCanceled ? token.Register(Pulse) : default;
        try
        {
            Monitor.PulseAll(Sync);
            while (_waiters.Contains(first) && !token.IsCancellationRequested)
            {
                Monitor.Wait(Sync, LongestWait);
            }
        }
        finally
        {
            me.Paused = false;
        }

        Report(me, DeviceShareAction.Paused, 0, start, first.Share.Name);
        token.ThrowIfCancellationRequested();
        return true;
    }

    // Whether the policy would take from `me` for `waiter`: pausing it helps.
    private bool Counts(ModelShare me, Waiter waiter)
    {
        var states = Others(waiter.Share).Where(o => o.Spare > 0).Select(o => StateOf(o, o.Spare)).ToList();
        foreach (var gift in Policy.Choose(Need(waiter.Share, waiter.Bytes, states)))
        {
            if (gift.Model.Id == me.Id && gift.Bytes > 0)
            {
                return true;
            }
        }

        return false;
    }

    private void Pulse()
    {
        lock (Sync)
        {
            Monitor.PulseAll(Sync);
        }
    }

    // Under the lock: returns once what `me` gave back is on the device again and the room its run expects is there, or
    // nothing more can be had. A request that goes on (`goesOn`) with its memory still there is within its turn: it waits behind
    // nobody, or whoever waits would take everything it has just brought back.
    private void Admit(ModelShare me, CancellationToken token, bool nested, bool goesOn = false)
    {
        me.ForgetGone();
        if (me.AwayBytes == 0 && (me.Active > 0 || Count <= 1))
        {
            return;                                                        // alone, or running already
        }

        Waiter? waiter = null;
        long start = 0;
        int refusals = 0;
        CancellationTokenRegistration stop = default;
        try
        {
            while (true)
            {
                if (me.AwayBytes == 0 && me.Active > 0)
                {
                    return;                                                // another thread's run of the model brought it back
                }

                long need = me.AwayBytes + Extra(me);
                if (need <= 0)
                {
                    return;
                }

                if (Unreserved(me) is not { } free)
                {
                    if (Back())                                            // the device reports nothing: only its refusals tell
                    {
                        break;
                    }

                    continue;
                }

                bool first = nested || (goesOn && me.AwayBytes == 0) || (waiter is null ? !_waiters.Exists(w => w.Priority >= me.Options.Priority) : ReferenceEquals(_waiters[0], waiter));
                if (free >= need)
                {
                    if (Back())
                    {
                        break;
                    }

                    continue;
                }

                bool more = false;
                if (first)
                {
                    var givers = Givers(me, out double due);
                    long ready = Promised(me, need - free, givers);
                    more = !nested && Policy.Waits && Promised(me, need - free, null) > ready;
                    if (free + ready >= need || !more)
                    {
                        TakeFrom(me, need - free, givers);
                        if (Back())
                        {
                            break;
                        }

                        continue;
                    }

                    waiter ??= Queue(me);
                    waiter.Bytes = need - free;
                    Wait(me, ref start, ref stop, token, due);
                    continue;
                }

                waiter ??= Queue(me);
                waiter.Bytes = need - free;
                Wait(me, ref start, ref stop, token, double.PositiveInfinity);
            }
        }
        finally
        {
            stop.Dispose();
            me.WaitingNow = false;
            if (waiter is not null)
            {
                _waiters.Remove(waiter);
                Volatile.Write(ref _waiting, _waiters.Count);
                var waited = Stopwatch.GetElapsedTime(start);
                me.Waited += waited;
                Monitor.PulseAll(Sync);                                    // whoever gave way to it, and the next in line
                Report(me, DeviceShareAction.Waited, 0, start, null);
            }

            me.TurnStart = waiter is not null ? Stopwatch.GetTimestamp() : me.TurnStart;
        }

        // Its memory brought back into the room counted on. A running model may have taken more than was known of it (its first
        // request) and end soon, one that rests may give soon: refused, `me` waits for them, a short while only where what they
        // could give is not enough. False when it waited: the room is counted again.
        bool Back()
        {
            Givers(me, out double due);
            bool soon = !nested && Policy.Waits && (!double.IsPositiveInfinity(due) || Others(me).Exists(o => o.Active > 0))
                && refusals < ((_device.Backend.AvailableMemory() ?? 0) + Promised(me, long.MaxValue / 4, null) >= me.AwayBytes ? 60 : 4);
            if (Return(me, last: !soon))
            {
                return true;
            }

            refusals++;
            waiter ??= Queue(me);
            waiter.Bytes = Math.Max(1, me.AwayBytes);
            Givers(me, out due);
            Wait(me, ref start, ref stop, token, due);
            return false;
        }
    }

    // In line behind those of its priority or higher.
    private Waiter Queue(ModelShare me)
    {
        var waiter = new Waiter(me, me.Options.Priority);
        int at = _waiters.FindIndex(w => w.Priority < waiter.Priority);
        _waiters.Insert(at < 0 ? _waiters.Count : at, waiter);
        Volatile.Write(ref _waiting, _waiters.Count);
        return waiter;
    }

    // One wait: until something changed, or until the first model that only rests may be taken from.
    private void Wait(ModelShare me, ref long start, ref CancellationTokenRegistration stop, CancellationToken token, double due)
    {
        if (start == 0)
        {
            start = Stopwatch.GetTimestamp();
            stop = token.CanBeCanceled ? token.Register(Pulse) : default;
            Monitor.PulseAll(Sync);
        }

        token.ThrowIfCancellationRequested();
        me.WaitingNow = true;
        double most = LongestWait.TotalMilliseconds;
        Monitor.Wait(Sync, (int)Math.Clamp(Math.Ceiling(due * 1000), 1, most));
        me.WaitingNow = false;
        token.ThrowIfCancellationRequested();
    }

    // ---------------------------------------------------------------- the figures (under the lock)

    // What a run of the model takes beside what it holds.
    private static long Extra(ModelShare share) => Math.Max(0, share.Expected - share.HeldBytes);

    // Free memory for `me`: less what the other active models still expect, within the most it may hold. Null: not reported.
    private long? Unreserved(ModelShare me)
    {
        if (_device.Backend.AvailableMemory() is not { } free)
        {
            return null;
        }

        foreach (var other in Live())
        {
            free -= !ReferenceEquals(other, me) && other.Active > 0 ? Extra(other) : 0;
        }

        return Math.Max(0, me.Options.MostBytes is { } most ? Math.Min(free, most - me.DeviceBytes) : free);
    }

    // The bytes `me` may count on: free, and what the others would give (all: at their next step boundary too).
    public long? Potential(ModelShare me, bool all)
    {
        if (_device.Backend.AvailableMemory() is not { } free)
        {
            return null;
        }

        if (!all)
        {
            free = Unreserved(me) ?? free;
        }

        long others = Count <= 1 ? 0 : Promised(me, long.MaxValue / 4, all ? null : Givers(me, out _));
        free += others;
        return Math.Max(0, me.Options.MostBytes is { } most ? Math.Min(free, most - me.DeviceBytes) : free);
    }

    private ShareNeed Need(ModelShare? me, long bytes, IReadOnlyList<ModelShareState> givers) =>
        new(me is null ? Outside() : StateOf(me, 0), bytes, givers, TimeSpan.FromSeconds(MoveSeconds(bytes, me?.AwayBytes ?? 0)));

    // Work on the device that belongs to no loaded model, as a policy sees it.
    private ModelShareState Outside() => new(0, "work outside the loaded models", _device, ShareActivity.Running, 0, 0, 0, 0, 0, 0, TimeSpan.Zero, 0, 0, 0, TimeSpan.Zero);

    // What the policy would take for `me` from `givers` (every other model, as if it ran nothing, when null).
    private long Promised(ModelShare me, long bytes, List<ModelShare>? givers)
    {
        givers ??= Others(me);
        long most = 0, spare = 0;
        var states = new List<ModelShareState>(givers.Count);
        foreach (var giver in givers)
        {
            if (giver.Spare is > 0 and var can)
            {
                states.Add(StateOf(giver, can));
                spare += can;
            }
        }

        if (states.Count == 0)
        {
            return 0;
        }

        foreach (var gift in Policy.Choose(Need(me, bytes, states)))
        {
            most += Math.Clamp(gift.Bytes, 0, states.Find(s => s.Id == gift.Model.Id)?.CanGiveBytes ?? 0);
        }

        return Math.Min(most, spare);
    }

    // The other models that can be taken from now, and the seconds until the next one that only rests can be.
    private List<ModelShare> Givers(ModelShare me, out double due)
    {
        due = double.PositiveInfinity;
        var givers = new List<ModelShare>();
        foreach (var other in Others(me))
        {
            if (other.Active > 0)
            {
                continue;
            }

            other.Recount();
            if (other.Spare <= 0)
            {
                continue;
            }

            // Between the steps of an open request, or after a pass that may be one of a series: it is likely to go on at
            // once, so it is left alone for as long as moving it would take. Not when this very thread ran it last: it cannot go on meanwhile.
            double left = other.Paused || other.WaitingNow || other.LastThread == Environment.CurrentManagedThreadId || (other.OpenRuns == 0 && !other.LastWasPass) ? 0
                : MoveSeconds(other.Spare, other.Spare) - Seconds(other.LastEnd);
            if (left <= 0)
            {
                givers.Add(other);
            }
            else
            {
                due = Math.Min(due, left);
            }
        }

        return givers;
    }

    // Seconds the moves take at the rates this device's moves showed; 0 before one was measured.
    private double MoveSeconds(long down, long up) => (_downRate > 0 ? down / _downRate : 0) + (_upRate > 0 ? up / _upRate : 0);

    private static void Rate(ref double rate, long bytes, double seconds)
    {
        if (bytes >= 1 << 20 && seconds > 0)
        {
            double now = bytes / seconds;
            rate = rate == 0 ? now : (rate + now) / 2;
        }
    }

    // ---------------------------------------------------------------- moving (under the lock)

    private long TakeFrom(ModelShare? me, long bytes, List<ModelShare> givers)
    {
        long taken = 0;
        var states = givers.Where(g => g.Active == 0 && g.Spare > 0).Select(g => StateOf(g, g.Spare)).ToList();
        if (bytes <= 0 || states.Count == 0)
        {
            return 0;
        }

        foreach (var gift in Policy.Choose(Need(me, bytes, states)))
        {
            var giver = givers.Find(g => g.Id == gift.Model.Id);
            taken += giver is null || gift.Bytes <= 0 ? 0 : Give(giver, gift.Bytes, me?.Name);
        }

        return taken;
    }

    /// <summary><paramref name="giver"/>, which runs nothing, gives up to <paramref name="bytes"/> back.</summary>
    public long Give(ModelShare giver, long bytes, string? to)
    {
        long start = Stopwatch.GetTimestamp();
        giver.Recount();
        var kept = new HashSet<Storage>(ReferenceEqualityComparer.Instance);
        foreach (var other in Others(giver))
        {
            if (other.Active == 0)
            {
                kept.UnionWith(other.Storages().Select(s => s.Storage));   // a tensor two models share stays with both
            }
        }

        // What the measured run took so far is kept apart: the device's use falls by what is given, and its peak starts again.
        var measured = Live().Find(s => s.Measuring);
        long before = 0;
        if (measured is not null)
        {
            measured.TookAtMost = Math.Max(measured.TookAtMost, (_device.Backend.MemoryPeakSinceMark() ?? 0) - measured.InUseAtMark);
            before = _device.Backend.GetMemoryUsage().InUse;
        }

        long given = giver.Give(bytes, kept, out long copied);
        if (measured is not null)
        {
            measured.InUseAtMark -= before - _device.Backend.GetMemoryUsage().InUse;
            _device.Backend.MarkMemoryPeak();
        }

        if (given > 0)
        {
            Rate(ref _downRate, copied, Seconds(start));
            Report(giver, DeviceShareAction.GaveBack, given, start, to);
        }

        return given;
    }

    // Takes back what `me` gave. Where there is no room, more is taken from the others; then, `last`, a decoder that can compute
    // elsewhere leaves out what has none and another is refused; else false: what is not back stays away.
    private bool Return(ModelShare me, bool last)
    {
        if (me.AwayBytes == 0)
        {
            return true;
        }

        long start = Stopwatch.GetTimestamp(), before = me.Taken;
        bool emptied = false;
        while (me.AwayBytes > 0)
        {
            // Known not to fit: nothing is brought back only to leave again.
            if (_device.Backend.AvailableMemory() is { } free && free < me.AwayBytes)
            {
                long missing = me.AwayBytes - free;
                if (TakeFrom(me, missing, Givers(me, out _)) > 0 || (last && me.Shrink is { } shrink && Shrunk(me, shrink, missing) > 0))
                {
                    continue;
                }

                if (!last)
                {
                    break;
                }
            }

            try
            {
                me.TakeBack(KeepsCopies());
            }
            catch (ResourceLimitExceededException e)
            {
                // Free in all but not in one piece, or less free than reported: more is taken, then the pool is emptied.
                long wanted = Math.Max(me.AwayBytes, e.RequestedBytes);
                if (TakeFrom(me, wanted, Givers(me, out _)) > 0)
                {
                    continue;
                }

                if (!emptied)
                {
                    emptied = true;
                    _device.Backend.ReleaseCachedMemory();
                    continue;
                }

                if (!last)
                {
                    break;
                }

                if (me.Shrink is not { } less || Shrunk(me, less, wanted) <= 0)
                {
                    throw Explain(me, e);
                }
            }
        }

        if (me.Taken - before is > 0 and var taken)
        {
            _device.Backend.Synchronize();                                 // the uploads done: what they took is measured
            Rate(ref _upRate, taken, Seconds(start));
            Report(me, DeviceShareAction.TookBack, taken, start, null);
        }

        return me.AwayBytes == 0;
    }

    private long Shrunk(ModelShare me, Func<long, long> shrink, long bytes)
    {
        long start = Stopwatch.GetTimestamp(), freed = shrink(bytes);
        if (freed > 0)
        {
            me.Changed();
            me.ForgetGone();
            me.Recount();
            Report(me, DeviceShareAction.LeftDevice, freed, start, null);
        }

        return freed;
    }

    // Whether values stay in system memory once they are back: as asked, else while an eighth of the memory stays available.
    private static bool KeepsCopies() => ComputeResources.SharingHostCopies
        ?? (Device.Cpu.Backend.AvailableMemory() is not { } available || available >= GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 8);

    /// <summary>Makes sure <paramref name="bytes"/> are free for the running <paramref name="me"/>, from models that run nothing.</summary>
    public bool Free(ModelShare me, long bytes)
    {
        if (Unreserved(me) is not { } free)
        {
            return false;
        }

        return free >= bytes || (Count > 1 && free + TakeFrom(me, bytes - free, Givers(me, out _)) >= bytes);
    }

    /// <summary>
    /// A step of <paramref name="me"/> was refused <paramref name="requested"/> bytes and withdrawn. True once something
    /// changed that may let it pass: models that run nothing gave, running ones ended or gave way, or layers of it left the device.
    /// </summary>
    public bool MakeRoom(ModelShare me, long requested, int failures, CancellationToken token)
    {
        bool nested = me.InsideAnother;
        lock (Sync)
        {
            if ((Count <= 1 && me.Shrink is null) || failures > 60)
            {
                return false;
            }

            (me.Shed, me.Emptied) = failures == 0 ? (0, false) : (me.Shed, me.Emptied);
            if (MadeMeanwhile(requested, failures))
            {
                return true;
            }

            // What it takes is more than was known: what it holds, what it asked for, more at each refusal of the same step.
            long more = Math.Max(Math.Max(requested, me.HeldBytes / 64), 1) << Math.Min(failures, 24);
            more = Math.Clamp(more, 1, long.MaxValue / 8);
            bool sole = me.Active == 1;
            if (!nested)
            {
                me.Active--;                                               // between two steps: once no thread runs it, it can be taken from while it waits
            }

            if (sole && !nested)
            {
                me.Recount();
            }

            me.Expected = Math.Max(me.Expected, me.HeldBytes) + more;
            long start = Stopwatch.GetTimestamp();
            Waiter? waiter = null;
            CancellationTokenRegistration stop = default;
            long waitStart = 0;
            try
            {
                while (true)
                {
                    long missing = Math.Max(more, Extra(me) - (Unreserved(me) ?? 0));
                    var givers = Givers(me, out double due);
                    if (TakeFrom(me, missing, givers) > 0)
                    {
                        return true;
                    }

                    bool besideMe = Others(me).Exists(o => o.Active > 0) || me.Active > 0;
                    if (nested || !Policy.Waits || (Promised(me, missing, null) <= 0 && !besideMe))
                    {
                        break;                                             // nobody has anything left to give
                    }

                    if (waitStart != 0 && !besideMe && double.IsPositiveInfinity(due) && ReferenceEquals(_waiters.Find(w => ReferenceEquals(w.Share, me)), waiter))
                    {
                        return true;                                       // whoever ran beside it ended: what its steps took is free (threads of one model: one after another)
                    }

                    waiter ??= Queue(me);
                    waiter.Bytes = missing;
                    Wait(me, ref waitStart, ref stop, token, due);
                }

                // The pool serves a block from a cached one that is somewhat larger: near the limit those differences may be all
                // that is missing, so the step runs once more with blocks of its own sizes (not a load, which would start over).
                if (!me.Emptied && !me.Loading && _device.Backend.GetMemoryUsage().Cached > 0)
                {
                    me.Emptied = true;
                    _device.Backend.ReleaseCachedMemory();
                    return true;
                }

                // Its own layers last, and few: they come back at a later step, but this one computes them on the CPU. As many as
                // the refused memory takes, twice as many each time that was not enough for the same step.
                long shed = sole && me.Shrink is { } shrink ? Shrunk(me, shrink, Math.Max(Math.Max(requested, 1), 2 * me.Shed)) : 0;
                me.Shed = Math.Max(me.Shed, shed);
                return shed > 0;
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
                return false;
            }
            finally
            {
                stop.Dispose();
                me.WaitingNow = false;
                if (waiter is not null)
                {
                    _waiters.Remove(waiter);
                    Volatile.Write(ref _waiting, _waiters.Count);
                    me.Waited += Stopwatch.GetElapsedTime(waitStart);
                    Monitor.PulseAll(Sync);
                    Report(me, DeviceShareAction.Waited, 0, start, null);
                }

                if (!nested)
                {
                    try
                    {
                        if (me.AwayBytes > 0 && !token.IsCancellationRequested)
                        {
                            Admit(me, CancellationToken.None, nested);     // what was taken while it waited returns
                        }
                    }
                    finally
                    {
                        me.Active++;
                    }
                }
            }
        }
    }

    /// <summary>The device's refusal with who holds its memory, when more than one model is loaded there.</summary>
    public ResourceLimitExceededException Explain(ModelShare me, ResourceLimitExceededException e)
    {
        if (Count <= 1 || e.InnerException is ResourceLimitExceededException)
        {
            return e;
        }

        var states = new List<ModelShareState>();
        States(states);
        string holders = string.Join("; ", states.Select(s => s.Id == me.Id ? $"{s} (this one)"
            : $"{s}{(Find(s.Id) is { Options.Keep: true } ? " (kept)" : "")}"));
        return new ResourceLimitExceededException($"{me.Name} has no room on {_device}, shared by policy '{SharingPolicies.NameFor(_device)}': {e.Message} "
            + $"The models there: {holders}. Unload one, lower what a kept model holds (ShareOptions.Keep, LeastBytes), or load this one with fewer layers on the device.", e)
        {
            RequestedBytes = e.RequestedBytes,
        };
    }

    private ModelShare? Find(long id)
    {
        lock (Sync)
        {
            return Live().Find(s => s.Id == id);
        }
    }

    // ---------------------------------------------------------------- measuring what a run takes

    // The run of `me` starts with nobody else's: the device's peak from here on is its own.
    private void Mark(ModelShare me)
    {
        bool alone = true;
        foreach (var other in Live())
        {
            alone &= ReferenceEquals(other, me) || other.Active == 0;
            if (!ReferenceEquals(other, me))
            {
                other.Measuring = false;                                   // it runs beside this one now
            }
        }

        if (alone && !me.Loading)
        {
            _device.Backend.MarkMemoryPeak();
            (me.InUseAtMark, me.HeldAtMark, me.WeightsAtMark, me.TookAtMost, me.Measuring) = (_device.Backend.GetMemoryUsage().InUse, me.HeldBytes, me.WeightBytes, 0, true);
        }
    }

    // A request ended that ran alone throughout: what it held and took at its peak is what the next is expected to take; a
    // smaller one lowers that step by step.
    private void Measured(ModelShare me)
    {
        if (!me.Measuring)
        {
            return;
        }

        me.Measuring = false;
        if (_device.Backend.MemoryPeakSinceMark() is { } peak)
        {
            long took = Math.Max(me.HeldBytes, me.HeldAtMark + Math.Max(me.TookAtMost, peak - me.InUseAtMark));
            me.Expected = me.Estimated || took >= me.Expected ? took : me.Expected - (me.Expected - took) / 4;
            me.Estimated = false;
            long beside = Math.Max(0, took - Math.Max(me.WeightBytes, me.WeightsAtMark));
            me.Beside = Math.Max(beside, me.Beside - (me.Beside - beside) / 4);
        }
    }

    /// <summary>What <paramref name="me"/>'s run has yet to take beside its weights, as earlier ones were measured; null before.</summary>
    public long? WorkLeft(ModelShare me)
    {
        lock (Sync)
        {
            if (me.Expected == 0 || me.Estimated)
            {
                return null;
            }

            me.Recount();
            long taken = me.Measuring ? me.HeldAtMark + _device.Backend.GetMemoryUsage().InUse - me.InUseAtMark - me.WeightBytes : me.ContextBytes;
            return Math.Max(0, me.Beside - Math.Max(0, taken));
        }
    }

    // ---------------------------------------------------------------- models nobody asks

    /// <summary>The models that ran nothing for <paramref name="time"/> give everything their options let go, to the driver.</summary>
    public long GiveBackIdle(TimeSpan time) => GiveBackIdle(time, out _);

    // `next`: until the next one will have run nothing for that long, null when none is left. Read from the same clock as what is
    // given: a timer a moment early would else find nothing to give and, a moment later, nobody to wait for.
    private long GiveBackIdle(TimeSpan time, out TimeSpan? next)
    {
        long given = 0;
        next = null;
        lock (Sync)
        {
            foreach (var share in Live().ToArray())
            {
                if (share.Active != 0 || share.OpenRuns != 0)
                {
                    continue;
                }

                var left = time - Stopwatch.GetElapsedTime(share.LastEnd);
                if (left <= TimeSpan.Zero)
                {
                    given += Give(share, long.MaxValue, null);
                }
                else if (share.Spare > 0 && !(next < left))
                {
                    next = left;
                }
            }
        }

        if (given > 0)
        {
            _device.Backend.ReleaseCachedMemory();
        }

        return given;
    }

    private void IdlePassed()
    {
        if (ComputeResources.SharingIdleRelease is { } idle)
        {
            GiveBackIdle(idle, out var next);
            if (next is { } left)
            {
                lock (Sync)
                {
                    _idle?.Change(left + TimeSpan.FromMilliseconds(1), Timeout.InfiniteTimeSpan);    // a request that ended later, or this timer early
                }
            }
        }
    }

    // ---------------------------------------------------------------- telling

    private static void Report(ModelShare share, DeviceShareAction action, long bytes, long start, string? other)
    {
        if (Telemetry.IsEnabled(TelemetryLevel.Sharing))
        {
            Telemetry.DeviceShare(new DeviceShareEvent(share.Device.ToString(), share.Name, action, bytes, start == 0 ? TimeSpan.Zero : Stopwatch.GetElapsedTime(start), other,
                share.DeviceBytes, share.AwayBytes));
        }
    }
}
