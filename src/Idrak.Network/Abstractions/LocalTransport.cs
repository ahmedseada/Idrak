// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Diagnostics;
using System.Threading.Channels;

namespace Idrak.Networking.Abstractions;

/// <summary>
/// The ranks of one group inside one process (plan 23, phase C5: devices of one machine driven by one process): they meet
/// by name (<see cref="ClusterOptions.RunId"/>, else the coordinator), each frame is handed to the receiving rank's queue
/// by a call (a copy into a pooled buffer), and device memory is handed over for the receiver to copy
/// (<see cref="IDeviceTransport"/>).
/// </summary>
internal abstract class LocalTransport : FramedTransport, IDeviceTransport
{
    // The groups whose ranks are joining, by name, walked in order under the list's lock (a few at a time).
    private static readonly List<(string Name, LocalHub Hub)> Hubs = [];
    private readonly LocalHub _hub;
    private readonly PeerTable<Channel<Handoff>> _handoffs;   // by sender and tag
    private readonly KeptHostArray _staging = new();           // CopyThroughHost's host array

    protected LocalTransport(string name, LocalHub hub, int rank) : base(name, rank, hub.Members.Length, hub.Options)
    {
        _hub = hub;
        _handoffs = new(hub.Members.Length);
    }

    /// <summary>Joins the group <paramref name="context"/> names, waiting for every rank up to the timeout.</summary>
    internal static T JoinGroup<T>(ClusterContext context, string transport, Func<LocalHub, int, T> create, CancellationToken cancellationToken)
        where T : LocalTransport
    {
        ArgumentNullException.ThrowIfNull(context);
        string name = transport + "|" + (context.Options.RunId ?? context.Options.Coordinator ?? "local");
        var hub = Joining(name, context);
        var me = create(hub, context.Rank);
        try
        {
            hub.Join(me, cancellationToken);
        }
        catch
        {
            me.Dispose();
            throw;
        }
        finally
        {
            if (hub.AllJoined)
            {
                Joined(name, hub);                                 // the next group of that name starts afresh
            }
        }

        return me;
    }

    // The group joining under `name`: the one made already, else a new one.
    private static LocalHub Joining(string name, ClusterContext context)
    {
        lock (Hubs)
        {
            foreach (var (joining, hub) in Hubs)
            {
                if (string.Equals(joining, name, StringComparison.Ordinal))
                {
                    return hub;
                }
            }

            var made = new LocalHub(context.Topology.WorldSize, context.Options);
            Hubs.Add((name, made));
            return made;
        }
    }

    // Every rank of `hub` joined: its name is free again (unless another group took it already).
    private static void Joined(string name, LocalHub hub)
    {
        lock (Hubs)
        {
            int at = Hubs.FindIndex(h => ReferenceEquals(h.Hub, hub) && string.Equals(h.Name, name, StringComparison.Ordinal));
            if (at >= 0)
            {
                Hubs.RemoveAt(at);
            }
        }
    }

    public void SendDevice(int to, Storage source, int count, int tag) => WaitTaken(PostDevice(to, source, count, tag), to, tag);

    public Task PostDevice(int to, Storage source, int count, int tag)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (to == Rank || (uint)to >= (uint)WorldSize)
        {
            throw new ArgumentOutOfRangeException(nameof(to), to, $"rank {Rank} reaches the other ranks of 0 to {WorldSize - 1}");
        }

        var peer = _hub.Members[to] ?? throw new InvalidOperationException($"rank {to} is not in rank {Rank}'s group");
        if (GoneReason(to) is { } reason)
        {
            throw new InvalidOperationException($"rank {Rank} cannot hand rank {to} device memory (tag {tag}): {reason}");
        }

        var handoff = new Handoff(source, count, Rank, to, tag);
        if (!peer.Handoffs(Rank, tag).Writer.TryWrite(handoff))
        {
            throw new InvalidOperationException($"rank {to} {(peer.Failure is { } failure ? $"failed: {failure}" : "left the group")} before rank {Rank} handed it device memory (tag {tag})");
        }

        return handoff.Taken;
    }

    public void WaitTaken(Task posted, int to, int tag)
    {
        ArgumentNullException.ThrowIfNull(posted);
        try
        {
            if (!posted.Wait(Timeout))
            {
                throw new TimeoutException($"rank {Rank} waited {Timeout.TotalSeconds:F0} s for rank {to} to take its device memory (tag {tag})");
            }
        }
        catch (AggregateException e) when (e.InnerException is { } inner)
        {
            throw new InvalidOperationException(inner.Message, inner);
        }
    }

    public void ReceiveDevice(int from, Storage destination, int count, int tag)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (from == Rank || (uint)from >= (uint)WorldSize)
        {
            throw new ArgumentOutOfRangeException(nameof(from), from, $"rank {Rank} reaches the other ranks of 0 to {WorldSize - 1}");
        }

        var reader = Handoffs(from, tag).Reader;
        if (!reader.TryRead(out var handoff))
        {
            using var timeout = new CancellationTokenSource(Timeout);
            try
            {
                handoff = reader.ReadAsync(timeout.Token).AsTask().GetAwaiter().GetResult();
            }
            catch (OperationCanceledException)
            {
                throw new TimeoutException($"rank {Rank} waited {Timeout.TotalSeconds:F0} s for rank {from}'s device memory (tag {tag})");
            }
            catch (ChannelClosedException)
            {
                // The peer is gone (OnPeerGone), or this rank's own transport closed: either named.
                throw GoneReason(from) is { } reason && !Disposed
                    ? new InvalidOperationException($"{reason} before handing rank {Rank} its device memory (tag {tag})")
                    : Failure is { } failure
                        ? new InvalidOperationException($"rank {Rank}'s {Name} transport is closed: this rank failed ({failure})")
                        : new ObjectDisposedException(GetType().Name);
            }
        }

        try
        {
            if (handoff.Count != count)
            {
                throw new InvalidDataException($"rank {from} handed {handoff.Count} values (tag {tag}) where rank {Rank} takes {count}");
            }

            long start = Telemetry.IsEnabled(TelemetryLevel.Network) ? Stopwatch.GetTimestamp() : 0;
            Copy(from, handoff.Source, destination, count);
            if (start != 0)
            {
                Telemetry.Transfer(new TransferCompleted(Name, from, Rank, tag, (long)count * sizeof(float), Since(start), TimeSpan.Zero));
            }
        }
        catch (Exception e)
        {
            handoff.Fail(new InvalidOperationException($"rank {Rank} could not take rank {from}'s device memory (tag {tag}): {e.Message}", e));
            throw;
        }

        handoff.Done();
    }

    /// <summary>Copies <paramref name="count"/> values of rank <paramref name="from"/>'s <paramref name="source"/> into <paramref name="destination"/>.</summary>
    protected abstract void Copy(int from, Storage source, Storage destination, int count);

    /// <summary>
    /// A copy down to host memory and up to the destination's device, the path every machine has: through the one host
    /// array this rank keeps for it at the largest exact count a copy took (<see cref="KeptHostArray"/>, rule 77), let go
    /// with the transport.
    /// </summary>
    protected void CopyThroughHost(Storage source, Storage destination, int count)
    {
        if (count == 0)
        {
            return;
        }

        var host = _staging.Take(count, out bool pooled);
        try
        {
            source.Backend.DownloadRange(source, 0, host.AsSpan(0, count));
            destination.Backend.Upload(host.AsSpan(0, count), destination);
            destination.Backend.Synchronize();
        }
        finally
        {
            _staging.Give(host, pooled);
        }
    }

    /// <summary>The group this rank is in.</summary>
    protected LocalHub Hub => _hub;

    protected override void WriteFrame(int to, in WireHeader header, ReadOnlySpan<byte> payload)
    {
        var peer = _hub.Members[to] ?? throw new InvalidOperationException($"rank {to} is not in rank {Rank}'s group");
        var buffer = ArrayPool<byte>.Shared.Rent(Math.Max(1, payload.Length));
        payload.CopyTo(buffer);
        peer.Arrived(Rank, header, buffer, payload.Length, TimeSpan.Zero);
    }

    protected override void CloseCarriers()
    {
        foreach (var (_, channel) in _handoffs.All())
        {
            channel.Writer.TryComplete();
            while (channel.Reader.TryRead(out var left))
            {
                left.Abandon(Failure);                             // its sender stops waiting at once, told why when this rank failed
            }
        }

        _staging.Clear();                                          // the host copies' array goes with the transport
    }

    // A peer gone: its handoffs to this rank end, so a receive waiting for its device memory ends naming why. One it left
    // untaken is dropped, not copied: a rank that leaves waits until its handoffs are taken, so only a failed rank leaves
    // one, and its memory may be gone with it.
    protected override void OnPeerGone(int peer)
    {
        for (int pass = 0; pass < 2; pass++)                       // twice: a channel made while the first pass ran
        {
            foreach (var channel in _handoffs.Of(peer))
            {
                channel.Writer.TryComplete();
                while (channel.Reader.TryRead(out var left))
                {
                    left.Fail(new InvalidOperationException($"{GoneReason(peer)}: its device memory was not taken"));
                }
            }
        }
    }

    private Channel<Handoff> Handoffs(int from, int tag) =>
        _handoffs.GetOrAdd(from, tag, static (peer, self) =>
        {
            var channel = Channel.CreateUnbounded<Handoff>(new UnboundedChannelOptions { SingleReader = false, SingleWriter = false });
            if (self.GoneReason(peer) is not null)
            {
                channel.Writer.TryComplete();                      // made after its sender was gone: a receive ends at once
            }

            return channel;
        }, this);

    /// <summary>One rank's device memory handed to another, and the receiver's word that it was copied.</summary>
    private sealed class Handoff(Storage source, int count, int from, int to, int tag)
    {
        private readonly TaskCompletionSource _taken = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Storage Source { get; } = source;

        public int Count { get; } = count;

        public Task Taken => _taken.Task;

        public void Done() => _taken.TrySetResult();

        public void Fail(Exception error) => _taken.TrySetException(error);

        // The receiver is gone with the handoff unread: it left, or it failed with `failure`.
        public void Abandon(string? failure) => _taken.TrySetException(new InvalidOperationException(
            $"rank {to} {(failure is null ? "left the group" : $"failed: {failure}")} before it took rank {from}'s device memory (tag {tag})"));
    }
}

/// <summary>The ranks of one in-process group, and the pairs whose fallback was already reported.</summary>
internal sealed class LocalHub(int world, ClusterOptions options)
{
    private readonly object _gate = new();
    private int _joined;

    public LocalTransport?[] Members { get; } = new LocalTransport?[world];

    public ClusterOptions Options { get; } = options;

    public TimeSpan Timeout => Options.Timeout;

    // Whether a pair's fallback (lower rank · ranks + higher) was reported: each set once, with Interlocked.
    private readonly int[] _reported = new int[world * world];

    // True the first time it is asked for the pair (a, b), lower rank first.
    public bool FirstReport(int a, int b) => Interlocked.Exchange(ref _reported[(a * Members.Length) + b], 1) == 0;

    public bool AllJoined
    {
        get
        {
            lock (_gate)
            {
                return _joined == Members.Length;
            }
        }
    }

    public void Join(LocalTransport rank, CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            if (Members[rank.Rank] is not null)
            {
                throw new InvalidOperationException($"Rank {rank.Rank} joined the in-process group twice.");
            }

            Members[rank.Rank] = rank;
            _joined++;
            Monitor.PulseAll(_gate);
            long deadline = Stopwatch.GetTimestamp() + (long)(Timeout.TotalSeconds * Stopwatch.Frequency);
            while (_joined < Members.Length)
            {
                cancellationToken.ThrowIfCancellationRequested();
                long left = deadline - Stopwatch.GetTimestamp();
                if (left <= 0)
                {
                    Members[rank.Rank] = null;
                    _joined--;
                    var missing = Enumerable.Range(0, Members.Length).Where(r => Members[r] is null);
                    throw new TimeoutException($"rank {rank.Rank} waited {Timeout.TotalSeconds:F0} s for rank(s) {string.Join(", ", missing)} to join");
                }

                Monitor.Wait(_gate, TimeSpan.FromSeconds(Math.Min(1, left / (double)Stopwatch.Frequency)));
            }
        }
    }
}
