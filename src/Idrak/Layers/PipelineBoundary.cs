// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Cluster;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// The edge between two stages of a pipeline, as a module of the stage on one side of it. At the end
/// of a stage (<see cref="Sends"/>) its forward pass sends the activation to the next stage and its backward pass receives
/// that activation's gradient back; at the start of a stage it receives the activation and its backward pass sends the
/// gradient. Both are an <see cref="Autograd.Function"/>, so a stage's backward pass reaches the boundary like any other
/// operation, and the micro-batch (<see cref="MicroBatch"/>) keeps the messages of micro-batches in flight apart. Without
/// autograd, the first stage's boundary runs generation: its cached forward sends the hidden state and the decoding
/// context's position down the stages (each keeping its own key/value cache) and returns the last stage's logits. Values
/// travel as float32 through host memory over any <see cref="ITransport"/>, tags 0 and up (the collectives use negative ones),
/// or device to device over a transport that hands device memory over (<see cref="IDeviceTransport"/>: the
/// shape still travels as bytes, the values are copied by the receiver straight from the sender's storage).
/// </summary>
public sealed class PipelineBoundary : Module, ICachedModule, IHostRoundTrip
{
    // Tags: each kind of message a range of its own; a micro-batch m takes two tags (its header, then its values).
    internal const int ActivationTag = 1 << 20, GradientTag = 2 << 20, InferenceTag = 3 << 20, ReturnTag = (3 << 20) + 8;
    internal const int CommandStop = 0, CommandCached = 1, CommandPlain = 2;
    private const int HeaderBytes = 36, MaxRank = 8;

    private readonly Tensor _token;
    private readonly IDeviceTransport? _device;
    private readonly List<(Task Posted, int To, int Tag, Storage Source)> _posted = [];
    private long _blockedTicks;

    /// <summary>A boundary between this rank's stage and <paramref name="peer"/>'s.</summary>
    /// <param name="transport">The transport joining the stages' ranks.</param>
    /// <param name="peer">The neighbouring stage's rank: the next stage's when <paramref name="sends"/>, else the previous one's.</param>
    /// <param name="sends">True at the end of a stage (its output goes on), false at its start (its input arrives).</param>
    /// <param name="device">This stage's device.</param>
    /// <param name="answerer">The rank of the pipeline's last stage, whose logits a generation's forward waits for (the sending side of the first stage); null elsewhere.</param>
    /// <param name="deviceActivations">
    /// Whether values cross device to device when <paramref name="transport"/> hands device memory over
    /// (<see cref="ClusterOptions.DeviceActivations"/>); both sides of a boundary must say the same.
    /// </param>
    public PipelineBoundary(ITransport transport, int peer, bool sends, Device device, int? answerer = null, bool deviceActivations = true)
    {
        ArgumentNullException.ThrowIfNull(transport);
        ArgumentNullException.ThrowIfNull(device);
        if (peer == transport.Rank || (uint)peer >= (uint)transport.WorldSize)
        {
            throw new ArgumentOutOfRangeException(nameof(peer), peer, $"a boundary joins rank {transport.Rank} to another rank of 0 to {transport.WorldSize - 1}");
        }

        Transport = transport;
        Peer = peer;
        Sends = sends;
        Answerer = answerer;
        Device = device;
        _device = deviceActivations ? transport as IDeviceTransport : null;
        _token = Tensor.Persistent([0f], [1], device, requiresGrad: true);       // what makes autograd record the receive
        Name = sends ? $"send to rank {peer}" : $"receive from rank {peer}";
    }

    /// <summary>The transport joining the stages.</summary>
    public ITransport Transport { get; }

    /// <summary>The neighbouring stage's rank.</summary>
    public int Peer { get; }

    /// <summary>True at the end of a stage, false at its start.</summary>
    public bool Sends { get; }

    /// <summary>The last stage's rank, whose logits a generation's forward waits for; null on a boundary that does not answer generation.</summary>
    public int? Answerer { get; }

    /// <summary>This stage's device.</summary>
    public Device Device { get; }

    /// <summary>The micro-batch the next forward belongs to (set by the stage before each forward).</summary>
    public int MicroBatch { get; set; }

    /// <summary>Bytes sent since <see cref="ResetCounters"/>.</summary>
    public long BytesSent { get; private set; }

    /// <summary>Bytes received since <see cref="ResetCounters"/>.</summary>
    public long BytesReceived { get; private set; }

    /// <summary>Time spent waiting for the neighbour's messages since <see cref="ResetCounters"/>.</summary>
    public TimeSpan Blocked => Stopwatch.GetElapsedTime(0, _blockedTicks);

    /// <summary>How values cross this boundary: "device" (handed device to device) or "host" (through host memory).</summary>
    public string Staging => _device is null ? "host" : "device";

    /// <summary>Whether this boundary ran a generation's forward (its stages then serve until told to stop).</summary>
    public bool Generated { get; private set; }

    /// <summary>The tensor a receiving boundary's forward is given (any input is ignored: the activation arrives).</summary>
    public Tensor Token => _token;

    /// <summary>Starts the byte and wait counters again.</summary>
    public void ResetCounters() => (BytesSent, BytesReceived, _blockedTicks) = (0, 0, 0);

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        ArgumentNullException.ThrowIfNull(input);
        int m = MicroBatch;
        if (Autograd.IsEnabled)
        {
            // Training: the activation goes on (or arrives) now; its gradient comes back (or goes back) in the backward pass.
            return Sends
                ? Autograd.Function("pipeline-send", x =>
                {
                    SendTensor(x[0], Peer, ActivationTag + (2 * m));
                    return Tensor.Zeros([1], x[0].Device);                      // the stage's root: its backward pass starts here
                }, (x, _, _) => [ReceiveTensor(Peer, GradientTag + (2 * m), x[0].Device, x[0].Shape)]).Apply(input)
                : Autograd.Function("pipeline-receive", _ => ReceiveTensor(Peer, ActivationTag + (2 * m), Device), (_, _, g) =>
                {
                    SendTensor(g, Peer, GradientTag + (2 * m));
                    return [null];
                }).Apply(_token);
        }

        if (!Sends)
        {
            throw new InvalidOperationException($"{Name}: without autograd a stage's input is served (PipelineStage.Serve), not run as a module.");
        }

        return RoundTrip(input, null);
    }

    /// <summary>
    /// A generation's step through the following stages: the hidden state <paramref name="input"/> and the context's
    /// position go down the stages, each of which keeps its own cache in step with <paramref name="context"/> (reset or cut
    /// back with it), and the last stage's logits come back.
    /// </summary>
    /// <exception cref="NotSupportedException">The context caches keys and values in a format of one's own, or holds a cross-attention memory: neither is mirrored to the other stages.</exception>
    public Tensor ForwardCached(Tensor input, DecodingContext context)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(context);
        if (!Sends)
        {
            throw new InvalidOperationException($"{Name}: a stage's input in generation is served (PipelineStage.Serve), not run as a module.");
        }

        if (context.MemoryBytes > 0)
        {
            throw new NotSupportedException("A pipeline's later stages keep caches for text: a cross-attention memory is not mirrored to them.");
        }

        // The later stages make their caches from the format's name, so it must name the same one there.
        if (context.Format == KeyValueFormat.Custom && !ReferenceEquals(KeyValueLayouts.Find(context.Layout.Name), context.Layout))
        {
            throw new NotSupportedException($"A pipeline's later stages find the key/value cache format by its name, and '{context.Layout.Name}' names no such format or element type here: "
                + "register it (KeyValueLayouts.Register, ElementTypes.Register) in every process of the pipeline.");
        }

        return RoundTrip(input, context);
    }

    // Generation: the step's header and hidden state to the next stage, the logits back from the last.
    private Tensor RoundTrip(Tensor input, DecodingContext? context)
    {
        int answerer = Answerer ?? throw new InvalidOperationException($"{Name} does not answer generation: only the first stage's boundary does.");
        Generated = true;
        var header = new GenerationHeader(context is null ? CommandPlain : CommandCached, context?.Batch ?? 0, context?.Capacity ?? 0, context?.Length ?? 0,
            context?.LastPositionOnly ?? false, context?.SlidingWindowSteps ?? 0, (int)(context?.Format ?? KeyValueFormat.Float32), context?.RowStarts,
            context is { Format: KeyValueFormat.Custom } ? context.Layout.Name : null);
        SendGeneration(header, input, Peer);
        return ReceiveTensor(answerer, ReturnTag, Device);
    }

    // A generation step's header (and the rows' starts, when set) then the hidden state, to `to`.
    internal void SendGeneration(in GenerationHeader header, Tensor? hidden, int to)
    {
        Span<byte> bytes = stackalloc byte[HeaderBytes];
        bytes.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(bytes, header.Command);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[4..], header.Batch);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[8..], header.Capacity);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[12..], header.Length);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[16..], header.LastPositionOnly ? 1 : 0);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[20..], header.SlidingWindowSteps);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[24..], header.Format);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[28..], header.RowStarts?.Count ?? 0);
        byte[] layout = header.Layout is null ? [] : System.Text.Encoding.UTF8.GetBytes(header.Layout);
        BinaryPrimitives.WriteInt32LittleEndian(bytes[32..], layout.Length);
        Transport.Send(to, bytes, InferenceTag);
        BytesSent += HeaderBytes;
        if (layout.Length > 0)
        {
            Transport.Send(to, layout, InferenceTag + 3);
            BytesSent += layout.Length;
        }

        if (header.RowStarts is { Count: > 0 } starts)
        {
            var values = new byte[starts.Count * sizeof(int)];
            for (int i = 0; i < starts.Count; i++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(values.AsSpan(i * sizeof(int)), starts[i]);
            }

            Transport.Send(to, values, InferenceTag + 2);
            BytesSent += values.Length;
        }

        if (hidden is not null)
        {
            SendTensor(hidden, to, InferenceTag + 4);
        }
    }

    // The next generation step's header (and rows' starts) from `from`; its hidden state follows (ReceiveTensor, InferenceTag + 4).
    internal GenerationHeader ReceiveGeneration(int from)
    {
        Span<byte> bytes = stackalloc byte[HeaderBytes];
        long start = Stopwatch.GetTimestamp();
        int length = Transport.Receive(from, bytes, InferenceTag);
        _blockedTicks += Stopwatch.GetTimestamp() - start;
        BytesReceived += length;
        if (length != HeaderBytes)
        {
            throw new InvalidDataException($"{Name}: a generation header of {length} bytes from rank {from}, not {HeaderBytes}.");
        }

        string? layout = null;
        if (BinaryPrimitives.ReadInt32LittleEndian(bytes[32..]) is > 0 and var named)
        {
            var name = new byte[named];
            BytesReceived += Transport.Receive(from, name, InferenceTag + 3);
            layout = System.Text.Encoding.UTF8.GetString(name);
        }

        int rows = BinaryPrimitives.ReadInt32LittleEndian(bytes[28..]);
        int[]? starts = null;
        if (rows > 0)
        {
            var values = new byte[rows * sizeof(int)];
            int got = Transport.Receive(from, values, InferenceTag + 2);
            BytesReceived += got;
            starts = new int[rows];
            for (int i = 0; i < rows; i++)
            {
                starts[i] = BinaryPrimitives.ReadInt32LittleEndian(values.AsSpan(i * sizeof(int)));
            }
        }

        return new GenerationHeader(BinaryPrimitives.ReadInt32LittleEndian(bytes), BinaryPrimitives.ReadInt32LittleEndian(bytes[4..]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[8..]), BinaryPrimitives.ReadInt32LittleEndian(bytes[12..]), BinaryPrimitives.ReadInt32LittleEndian(bytes[16..]) != 0,
            BinaryPrimitives.ReadInt32LittleEndian(bytes[20..]), BinaryPrimitives.ReadInt32LittleEndian(bytes[24..]), starts, layout);
    }

    /// <summary>Sends <paramref name="tensor"/>'s shape (under <paramref name="tag"/>) then its values (under tag + 1) to <paramref name="to"/>.</summary>
    internal void SendTensor(Tensor tensor, int to, int tag)
    {
        var shape = tensor.Shape;
        if (shape.Length > MaxRank)
        {
            throw new NotSupportedException($"{Name}: a tensor of {shape.Length} dimensions crosses a pipeline boundary; at most {MaxRank}.");
        }

        Span<byte> header = stackalloc byte[sizeof(int) * (MaxRank + 1)];
        BinaryPrimitives.WriteInt32LittleEndian(header, shape.Length);
        for (int i = 0; i < shape.Length; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(header[(sizeof(int) * (i + 1))..], shape[i]);
        }

        int headerLength = sizeof(int) * (shape.Length + 1);
        Transport.Send(to, header[..headerLength], tag);
        int count = tensor.Size;
        if (_device is { } handoff)
        {
            // Device to device: the receiver copies straight from this storage; it is held (a reference) until taken, so the
            // step's scope may end meanwhile. Waited for at the step's end (Flush), or before the next send once taken.
            TakeFinished();
            var storage = tensor.Storage;
            storage.AddRef();
            try
            {
                _posted.Add((handoff.PostDevice(to, storage, count, tag + 1), to, tag + 1, storage));
            }
            catch
            {
                storage.Release();
                throw;
            }

            BytesSent += headerLength + ((long)count * sizeof(float));
            return;
        }

        var values = ArrayPool<float>.Shared.Rent(Math.Max(1, count));
        try
        {
            tensor.Backend.Download(tensor.Storage, values.AsSpan(0, count));
            var bytes = MemoryMarshal.AsBytes(values.AsSpan(0, count));        // float32 in the machine's order: little-endian on every supported platform
            Transport.Send(to, bytes, tag + 1);
            BytesSent += headerLength + bytes.Length;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(values);
        }
    }

    /// <summary>Receives a tensor <see cref="SendTensor"/> sent under <paramref name="tag"/>, onto <paramref name="device"/>; when <paramref name="expected"/> is given its shape must match.</summary>
    internal Tensor ReceiveTensor(int from, int tag, Device device, ReadOnlySpan<int> expected = default)
    {
        Span<byte> header = stackalloc byte[sizeof(int) * (MaxRank + 1)];
        long start = Stopwatch.GetTimestamp();
        int length = Transport.Receive(from, header, tag);
        _blockedTicks += Stopwatch.GetTimestamp() - start;
        int rank = length >= sizeof(int) ? BinaryPrimitives.ReadInt32LittleEndian(header) : -1;
        if (rank < 0 || rank > MaxRank || length != sizeof(int) * (rank + 1))
        {
            throw new InvalidDataException($"{Name}: a tensor header of {length} bytes from rank {from} (tag {tag}) does not hold a shape.");
        }

        var shape = new int[rank];
        long count = 1;
        for (int i = 0; i < rank; i++)
        {
            shape[i] = BinaryPrimitives.ReadInt32LittleEndian(header[(sizeof(int) * (i + 1))..]);
            count *= shape[i];
        }

        if (!expected.IsEmpty && !expected.SequenceEqual(shape))
        {
            throw new InvalidDataException($"{Name}: rank {from} sent a tensor of shape {Tensor.FormatShape(shape)} where {Tensor.FormatShape(expected)} was expected (tag {tag}).");
        }

        int bytes = checked((int)count * sizeof(float));
        if (_device is { } handoff)
        {
            var received = Tensor.Empty(shape, device);
            start = Stopwatch.GetTimestamp();
            handoff.ReceiveDevice(from, received.Storage, (int)count, tag + 1);
            _blockedTicks += Stopwatch.GetTimestamp() - start;
            BytesReceived += length + bytes;
            return received;
        }

        var buffer = ArrayPool<byte>.Shared.Rent(Math.Max(1, bytes));
        try
        {
            start = Stopwatch.GetTimestamp();
            int got = Transport.Receive(from, buffer.AsSpan(0, bytes), tag + 1);
            _blockedTicks += Stopwatch.GetTimestamp() - start;
            if (got != bytes)
            {
                throw new InvalidDataException($"{Name}: {got} bytes of values from rank {from} for a tensor of shape {Tensor.FormatShape(shape)} ({bytes} bytes).");
            }

            BytesReceived += length + bytes;
            return Tensor.From(MemoryMarshal.Cast<byte, float>(buffer.AsSpan(0, bytes)), shape, device);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>
    /// Waits until every value this boundary handed over device to device was taken by its receiver (the end of a step, of
    /// an evaluation, of a served generation step); nothing to wait for through host memory.
    /// </summary>
    public void Flush()
    {
        if (_device is not { } handoff)
        {
            return;
        }

        try
        {
            foreach (var (posted, to, tag, _) in _posted)
            {
                long start = Stopwatch.GetTimestamp();
                handoff.WaitTaken(posted, to, tag);
                _blockedTicks += Stopwatch.GetTimestamp() - start;
            }
        }
        finally
        {
            foreach (var (_, _, _, storage) in _posted)
            {
                storage.Release();
            }

            _posted.Clear();
        }
    }

    // The handed-over values already taken: their storages let go.
    private void TakeFinished()
    {
        for (int i = _posted.Count - 1; i >= 0; i--)
        {
            if (_posted[i].Posted.IsCompleted)
            {
                var (posted, to, tag, storage) = _posted[i];
                _posted.RemoveAt(i);
                try
                {
                    _device!.WaitTaken(posted, to, tag);               // completed: raises what failed
                }
                finally
                {
                    storage.Release();
                }
            }
        }
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        try
        {
            Flush();
        }
        catch (Exception e) when (e is TimeoutException or InvalidOperationException)
        {
            // A peer gone or never taking: nothing to wait for on the way out.
        }

        _token.Dispose();
        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"PipelineBoundary({Name})";
}

// What a generation step tells the following stages: the command, the decoding context's shape and position (each stage
// keeps its own context in step with it), the rows' starts of a batch of different lengths, and the name of a cache format
// that is not a built-in one.
internal readonly record struct GenerationHeader(int Command, int Batch, int Capacity, int Length, bool LastPositionOnly, int SlidingWindowSteps, int Format,
    IReadOnlyList<int>? RowStarts, string? Layout = null);
