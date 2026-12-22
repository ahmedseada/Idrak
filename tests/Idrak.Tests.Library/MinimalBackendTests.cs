// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using System.Text.Json;
using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Operations;
using Idrak.Generation;
using Idrak.Layers;

// A backend with only the members every device must have (memory, copies, its name): every other operation runs through
// the host fallback. The whole test list runs on it with IDRAK_DEVICES=cpu,minimal (the runner walks its kind); the tests
// below check it from the CPU's pass.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] MinimalBackendGroup =
    [
        ("minimum backend: a device with only memory and copies (every operation through the host fallback) is listed by name, trains and decodes like the CPU", MinimalBackendMatches),
        ("minimum backend: the first host fallback of each operation is reported to telemetry once (a console logger prints it, JSON Lines writes it), every call counted", MinimalBackendReportsHostFallbacks),
        ("decoding: a context's counterpart on another device made inside a layer's scope (a split model's first placed layer) keeps its step's positions for every later layer of the pass, its own until the step ends", CounterpartKeepsStepPositions),
    ];

    // A split model's pass: the counterpart on the layers' device is made by the first of them, inside the scope its layer
    // runs in (Sequential frees each layer's tensors after it); the later layers of the pass read its positions.
    private static void CounterpartKeepsStepPositions(Device device)
    {
        CpuOnly(device);
        var other = MinimalKind.Devices[0];
        using var context = new DecodingContext(Device.Cpu, 1, 16);
        context.BeginStep(3);                                            // a prompt's pass: three positions
        DecodingContext counterpart;
        using (new TensorScope())
        {
            counterpart = context.On(other);
            Check(counterpart.InStep && counterpart.Positions!.ToArray() is [0f, 1f, 2f], $"the first placed layer reads positions 0 to 2 on {other}");
        }

        Check(counterpart.Positions is { } kept && kept.Storage.Alive && kept.ToArray() is [0f, 1f, 2f],
            "a later layer of the pass reads them still: the counterpart's own, not the first layer's scope's");
        context.EndStep(3);
        Check(counterpart.Positions is null && counterpart.Length == 3, "freed with the step; the counterpart at the context's length");
        using (new TensorScope())
        {
            context.BeginStep(2);
        }

        Check(counterpart.Positions!.ToArray() is [3f, 4f] && context.Positions!.ToArray() is [3f, 4f], "the next pass's positions, kept past the scope the step began in");
        context.EndStep(2);
    }

    /// <summary>The minimal test device's kind: one device, minimal:0, reached by name only.</summary>
    internal static readonly IDeviceKind MinimalKind = new MinimalDevices();

    // A kind of its own: one device whose backend is MinimalBackend.Instance, never listed.
    private sealed class MinimalDevices : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "minimal";

        public string Display => "Minimal";

        public string Summary => "a test device with memory and copies only: every operation takes the host fallback";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => _devices ??= [new Device(this, new MinimalFound())];

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "A test device: proves the host fallback runs every operation.";
    }

    private sealed class MinimalFound : IFoundDevice
    {
        public int Ordinal => 0;

        public string Name => MinimalBackend.Instance.Name;

        public DeviceType Type => DeviceType.Other;

        public Guid? Uuid => null;

        public long? MemoryBytes => null;

        public string? Driver => null;

        public bool Listed => false;                                      // only by name

        public string? Note => "test backend (memory and copies only): by name only";

        public bool IsOpen => true;

        public Backend Open() => MinimalBackend.Instance;

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;
    }

    internal static void MinimalBackendMatches(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                      // compared with the CPU once
        }

        var minimal = MinimalKind.Devices[0];
        Check(minimal.ToString() == "minimal:0" && !minimal.Found.Listed && ReferenceEquals(MinimalKind.Devices[0], minimal)
              && minimal == new Device(MinimalKind, minimal.Found) && minimal != Device.Cpu, "made once by its kind, equal by kind and ordinal, not listed");
        Check(DeviceNamed("MINIMAL:0", [CpuDevices.Kind, MinimalKind]) == minimal && DeviceNamed("minimal", [CpuDevices.Kind, MinimalKind]) == minimal,
            "found by name, ignoring case, by walking the kinds");
        try
        {
            DeviceNamed("minimal:1", [CpuDevices.Kind, MinimalKind]);
            Check(false, "minimal:1 does not exist");
        }
        catch (InvalidOperationException e)
        {
            Check(e.Message.Contains("Minimal device 1 does not exist; 1 device(s) found", StringComparison.Ordinal), $"the refusal: {e.Message}");
        }

        // A small network trained a few steps on each device.
        float[] Train(Device d)
        {
            var r = new Random(3);
            var x = Enumerable.Range(0, 32 * 8).Select(_ => r.NextSingle() * 2 - 1).ToArray();
            var t = Enumerable.Range(0, 32 * 3).Select(i => i % 3 == i / 3 % 3 ? 1f : 0f).ToArray();
            using var model = new Sequential(new Linear(8, 16, device: d, random: new Random(5)), new ReLU(), new LayerNorm(16, device: d), new Linear(16, 3, device: d, random: new Random(6)));
            using var optimizer = new Idrak.Abstraction.Training.AdamW(model.Parameters(), 1e-2f);
            var losses = new List<float>();
            for (int step = 0; step < 5; step++)
            {
                using var scope = new TensorScope();
                var loss = Losses.CrossEntropy(model.Forward(Tensor.From(x, [32, 8], d)), Tensor.From(t, [32, 3], d));
                optimizer.ZeroGrad();
                loss.Backward();
                optimizer.Step();
                losses.Add(loss.ToArray()[0]);
            }

            return [.. losses];
        }

        int before = MinimalBackend.Instance.Calls;
        AssertClose(Train(Device.Cpu), Train(minimal), 1e-4f, "training losses");
        Check(MinimalBackend.Instance.Calls > before, "the work went through the minimal device's copies");

        // A decoder generating greedily, with the KV cache.
        string Generate(Device d)
        {
            var (model, tokenizer) = TinyLanguageModel(d);
            var options = new GenerationOptions { TopK = 1, Temperature = 1f, RepeatPenalty = 1f, NumPredict = 8, UseCache = true, Seed = 1 };
            return new TextGenerator(model, tokenizer, 32) { KeepCache = false }.Generate("abc", options).Text;
        }

        Check(Generate(Device.Cpu) == Generate(minimal), "greedy generation matches the CPU");
    }

    /// <summary>
    /// The device <paramref name="text"/> names ("cuda:1", "minimal"), found by walking <paramref name="kinds"/> and comparing
    /// each kind's own name (ignoring case); the refusal names why none has it. The runner's IDRAK_DEVICES and the tests read
    /// device names this way.
    /// </summary>
    internal static Device DeviceNamed(string text, IReadOnlyList<IDeviceKind> kinds)
    {
        var (name, ordinal) = DeviceName.Split(text);
        foreach (var kind in kinds)
        {
            if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase) && (uint)ordinal < (uint)kind.Devices.Count)
            {
                return kind.Devices[ordinal];
            }
        }

        throw new InvalidOperationException(DeviceName.Unknown(text, kinds));
    }

    // Plain arrays standing for device memory.
    internal sealed class MinimalStorage(Backend backend, float[] data, int length) : Storage(backend, length)
    {
        public float[] Data = data;
    }

    internal sealed class MinimalBackend(string? kernelsUnavailable = null) : Backend, IMemoryReport, IKernelAvailability
    {
        public static readonly MinimalBackend Instance = new();

        // A test's reason its kernels are off as a whole (IKernelAvailability), or none: no kernels of its own either way.
        string? IKernelAvailability.KernelsUnavailable() => kernelsUnavailable;
        private readonly MemoryAccountant _memory = new(() => ComputeResources.GpuMemoryLimit, "minimal:0");

        // The CPU's limits, and no attention over key ranges of its own (every head size takes the host fallback): attention
        // that knows its ranges composes on this device where the memory it reports holds the scores.
        public override BackendCapabilities Capabilities { get; } = CpuBackend.Instance.Capabilities with { SpanAttentionHeadDim = 0 };

        public override string Kind => "minimal";

        // Its memory is the process's: what the CPU reports available, and no driver of its own.
        long? IMemoryReport.ReportAvailableMemory() => CpuBackend.Instance.AvailableMemory();

        long? IMemoryReport.ReportFreeMemory() => null;

        public override string Name => "minimal (memory and copies only)";

        public int Calls;

        public override Storage Allocate(int length, bool zeroed)
        {
            _memory.MustReleaseCacheFor(length * 4L);                     // throws over the limit
            _memory.Allocated(length * 4L);
            return new MinimalStorage(this, new float[length], length);
        }

        public override void Return(Storage storage)
        {
            _memory.Returned(storage.Length * 4L);
            _memory.Freed(storage.Length * 4L);                           // nothing cached
        }

        protected override void Detach(Storage storage) => ((MinimalStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((MinimalStorage)storage).Data = ((MinimalStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => _memory.Usage;

        public override void ReleaseCachedMemory()
        {
        }

        public override void Upload(ReadOnlySpan<float> source, Storage destination)
        {
            Interlocked.Increment(ref Calls);
            source.CopyTo(((MinimalStorage)destination).Data);
        }

        public override void Download(Storage source, Span<float> destination)
        {
            Interlocked.Increment(ref Calls);
            ((MinimalStorage)source).Data.AsSpan(0, destination.Length).CopyTo(destination);
        }

        public override void DownloadRange(Storage source, int offset, Span<float> destination) =>
            ((MinimalStorage)source).Data.AsSpan(offset, destination.Length).CopyTo(destination);

        public override void Synchronize()
        {
        }
    }

    // Keeps the HostFallback events of one kind of device.
    internal sealed class HostFallbacks(string kind) : ITelemetryHook
    {
        private readonly List<HostFallback> _events = [];

        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public List<HostFallback> Events
        {
            get
            {
                lock (_events)
                {
                    return [.. _events];
                }
            }
        }

        public void OnHostFallback(in HostFallback e)
        {
            if (e.Device == kind)
            {
                lock (_events)
                {
                    _events.Add(e);
                }
            }
        }
    }

    internal static void MinimalBackendReportsHostFallbacks(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                      // a device of its own, once
        }

        var minimal = new MinimalBackend();                              // nothing reported on it yet
        var x = minimal.Allocate(6, zeroed: false);
        var y = minimal.Allocate(6, zeroed: true);
        minimal.Upload([1f, 2f, 3f, -1f, 0f, 1f], x);
        var fallbacks = new HostFallbacks("minimal");
        var printed = new StringWriter();
        long hostCalls = Kernels.HostCalls(minimal);
        using (Telemetry.Subscribe(fallbacks))
        using (Telemetry.Subscribe(new ConsoleLogger(TelemetryLevel.Training, output: printed)))
        {
            for (int i = 0; i < 3; i++)
            {
                minimal.Softmax(x, y, 2, 3, log: false);
            }
        }

        Check(Kernels.HostCalls(minimal) - hostCalls == 3, $"every call counted: {Kernels.HostCalls(minimal) - hostCalls} of 3");
        var events = fallbacks.Events;
        Check(events is [{ Device: "minimal", Operation: "Softmax" }], $"one HostFallback event for three calls: {string.Join(", ", events)}");
        Check(printed.ToString().Contains("minimal Softmax runs on the host", StringComparison.Ordinal),
            $"a console logger subscribed for training prints the first host fallback: {printed}");

        var json = new MemoryStream();
        using (var writer = new Utf8JsonWriter(json))
        {
            TelemetryJson.Write(writer, new TelemetryRecord(DateTimeOffset.UtcNow, events[0]));
        }

        string line = Encoding.UTF8.GetString(json.ToArray());
        Check(line.Contains("\"event\":\"host_fallback\"", StringComparison.Ordinal) && line.Contains("\"operation\":\"Softmax\"", StringComparison.Ordinal)
              && line.Contains("\"device\":\"minimal\"", StringComparison.Ordinal) && !line.Contains("kernels_unavailable", StringComparison.Ordinal), $"JSON Lines: {line}");

        // A device whose kernels are unavailable as a whole (a missing run-time compiler): the event, the console line and
        // the JSON line name why.
        var off = new MinimalBackend("the run-time compiler was not found");
        var offX = off.Allocate(6, zeroed: false);
        var offY = off.Allocate(6, zeroed: true);
        off.Upload([1f, 2f, 3f, -1f, 0f, 1f], offX);
        var offEvents = new HostFallbacks("minimal");
        var offPrinted = new StringWriter();
        using (Telemetry.Subscribe(offEvents))
        using (Telemetry.Subscribe(new ConsoleLogger(TelemetryLevel.Training, output: offPrinted)))
        {
            off.Softmax(offX, offY, 2, 3, log: false);
        }

        Check(offEvents.Events is [{ Operation: "Softmax", KernelsUnavailable: "the run-time compiler was not found" }], $"the event names why the kernels are off: {string.Join(", ", offEvents.Events)}");
        Check(offPrinted.ToString().Contains("kernels are unavailable (the run-time compiler was not found)", StringComparison.Ordinal), $"the console line names why: {offPrinted}");
        json.SetLength(0);
        using (var writer = new Utf8JsonWriter(json))
        {
            TelemetryJson.Write(writer, new TelemetryRecord(DateTimeOffset.UtcNow, offEvents.Events[0]));
        }

        line = Encoding.UTF8.GetString(json.ToArray());
        Check(line.Contains("\"kernels_unavailable\":\"the run-time compiler was not found\"", StringComparison.Ordinal), $"JSON Lines name why: {line}");
    }
}
