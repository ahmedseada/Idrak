// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics;
using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Optimizers;
using Idrak.Text;

// Loaded models sharing one device (ModelShare, SharingPolicies): who gives back what, when, and that nothing else changes.
// - On the CPU, the tests run on a test device: plain arrays with a limit of its own, every operation through the host
//   fallback, its copies counted and made slow or refused as a test asks.
// - On a GPU, the device itself under a limit set from what it holds and what the models were measured to take, never a
//   size of a card.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] SharingGroup =
    [
        ("sharing: SharingPolicies registers turns, idle and none; IDRAK_DEVICE_SHARING and Use choose one for every device or a single one; the options of a share (IDRAK_MODEL_SHARE), device limits (IDRAK_DEVICE_MEMORY_LIMITS_MB) and the other settings are read, and what is none of them is refused by name", SharingSettings),
        ("sharing: one model alone on a device takes the memory it took without sharing, moves nothing and copies nothing", SharingAlone),
        ("sharing: two models that do not fit together run by turns: each gets its room, the results are bit for bit those of a model alone, weights already in system memory are not copied again, and every byte given and taken is reported", SharingTurns),
        ("sharing: a model kept on the device never gives, one with a least keeps that much, lower priorities give first, then the longest unused; only what is needed is taken", SharingOrder),
        ("sharing: three models on four threads, two of which fit at once: no request fails, nothing is taken from a model that runs, the results are bit for bit the same", SharingThreads),
        ("sharing: a step the device refuses memory is withdrawn, room is made and it is run again; what the attempt made is freed; the next request asks for the room at once", SharingRefused),
        ("sharing: what a run takes beside its weights is measured also when another model gives during it, and is asked for before the next", SharingMeasured),
        ("sharing: a request that goes on within its turn needs a little more than is free while another waits: it takes that, and is not taken from", SharingGoesOn),
        ("sharing: a device's pool at its limit gives the driver its largest block only, and keeps the small ones every step takes again; so where given weights left holes between others", SharingPools),
        ("sharing: weights that leave and return by turns, with passing blocks between, leave no unused room behind: what the device holds stays within its limit", SharingTogether),
        ("sharing: a running model takes more than was known of it while another returns: the other waits for its end instead of being refused", SharingRefusedReturn),
        ("sharing: a model alone under a limit its weights fit in loads as without the limit, and a step the limit refuses moves a layer and runs instead of failing", SharingUnderLimit),
        ("sharing: a step nobody else can make room for moves as few of the model's own layers as its refusal asks for, twice as many each time that was not enough", SharingSheds),
        ("sharing: a layer's cache and rows that move to another device hold as many positions as the context there counts on, and a refused move loses nothing", SharingMovedCaches),
        ("sharing: a sentence encoder's pass takes one block's working memory however many blocks it has, so a small request does not push a large model off the device", SharingEncoderPass),
        ("sharing: a model that does not fit by itself is refused with who holds what; the others go on, and it runs once there is room", SharingNoRoom),
        ("sharing: a model's networks disposed, it leaves its device: its memory, its values in system memory and its place in the list; a model nobody holds is forgotten", SharingLeft),
        ("sharing: a request waiting for room stops when it is cancelled, and the others are not disturbed", SharingCancelled),
        ("sharing: an app's policy decides who gives; none takes from nobody and does not wait; idle leaves an open request its room", SharingPolicyOfAnApp),
        ("sharing: a model inside another's step takes no turn from it and waits for nobody", SharingNested),
        ("sharing: a model that trains keeps its memory until it runs without gradients, and what training changed is copied again", SharingTraining),
        ("sharing: weights read, written and saved while their values are away come back right, and outside a run they stay", SharingStray),
        ("sharing: a model without requests leaves the device after the idle time, or when DeviceShares.GiveBack is called, and returns at its next request", SharingIdle),
        ("sharing: two language models beside each other under a limit for one: answers, kept conversations, answers read in alternation, batches and two threads give the text of a model alone", SharingAnswers),
        ("sharing: a load counts on the room the others would give; a load that fails leaves nothing behind; layers a full device put on the CPU come back once it is free", SharingLoads),
    ];

    // ---------------------------------------------------------------------------------------------- the test device

    private const string SharingKind = "sharing-test";

    // A device with a limit of its own (ComputeResources.SetDeviceMemoryLimit), every operation through the host fallback.
    internal sealed class SharingBackend(int ordinal) : Backend, IMemoryReport
    {
        private static readonly ConcurrentDictionary<int, SharingBackend> Made = new();

        private readonly MemoryAccountant _memory = new(() => ComputeResources.GpuMemoryLimitOf($"{SharingKind}:{ordinal}"), $"{SharingKind}:{ordinal}");
        private long _downloaded, _uploaded;

        public static SharingBackend At(int ordinal) => Made.GetOrAdd(ordinal, o => new SharingBackend(o));

        // Bytes copied each way since the device was made.
        public long Downloaded => Interlocked.Read(ref _downloaded);

        public long Uploaded => Interlocked.Read(ref _uploaded);

        // How long an upload or a download takes, whatever its size.
        public TimeSpan CopyTime { get; set; }

        public override BackendCapabilities Capabilities { get; } = CpuBackend.Instance.Capabilities;

        public override string Kind => SharingKind;

        public override string Name => "sharing test (memory with a limit of its own)";

        long? IMemoryReport.AvailableMemory() => GetMemoryUsage().Limit is { } limit ? Math.Max(0, limit - GetMemoryUsage().InUse) : CpuBackend.Instance.AvailableMemory();

        long? IMemoryReport.FreeMemory() => CpuBackend.Instance.AvailableMemory();      // as a device with far more than a test's limit

        void IMemoryReport.StartPeak() => _memory.MarkPeak();

        long? IMemoryReport.PeakSinceStart() => _memory.PeakSinceMark;

        public override Storage Allocate(int length, bool zeroed)
        {
            _memory.MustReleaseCacheFor(length * 4L);                     // throws over the limit
            _memory.Allocated(length * 4L);
            return new MinimalStorage(this, new float[length], length);
        }

        public override void Return(Storage storage)
        {
            _memory.Returned(storage.Length * 4L);
            _memory.Freed(storage.Length * 4L);
        }

        protected override void Detach(Storage storage) => ((MinimalStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((MinimalStorage)storage).Data = ((MinimalStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => _memory.Usage;

        public override void ResetPeakMemoryUsage() => _memory.ResetPeak();

        public override void ReleaseCachedMemory()
        {
        }

        // Its memory, brought back first when it was given to another model (as a GPU's backends do before they use an address).
        private static float[] Data(Storage storage) => ((MinimalStorage)storage).Data is { } data ? data
            : BringBack(storage) ? ((MinimalStorage)storage).Data : throw new InvalidOperationException("a storage without memory was used");

        public override void Upload(ReadOnlySpan<float> source, Storage destination)
        {
            Copied(ref _uploaded, source.Length);
            source.CopyTo(Data(destination));
        }

        public override void Download(Storage source, Span<float> destination)
        {
            Copied(ref _downloaded, destination.Length);
            Data(source).AsSpan(0, destination.Length).CopyTo(destination);
        }

        public override void DownloadRange(Storage source, int offset, Span<float> destination)
        {
            Copied(ref _downloaded, destination.Length);
            Data(source).AsSpan(offset, destination.Length).CopyTo(destination);
        }

        private void Copied(ref long counter, int length)
        {
            Interlocked.Add(ref counter, length * 4L);
            if (CopyTime > TimeSpan.Zero)
            {
                Thread.Sleep(CopyTime);
            }
        }

        public override void Synchronize()
        {
        }
    }

    internal sealed class SharingProvider : IDeviceProvider
    {
        public string Name => SharingKind;

        public string Summary => "a test device with a memory limit of its own and no kernels";

        public DeviceType Type => DeviceType.Other;

        public int Count => 64;

        public Backend Create(int ordinal) => SharingBackend.At(ordinal);

        public bool IsStarted(int ordinal) => false;

        public bool Listed(int ordinal) => false;

        public string? Note(int ordinal) => "test backend: by name only";
    }

    private static int s_sharingOrdinal;

    // The device a test runs on: a GPU itself, or a test device of its own beside the CPU.
    private static Device SharingDevice(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return device;
        }

        if (DeviceProviders.Find(SharingKind) is null)
        {
            DeviceProviders.Register(new SharingProvider());
        }

        return Device.Get(SharingKind, Interlocked.Increment(ref s_sharingOrdinal) % 64);
    }

    // The bytes in use once what nobody holds is collected.
    private static long SharingInUse(Device device)
    {
        for (int i = 0; i < 2; i++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }

        device.Synchronize();
        return device.Backend.GetMemoryUsage().InUse;
    }

    // Runs `action` with the device held to `room` bytes beside what it holds now.
    private static void SharingWithin(Device device, long room, Action action)
    {
        ComputeResources.SetDeviceMemoryLimit(device, SharingInUse(device) + room);
        try
        {
            action();
        }
        finally
        {
            ComputeResources.SetDeviceMemoryLimit(device, null);
        }
    }

    // The sharing's events of one device.
    private sealed class SharingEvents(Device device) : ITelemetryHook
    {
        private readonly ConcurrentQueue<DeviceShareEvent> _events = new();

        public TelemetryLevel Levels => TelemetryLevel.Sharing;

        public IReadOnlyList<DeviceShareEvent> All => [.. _events];

        public void OnDeviceShare(in DeviceShareEvent e)
        {
            if (e.Device == device.ToString())
            {
                _events.Enqueue(e);
            }
        }

        public long Bytes(string model, DeviceShareAction action) => _events.Where(e => e.Model == model && e.Action == action).Sum(e => e.Bytes);

        public int Count(string model, DeviceShareAction action) => _events.Count(e => e.Model == model && e.Action == action);

        public override string ToString() => string.Join("; ", _events.Select(e => e.Describe()));
    }

    private const int SharingWidth = 256;

    // A network of `layers` square matrices: 256 KiB each and their biases.
    private static Sequential SharingNet(Device device, int seed, int layers = 4) =>
        new(Enumerable.Range(0, layers).Select(i => (Module)new Linear(SharingWidth, SharingWidth, device: device, random: new Random(seed * 100 + i)))) { Name = $"net{seed}" };

    private static long SharingBytes(Module network) => network.Parameters().Concat(network.Buffers()).Sum(t => t.Size * 4L);

    private static float[] SharingInput(int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, 2 * SharingWidth).Select(_ => random.NextSingle() - 0.5f)];
    }

    private static float[] SharingPass(Module network, float[] input, Device device)
    {
        using var noGrad = Autograd.NoGrad();
        using var scope = new TensorScope();
        return network.Forward(Tensor.From(input, [2, SharingWidth], device)).ToArray();
    }

    // ---------------------------------------------------------------------------------------------- settings

    internal static void SharingSettings(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(SharingSettings)))
        {
            return;
        }

        Check(SharingPolicies.Names.SequenceEqual([SharingPolicies.Turns, SharingPolicies.Idle, SharingPolicies.None]) && SharingPolicies.Origin("turns") == Overrides.Library
            && SharingPolicies.Get("IDLE").Name == "idle" && SharingPolicies.Default("none") is not null, $"the library's policies: {SharingPolicies.Describe()}");
        ThrowsNaming<NotRegisteredException>(() => SharingPolicies.Get("fair"), "an unknown policy", "fair", "not registered", "turns", "idle");
        var one = SharingDevice(Device.Cpu);
        var other = SharingDevice(Device.Cpu);
        Check(SharingPolicies.NameFor(one) == SharingPolicies.Turns, $"the default: {SharingPolicies.NameFor(one)}");
        try
        {
            SharingPolicies.Use("idle");
            SharingPolicies.Use("none", one);
            Check(SharingPolicies.NameFor(one) == "none" && SharingPolicies.NameFor(other) == "idle", $"a policy for one device, and one for the others: {SharingPolicies.NameFor(one)}, {SharingPolicies.NameFor(other)}");
            ThrowsNaming<NotRegisteredException>(() => SharingPolicies.Use("fair", one), "using an unknown policy", "fair");
            Check(SharingPolicies.NameFor(one) == "none", "a refused name changes nothing");
        }
        finally
        {
            SharingPolicies.Use(null, one);
            SharingPolicies.Use(null);
        }

        Check(SharingPolicies.NameFor(one) == SharingPolicies.Turns, "given back to the setting");
        var chosen = SharingPolicies.Parse(" idle , cuda:1 = none ", "x");
        Check(chosen.Count == 2 && chosen[""] == "idle" && chosen["CUDA:1"] == "none" && SharingPolicies.Parse(null, "x").Count == 0, "the variable names one for every device and one for a single one");
        ThrowsNaming<ArgumentException>(() => SharingPolicies.Parse("cuda:1=", SharingPolicies.EnvironmentVariable), "a device without a policy", "IDRAK_DEVICE_SHARING", "cuda:1=");
        ThrowsNaming<NotRegisteredException>(() => SharingPolicies.Parse("cuda:0=fair", "x"), "an unknown policy for a device", "fair");

        var options = ShareOptions.Parse("priority=-2, least=100, most=300, keep, name=words", "x");
        Check(options == new ShareOptions { Name = "words", Priority = -2, LeastBytes = 100L << 20, MostBytes = 300L << 20, Keep = true } && ShareOptions.Parse(" ", "x") == new ShareOptions()
            && ShareOptions.Parse("keep=off", "x") == new ShareOptions(), $"a share's options: {options}");
        foreach (string bad in new[] { "priority=high", "least=-1", "most=1GB", "keep=maybe", "faster", "name=" })
        {
            ThrowsNaming<ArgumentException>(() => ShareOptions.Parse(bad, ShareOptions.EnvironmentVariable), $"'{bad}'", "IDRAK_MODEL_SHARE", bad);
        }

        WithEnvironment(new Dictionary<string, string?> { [ShareOptions.EnvironmentVariable] = "priority=3" }, () => Check(ShareOptions.Default.Priority == 3, "the options of loads that give none"));

        var limits = ComputeResources.ParseDeviceMemoryLimits("cuda:0=6000, vulkan:1 = 12", "x");
        Check(limits is { Count: 2 } && limits["CUDA:0"] == 6000L << 20 && limits["vulkan:1"] == 12L << 20 && ComputeResources.ParseDeviceMemoryLimits(" ", "x") is null, "device limits");
        foreach (string bad in new[] { "6000", "cuda:0=", "cuda:0=-1", "cuda:0=6GB", "=5" })
        {
            ThrowsNaming<ArgumentException>(() => ComputeResources.ParseDeviceMemoryLimits(bad, "IDRAK_DEVICE_MEMORY_LIMITS_MB"), $"'{bad}'", "IDRAK_DEVICE_MEMORY_LIMITS_MB", bad);
        }

        ComputeResources.SetDeviceMemoryLimit(one, 1000);
        try
        {
            Check(ComputeResources.DeviceMemoryLimit(one) == 1000 && ComputeResources.DeviceMemoryLimit(other) == ComputeResources.GpuMemoryLimit && one.Backend.GetMemoryUsage().Limit == 1000
                && one.Backend.AvailableMemory() == 1000 - one.Backend.GetMemoryUsage().InUse, "a limit of one device");
            ThrowsNaming<ResourceLimitExceededException>(() => Tensor.Zeros([1000], one), "over the limit", one.ToString());
            try
            {
                Tensor.Zeros([1000], one);
            }
            catch (ResourceLimitExceededException e)
            {
                Check(e.RequestedBytes == 4000, $"the refusal says what was asked for: {e.RequestedBytes}");
            }
        }
        finally
        {
            ComputeResources.SetDeviceMemoryLimit(one, null);
        }

        Check(ComputeResources.DeviceMemoryLimit(one) == ComputeResources.GpuMemoryLimit, "the limit given back");
        ThrowsNaming<ArgumentException>(() => ComputeResources.SetDeviceMemoryLimit(Device.Cpu, 1), "a limit of the CPU", "CpuMemoryLimit");
        Check(ComputeResources.ParseHostCopies("Keep", "x") == true && ComputeResources.ParseHostCopies("drop", "x") == false && ComputeResources.ParseHostCopies("auto", "x") is null, "host copies");
        ThrowsNaming<ArgumentException>(() => ComputeResources.ParseHostCopies("some", "IDRAK_SHARING_HOST_COPIES"), "host copies", "IDRAK_SHARING_HOST_COPIES", "some");
        double share = ComputeResources.SharingMoveShare;
        Throws<ArgumentOutOfRangeException>(() => ComputeResources.SharingMoveShare = 1, "a share of 1");
        Throws<ArgumentOutOfRangeException>(() => ComputeResources.SharingMoveShare = 0, "a share of 0");
        Check(ComputeResources.SharingMoveShare == share, "a refused share changes nothing");
        Check(ModelShare.Join("x", Device.Cpu) is null, "a model on the CPU shares nothing");
        Check(ModelShare.NameOf(Path.Combine("a", "words", "0123abcdef45")) == "words" && ModelShare.NameOf(Path.Combine("a", "words")) == "words", "a model's name from its folder, or the one above a folder named by a hash");
    }

    // ---------------------------------------------------------------------------------------------- alone

    internal static void SharingAlone(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(1);
        device.Backend.ReleaseCachedMemory();                              // no block of another size to be taken instead of a new one
        long start = SharingInUse(device);
        float[] expected;
        long held, peak;
        using (var plain = SharingNet(device, 1))
        {
            expected = Settled(() => SharingPass(plain, input, device));
            held = SharingInUse(device) - start;
            device.Backend.ResetPeakMemoryUsage();
            SharingPass(plain, input, device);
            peak = device.Backend.GetMemoryUsage().Peak - start;
        }

        using var events = new SharingListening(device);
        start = SharingInUse(device);
        device.Backend.ReleaseCachedMemory();
        long down = (device.Backend as SharingBackend)?.Downloaded ?? 0;
        using (var network = SharingNet(device, 1))
        {
            var share = ModelShare.Join("alone", null, network)!;
            for (int i = 0; i < 3; i++)
            {
                Check(SharingPass(network, input, device).SequenceEqual(expected), $"pass {i} alone gives what it gave without sharing");
            }

            long now = SharingInUse(device) - start;
            device.Backend.ResetPeakMemoryUsage();
            SharingPass(network, input, device);
            long most = device.Backend.GetMemoryUsage().Peak - start;
            Check(now == held && most == peak, $"memory alone: {now} bytes held (without sharing {held}), {most} at the peak ({peak})");
            Check(share.State is { AwayBytes: 0, GivenBytes: 0, HostBytes: 0, Activity: ShareActivity.Idle } state && state.Requests == 4 && !share.HasCompany, $"the state alone: {share.State}");
        }

        Check(events.Hook.All.All(e => e.Action is DeviceShareAction.Joined or DeviceShareAction.Left), $"nothing but joining and leaving: {events.Hook}");
        if (device.Backend is SharingBackend scripted)
        {
            Check(scripted.Downloaded - down == 4 * 2 * SharingWidth * 4L + SharingFallback(scripted, input, device), "nothing is copied beside the results");
        }
    }

    // What the host fallback itself copies down for four passes of the network (its operations run on the host).
    private static long SharingFallback(SharingBackend backend, float[] input, Device device)
    {
        using var plain = SharingNet(device, 1);
        long before = backend.Downloaded;
        for (int i = 0; i < 4; i++)
        {
            SharingPass(plain, input, device);
        }

        return backend.Downloaded - before - 4 * 2 * SharingWidth * 4L;
    }

    // A recorder of the sharing's events, listening until it is disposed.
    private sealed class SharingListening : IDisposable
    {
        private readonly IDisposable _subscription;

        public SharingListening(Device device)
        {
            Hook = new SharingEvents(device);
            _subscription = Telemetry.Subscribe(Hook);
        }

        public SharingEvents Hook { get; }

        public void Dispose() => _subscription.Dispose();
    }

    // ---------------------------------------------------------------------------------------------- turns

    internal static void SharingTurns(Device device)
    {
        device = SharingDevice(device);
        float[] a = SharingInput(1), b = SharingInput(2);
        using var first = SharingNet(device, 1);
        float[] wantA = Settled(() => SharingPass(first, a, device));
        long bytes = SharingBytes(first);
        SharingWithin(device, bytes / 2 + (bytes / 4), () =>               // the second beside the first: no room for its weights
        {
            using var listening = new SharingListening(device);
            using var one = ModelShare.Join("one", null, first)!;
            using var two = ModelShare.Join("two", device)!;
            using var second = two.Load(bytes, () =>
            {
                var made = SharingNet(device, 2);
                two.Add(made);
                return made;
            });
            Check(one.State.AwayBytes > 0 && one.State.GivenBytes >= bytes / 4 && two.State.DeviceBytes >= bytes, $"the load took the room it needed: {one.State}, {two.State}");
            float[] wantB = SharingPass(second, b, device);
            using (var alone = SharingNet(Device.Cpu, 2))
            {
                AssertClose(SharingPass(alone, b, Device.Cpu), wantB, 1e-4f, "the second model's result beside the CPU's");
            }

            long down = 0;
            for (int round = 0; round < 6; round++)
            {
                Check(SharingPass(first, a, device).SequenceEqual(wantA), $"round {round}: the first model's result bit for bit");
                Check(one.State.AwayBytes == 0 && two.State.AwayBytes > 0, $"round {round}: the first is back whole: {one.State}, {two.State}");
                Check(SharingPass(second, b, device).SequenceEqual(wantB), $"round {round}: the second model's result bit for bit");
                Check(two.State.AwayBytes == 0 && one.State.AwayBytes > 0, $"round {round}: the second is back whole: {one.State}, {two.State}");
                long usage = device.Backend.GetMemoryUsage().InUse;
                Check(usage <= ComputeResources.DeviceMemoryLimit(device), $"round {round}: {usage} bytes in use");
                if (round == 2)
                {
                    down = (device.Backend as SharingBackend)?.Downloaded ?? 0;
                }
            }

            if (device.Backend is SharingBackend scripted)
            {
                // From the third round on both models' weights are in system memory already: six passes, and nothing else.
                long later = scripted.Downloaded - down, start = scripted.Downloaded;
                SharingPass(second, b, device);
                long pass = scripted.Downloaded - start;
                Check(later == 6 * pass, $"weights already in system memory were copied again: {later} bytes in six passes of {pass}");
            }

            var events = listening.Hook;
            foreach (var share in new[] { one, two })
            {
                var state = share.State;
                Check(events.Bytes(share.Name, DeviceShareAction.GaveBack) == state.GivenBytes && events.Bytes(share.Name, DeviceShareAction.TookBack) == state.TakenBytes
                    && state.GivenBytes == state.TakenBytes + state.AwayBytes, $"every byte is reported: {state}; {state.GivenBytes} given, {state.TakenBytes} taken; {events}");
            }

            Check(events.All.Any(e => e is { Action: DeviceShareAction.GaveBack, Other: "two", Model: "one" }) && events.All.All(e => e.Describe().Contains(device.ToString(), StringComparison.Ordinal)),
                $"the events say for whom: {events}");
            var listed = DeviceShares.On(device);
            Check(listed.Select(s => s.Name).SequenceEqual(["one", "two"]) && DeviceShares.On().Count(s => s.Device == device) == 2, $"the models of the device: {string.Join(", ", listed)}");
        });
    }

    internal static void SharingOrder(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(3);
        var nets = Enumerable.Range(1, 4).Select(i => SharingNet(device, i)).ToList();
        try
        {
            float[][] want = [.. nets.Select(n => Settled(() => SharingPass(n, input, device)))];
            long each = SharingBytes(nets[0]), layer = each / 4;
            var shares = nets.Select((n, i) => ModelShare.Join($"m{i}", null, n)!).ToList();
            foreach (var share in shares)
            {
                Check(share.GiveBack() == each && share.State is { DeviceBytes: 0 } state && state.AwayBytes == each, $"{share.Name} gives everything when asked: {share.State}");
            }

            // Room for three of the four and a layer.
            SharingWithin(device, each * 3 + layer, () =>
            {
                shares[0].Options = shares[0].Options with { Keep = true };
                shares[1].Options = shares[1].Options with { Priority = 5 };
                foreach (int i in new[] { 0, 1, 2 })
                {
                    Check(SharingPass(nets[i], input, device).SequenceEqual(want[i]), $"m{i}");
                }

                // m3 needs a model's room: of m0 (kept), m1 (higher) and m2, m2 gives, and only what is needed.
                Check(SharingPass(nets[3], input, device).SequenceEqual(want[3]), "m3");
                Check(shares[0].State.GivenBytes == each && shares[1].State.GivenBytes == each && shares[2].State.AwayBytes is > 0 and var given && given <= each,
                    $"the lowest priority gave: {string.Join("; ", shares.Select(s => s.State))}");

                // Equal priorities: the longest unused of m1 and m3 gives.
                shares[1].Options = shares[1].Options with { Priority = 0 };
                SharingPass(nets[1], input, device);
                Check(SharingPass(nets[2], input, device).SequenceEqual(want[2]), "m2 again");
                Check(shares[3].State.AwayBytes > 0 && shares[1].State.AwayBytes == 0 && shares[0].State.AwayBytes == 0, $"the longest unused gave: {string.Join("; ", shares.Select(s => s.State))}");

                // A least: at most the rest is given.
                shares[2].Options = shares[2].Options with { LeastBytes = each / 2 };
                Check(shares[2].State.CanGiveBytes == each / 2 && shares[2].GiveBack() is > 0 and var most && most <= each / 2 && shares[2].State.DeviceBytes >= each / 2, $"it keeps its least: {shares[2].State}");
                shares[0].Options = new ShareOptions();
                Check(shares[0].GiveBack(1) is > 0 and var little && little <= each / 2, $"asked for a byte, a weight or two go: {shares[0].State}");
            });

            shares.ForEach(s => s.Dispose());
        }
        finally
        {
            nets.ForEach(n => n.Dispose());
        }
    }

    // ---------------------------------------------------------------------------------------------- threads

    internal static void SharingThreads(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(5);
        var nets = Enumerable.Range(1, 3).Select(i => SharingNet(device, i)).ToList();
        try
        {
            float[][] want = [.. nets.Select(n => Settled(() => SharingPass(n, input, device)))];
            long each = SharingBytes(nets[0]);
            var shares = nets.Select((n, i) => ModelShare.Join($"m{i}", null, n)!).ToList();
            shares.ForEach(s => s.GiveBack());
            SharingWithin(device, each * 5 / 2, () =>
            {
                var failures = new ConcurrentQueue<string>();
                var threads = Enumerable.Range(0, 4).Select(t => new Thread(() =>
                {
                    var random = new Random(t);
                    for (int i = 0; i < 40; i++)
                    {
                        int m = random.Next(3);
                        try
                        {
                            float[] got;
                            if (random.Next(2) == 0)
                            {
                                got = SharingPass(nets[m], input, device);
                            }
                            else
                            {
                                // A request of several steps, resting between two now and then.
                                using var run = shares[m].Open();
                                run.Boundary();
                                got = run.Step(() => SharingPass(nets[m], input, device));
                                if (random.Next(2) == 0)
                                {
                                    run.Rest();
                                    Thread.Sleep(random.Next(2));
                                    run.Resume();
                                }

                                run.Boundary();
                                if (!run.Step(() => SharingPass(nets[m], input, device)).SequenceEqual(got))
                                {
                                    failures.Enqueue($"thread {t}, request {i}: m{m}'s two steps differ");
                                }

                                if (shares[m].State is { AwayBytes: > 0 } robbed)
                                {
                                    failures.Enqueue($"thread {t}, request {i}: taken from while a request computes: {robbed}");
                                }
                            }

                            if (!got.SequenceEqual(want[m]))
                            {
                                failures.Enqueue($"thread {t}, request {i}: m{m}'s result differs");
                            }
                        }
                        catch (Exception e)
                        {
                            failures.Enqueue($"thread {t}, request {i}, m{m}: {e.GetType().Name} {e.Message}");
                        }
                    }
                })).ToList();
                var watch = Stopwatch.StartNew();
                threads.ForEach(t => t.Start());
                foreach (var thread in threads)
                {
                    Check(thread.Join(TimeSpan.FromSeconds(240)), $"a request waits for good after {watch.Elapsed.TotalSeconds:0} s: {string.Join("; ", shares.Select(s => s.State))}");
                }

                Check(failures.IsEmpty, $"{failures.Count} failures: {string.Join("; ", failures.Take(5))}");
                Check(shares.All(s => s.State is { Activity: ShareActivity.Idle }), $"nothing is left open: {string.Join("; ", shares.Select(s => s.State))}");
            });

            shares.ForEach(s => s.Dispose());
        }
        finally
        {
            nets.ForEach(n => n.Dispose());
        }
    }

    // ---------------------------------------------------------------------------------------------- refusals

    internal static void SharingRefused(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(7);
        long start = SharingInUse(device);
        using var first = SharingNet(device, 1);
        using var second = SharingNet(device, 2);
        float[] wantA = Settled(() => SharingPass(first, input, device)), wantB = Settled(() => SharingPass(second, input, device));
        long bytes = SharingBytes(first);
        using var one = ModelShare.Join("one", null, first)!;
        using var two = ModelShare.Join("two", null, second)!;
        SharingWithin(device, bytes / 2, () =>
        {
            // A step of `one` that takes more than anything measured before: refused beside `two`.
            using var made = new TensorScope();                             // what steps that ended made goes to the scope around them
            int attempts = 0;
            float[] Big()
            {
                attempts++;
                using var noGrad = Autograd.NoGrad();
                var small = Tensor.Zeros([1000], device);                  // left to the attempt
                using var large = Tensor.Zeros([(int)(bytes / 4)], device);
                return SharingPass(first, input, device);
            }

            // The other runs nothing: it gives within the step, which goes on.
            using (var run = one.Open())
            {
                Check(run.Step(Big).SequenceEqual(wantA) && attempts == 1, $"room is made within the step ({attempts} attempts)");
                Check(two.State.AwayBytes > 0 && one.State.GivenBytes == 0, $"the other gave: {two.State}");
            }

            // Its next request is expected to take as much: the room is made before its step.
            attempts = 0;
            Check(SharingPass(second, input, device).SequenceEqual(wantB), "the other's result bit for bit");
            using (var run = one.Open())
            {
                Check(two.State.AwayBytes > 0, $"the room is made before its next step: {one.State}; {two.State}");
                Check(run.Step(Big).SequenceEqual(wantA) && attempts == 1, $"and the step is not refused ({attempts} attempts)");
            }

            // The other computes on another thread: the step is withdrawn, waits for it and runs again.
            using var larger = SharingNet(device, 3, layers: 1);
            using var three = ModelShare.Join("three", null, larger)!;     // nothing is known of what it takes
            Check(SharingPass(second, input, device).SequenceEqual(wantB), "the other is back");
            using var entered = new ManualResetEventSlim();
            using var leave = new ManualResetEventSlim();
            float[]? beside = null;
            var thread = new Thread(() => beside = two.Run(() =>
            {
                entered.Set();
                leave.Wait();
                return SharingPass(second, input, device);
            }));
            thread.Start();
            entered.Wait();
            attempts = 0;
            int held = 0;
            using (var run = three.Open())
            {
                Check(run.Step(() =>
                {
                    attempts++;
                    if (attempts == 1)
                    {
                        ThreadPool.QueueUserWorkItem(_ =>
                        {
                            Thread.Sleep(50);
                            leave.Set();                                    // while the step waits for room
                        });
                    }

                    var kept = Tensor.Zeros([1000], device);
                    using var large = Tensor.Zeros([(int)(bytes * 5 / 16)], device);
                    held = kept.Size + large.Size;
                    return true;
                }) && attempts > 1 && held > 0, $"withdrawn and run again ({attempts} attempts)");
            }

            thread.Join();
            Check(beside is not null && beside.SequenceEqual(wantB), "the other's result while a step waited for it");
        });

        one.GiveBack();
        two.GiveBack();
        long left = SharingInUse(device) - start;
        Check(left == 0, $"nothing of the attempts is left on the device: {left} bytes; {string.Join("; ", DeviceShares.On(device))}");
    }

    internal static void SharingMeasured(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(8);
        using var first = SharingNet(device, 1);
        using var second = SharingNet(device, 2);
        float[] wantA = Settled(() => SharingPass(first, input, device)), wantB = Settled(() => SharingPass(second, input, device));
        long work = SharingBytes(first) / 2;
        using var one = ModelShare.Join("one", null, first)!;
        using var two = ModelShare.Join("two", null, second)!;
        void Answer()
        {
            using var request = one.Open();
            Check(request.Step(() =>
            {
                using var scope = new TensorScope();
                Tensor.Zeros([(int)(work / 8)], device);
                Tensor.Zeros([(int)(work / 8)], device);
                return SharingPass(first, input, device);
            }).SequenceEqual(wantA), "the result");
        }

        SharingWithin(device, work / 2, () =>
        {
            Check(one.MeasuredWork is null, $"nothing measured yet: {one.MeasuredWork}");
            Answer();                                                       // refused on its way: the other gives, and the step runs again (a GPU may measure a kernel in it, with memory of its own)
            Check(two.State.AwayBytes > 0 && one.MeasuredWork >= work && one.MeasuredWork < 3 * work, $"measured across the loan: {one.MeasuredWork} of {work}; {two.State}");
            Check(SharingPass(second, input, device).SequenceEqual(wantB), "the other's result");
            using var listening = new SharingListening(device);
            Answer();
            int loans = listening.Hook.All.Count(e => e.Action == DeviceShareAction.GaveBack);
            Check(loans == 1, $"the room is asked for once, before the run: {loans} loans");
        });
    }

    internal static void SharingGoesOn(Device device)
    {
        device = SharingDevice(device);
        if (device.Backend is not SharingBackend scripted)
        {
            return;                                                         // moves must take as long as the test says
        }

        float[] input = SharingInput(8);
        using var first = SharingNet(device, 1);
        using var second = SharingNet(device, 2);
        float[] wantA = SharingPass(first, input, device), wantB = SharingPass(second, input, device);
        long work = SharingBytes(first) / 2;
        using var one = ModelShare.Join("one", null, first)!;
        using var two = ModelShare.Join("two", null, second)!;
        float[] Step(ShareRun run) => run.Step(() =>
        {
            using var scope = new TensorScope();
            Tensor.Zeros([(int)(work / sizeof(float))], device);
            return SharingPass(first, input, device);
        });

        using (var run = one.Open())
        {
            Step(run);                                                      // what a run of it takes is known from here on
        }

        scripted.CopyTime = TimeSpan.FromMilliseconds(40);        // a move takes far longer than a busy machine delays a thread
        try
        {
            one.GiveBack();
            Check(SharingPass(first, input, device).SequenceEqual(wantA), "what a move takes is measured");
            SharingWithin(device, work / 4, () =>
            {
                using var listening = new SharingListening(device);
                float[]? got = null;
                Thread other;
                using (var run = one.Open())
                {
                    Check(Step(run).SequenceEqual(wantA), "the first step");
                    run.Rest();
                    using var stray = Tensor.Zeros([(int)(work / sizeof(float))], device);     // what is free is less than the next step takes
                    other = new Thread(() => got = SharingPass(second, input, device));
                    other.Start();
                    Check(SpinWait.SpinUntil(() => two.State.Activity == ShareActivity.Waiting, TimeSpan.FromSeconds(20)), $"the other waits: {two.State}");
                    run.Resume();
                    Check(Step(run).SequenceEqual(wantA), "the next step");
                    Check(listening.Hook.Count("one", DeviceShareAction.GaveBack) == 0, $"nothing was taken within its turn: {listening.Hook}");
                }

                Check(other.Join(TimeSpan.FromSeconds(60)) && got is not null && got.SequenceEqual(wantB), $"the other goes on after it: {two.State}");
            });
        }
        finally
        {
            scripted.CopyTime = TimeSpan.Zero;
        }
    }

    internal static void SharingPools(Device device)
    {
        if (!device.IsGpu)
        {
            return;                                                         // the pools of the devices with memory of their own
        }

        const int Small = 4096, Large = 1 << 20;                             // floats: a step's small blocks, a prompt's large one
        void Cycle(int count)
        {
            using var scope = new TensorScope();
            for (int i = 0; i < count; i++)
            {
                Tensor.Zeros([Small + i], device);
            }
        }

        long CachedAfterMiss(long room)
        {
            using (var scope = new TensorScope())
            {
                Tensor.Zeros([Large], device);
                Tensor.Zeros([Large + 1024], device);
            }

            Cycle(32);
            var usage = device.Backend.GetMemoryUsage();
            long before = usage.Cached;
            SharingWithin(device, before - room, () =>
            {
                using var missed = Tensor.Zeros([3 * Small], device);         // of a size not cached
                long left = device.Backend.GetMemoryUsage().Cached;
                Check(before - left <= (Large + 1024L) * sizeof(float) + room && left >= 32L * Small * sizeof(float), $"one large block went, no more: {before} cached, {left} after");
            });
            return device.Backend.GetMemoryUsage().Cached;
        }

        device.Backend.ReleaseCachedMemory();
        CachedAfterMiss(0);

        // Weights placed side by side, every second one given back: what lies between the others stays with the device.
        var kept = new List<Tensor>();
        var given = new List<Tensor>();
        using (device.Backend.LongLivedAllocations())
        {
            for (int i = 0; i < 24; i++)
            {
                (i % 2 == 0 ? kept : given).Add(Tensor.Zeros([(1 << 19) + 4096 * 3], device));
            }
        }

        given.ForEach(t => t.Dispose());
        device.Backend.ReleaseCachedMemory();
        CachedAfterMiss(0);
        long holes = device.Backend.GetMemoryUsage().Cached;
        SharingWithin(device, 40L * Small * sizeof(float), () =>
        {
            Cycle(32);
            long settled = device.Backend.GetMemoryUsage().Cached;
            for (int step = 0; step < 4; step++)
            {
                Cycle(32);
                long now = device.Backend.GetMemoryUsage().Cached;
                Check(now == settled, $"step {step}: the pool keeps its blocks beside {holes} bytes of holes: {settled} cached, now {now}");
            }
        });
        kept.ForEach(t => t.Dispose());
        device.Backend.ReleaseCachedMemory();
    }

    internal static void SharingTogether(Device device)
    {
        if (!device.IsGpu)
        {
            return;                                                         // the pools of the devices with memory of their own
        }

        // Weights the device places side by side (over half a page, not whole pages), those of three models under a limit for two.
        const int Width = 600, Layers = 14, Models = 3;
        long bytes = Layers * (Width + 1L) * Width * sizeof(float);
        long? chunk = ComputeResources.GpuChunkBytes;
        ComputeResources.GpuChunkBytes = 8L << 20;
        device.Backend.ReleaseCachedMemory();
        var networks = new List<Sequential>();
        var shares = new List<ModelShare>();
        try
        {
            SharingWithin(device, 2 * bytes, () =>
            {
                long limit = ComputeResources.DeviceMemoryLimit(device)!.Value;
                var want = new List<float[]>();
                float[] input = [.. Enumerable.Range(0, Width).Select(i => MathF.Sin(i))];
                float[] Pass(int model, int round)
                {
                    using var noGrad = Autograd.NoGrad();
                    using var run = shares[model].Open();
                    using var scope = new TensorScope();
                    for (int i = 0; i < 6; i++)
                    {
                        Tensor.Zeros([(270 + 23 * i + 7 * model + round) * 1024], device);     // blocks of the same kind that pass
                    }

                    return networks[model].Forward(Tensor.From(input, [1, Width], device)).ToArray();
                }

                for (int m = 0; m < Models; m++)
                {
                    var share = ModelShare.Join($"weights{m}", device)!;
                    shares.Add(share);
                    networks.Add(share.Load(bytes, () =>
                    {
                        using var together = device.Backend.LongLivedAllocations();
                        var made = new Sequential(Enumerable.Range(0, Layers).Select(i => (Module)new Linear(Width, Width, device: device, random: new Random(m * 100 + i))));
                        share.Add(made);
                        return made;
                    }));
                    want.Add(Pass(m, 0));
                }

                for (int round = 1; round < 16; round++)
                {
                    for (int m = 0; m < Models; m++)
                    {
                        Check(Pass(m, round).AsSpan().SequenceEqual(want[m]), $"round {round}: model {m}'s result bit for bit");
                        var usage = device.Backend.GetMemoryUsage();
                        Check(usage.InUse + usage.Cached <= limit + (8L << 20), $"round {round}, model {m}: {usage.InUse:N0} in use and {usage.Cached:N0} cached of {limit:N0}");
                    }
                }
            });
        }
        finally
        {
            ComputeResources.GpuChunkBytes = chunk;
            shares.ForEach(s => s.Dispose());
            networks.ForEach(n => n.Dispose());
            device.Backend.ReleaseCachedMemory();
        }
    }

    internal static void SharingRefusedReturn(Device device)
    {
        device = SharingDevice(device);
        if (device.Backend is not SharingBackend scripted)
        {
            return;                                                         // moves must take as long as the test says
        }

        float[] input = SharingInput(8);
        using var first = SharingNet(device, 1);
        using var second = SharingNet(device, 2, layers: 12);
        float[] want = SharingPass(second, input, device);
        long bytes = SharingBytes(second);
        using var one = ModelShare.Join("one", null, first)!;
        using var two = ModelShare.Join("two", null, second)!;
        two.GiveBack();
        SharingWithin(device, bytes + bytes / 4, () =>
        {
            using var running = new ManualResetEventSlim();
            long before = scripted.Uploaded;
            var taking = Task.Run(() =>
            {
                using var run = one.Open();
                running.Set();
                Check(SpinWait.SpinUntil(() => scripted.Uploaded > before, TimeSpan.FromSeconds(20)), "the second model returns");

                // Not known before the run, so not counted when the other was let in: its return meets the limit part-way.
                using var scope = new TensorScope();
                Tensor.Zeros([(int)(bytes / 2 / sizeof(float))], device);
                SpinWait.SpinUntil(() => two.State.Activity == ShareActivity.Waiting, TimeSpan.FromSeconds(5));
            });
            running.Wait();
            scripted.CopyTime = TimeSpan.FromMilliseconds(15);
            try
            {
                using var request = two.Open();                            // its memory returns here, before its first step
                Check(two.State.AwayBytes == 0 && taking.IsCompleted, $"back whole once the other ended: {two.State}");
                Check(SharingPass(second, input, device).SequenceEqual(want), "the second model's result");
            }
            finally
            {
                scripted.CopyTime = TimeSpan.Zero;
                taking.Wait();
            }

            Check(two.State.Waited > TimeSpan.Zero, $"it waited: {two.State}");
        });
    }

    internal static void SharingUnderLimit(Device device)
    {
        device = SharingDevice(device);
        var options = new GenerationOptions { Temperature = 0f, NumPredict = 12, Seed = 5 };
        const string Prompt = "the fox";
        string want;
        long weights;
        int layers;
        device.Backend.ReleaseCachedMemory();
        long before = SharingInUse(device);
        using (var free = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device }))
        {
            weights = SharingInUse(device) - before;
            layers = free.DeviceLayersNow!.Value;
            var generator = free.CreateGenerator();
            want = Settled(() => generator.Generate(Prompt, options).Text);
        }

        device.Backend.ReleaseCachedMemory();
        using var listening = new SharingListening(device);
        foreach (long room in new[] { 8 * weights, weights + weights / layers + 4096 })
        {
            SharingWithin(device, room, () =>
            {
                using var model = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device });
                Check(model.DeviceLayersNow == layers && model.Share is { HasCompany: false, MakesRoom: true }, $"{room} bytes for {weights} of weights: every layer on the device ({model.Placement})");
                using var stray = room > 2 * weights ? null : Tensor.Zeros([(int)(weights / layers / sizeof(float))], device);     // and little of it is left for a run
                var generator = model.CreateGenerator();
                for (int i = 0; i < 2; i++)
                {
                    string got = generator.Generate(Prompt, options).Text;
                    Check(got == want, $"{room} bytes, answer {i}: '{got}', without the limit '{want}' ({model.DeviceLayersNow} layers on the device; {listening.Hook})");
                }

                int moves = listening.Hook.Count(model.Share!.Name, DeviceShareAction.LeftDevice);
                Check(room > 2 * weights ? moves == 0 : moves > 0 || device.Backend is not SharingBackend, $"{room} bytes: layers left {moves} times: {listening.Hook}");
            });
        }
    }

    internal static void SharingSheds(Device device)
    {
        device = SharingDevice(device);
        if (device.Backend is not SharingBackend)
        {
            return;                                                         // a device whose blocks are exactly what is asked for
        }

        using var network = SharingNet(device, 1);
        using var other = SharingNet(device, 2);
        using var one = ModelShare.Join("one", null, network)!;
        using var two = ModelShare.Join("two", new ShareOptions { Keep = true }, other)!;
        const int Piece = 16 * 1024;                                        // floats
        var layers = new Stack<Tensor>(Enumerable.Range(0, 32).Select(_ => TensorScope.Untrack(Tensor.Zeros([Piece], device))));
        var asked = new List<long>();
        one.Shrink = bytes =>
        {
            asked.Add(bytes);
            long freed = 0;
            for (; freed < bytes && layers.Count > 0; freed += Piece * sizeof(float))
            {
                layers.Pop().Dispose();
            }

            return freed;
        };
        SharingWithin(device, 0, () =>
        {
            void Step(int pieces)
            {
                using var run = one.Open();
                run.Step(() =>
                {
                    using var scope = new TensorScope();
                    for (int i = 0; i < pieces; i++)
                    {
                        Tensor.Zeros([Piece], device);
                    }

                    return 0;
                });
            }

            Step(5);
            Step(8);
        });
        long piece = Piece * sizeof(float);
        Check(asked.SequenceEqual([piece, 2 * piece, 4 * piece, piece]), $"asked of its layers: {string.Join(", ", asked.Select(b => b / piece))} pieces");
        while (layers.TryPop(out var layer))
        {
            layer.Dispose();
        }
    }

    internal static void SharingMovedCaches(Device device)
    {
        device = SharingDevice(device);
        const int Width = 4;
        using var layer = new Linear(Width, Width, device: device);
        using var context = new DecodingContext(device, 1, 256) { GrowCaches = true, GrowthStart = 8 };
        var beside = context.On(Device.Cpu);                                // the layer computes on the CPU first
        float[] Step(DecodingContext where, int steps)
        {
            using var scope = new TensorScope();
            context.BeginStep(steps);
            var cache = where.CacheFor(layer, 1, Width);
            var rows = where.RowsFor(layer, "rows", 2, stride: 1);
            Check(cache.Capacity >= context.Length + steps && rows.Shape[1] >= context.Length + steps,
                $"a step up to {context.Length + steps} on {where.Device}: {cache.Capacity} positions, {rows.Shape[1]} rows");
            context.EndStep(steps);
            return [.. cache.Keys.ToArray(), .. rows.ToArray()];
        }

        Step(beside, 5);
        var kept = beside.FindCache(layer)!;
        kept.Keys.Load([.. Enumerable.Range(1, kept.Keys.Size).Select(i => (float)i)]);
        float[] keys = kept.Keys.ToArray();

        // Room for the rest of a prompt is made here at once; the counterpart grows with its own steps.
        context.Reserve(60);
        Check(context.CacheSlots >= 60 && kept.Capacity < 60, $"{context.CacheSlots} slots here, {kept.Capacity} there");

        // Refused memory for it, the layer's cache stays where it is, as it is.
        SharingWithin(device, 64, () => Throws<ResourceLimitExceededException>(() => context.MoveCache(layer, device), "no room for the cache"));
        Check(ReferenceEquals(beside.FindCache(layer), kept) && kept.Keys.ToArray().SequenceEqual(keys), "a refused move leaves the cache");

        Check(context.MoveCache(layer, device) > 0, "the cache moves");
        var moved = context.FindCache(layer)!;
        Check(moved.Keys.Device == device && moved.Capacity >= context.CacheSlots, $"{moved.Capacity} positions on {moved.Keys.Device} where the context counts on {context.CacheSlots}");
        Check(moved.Keys.ToArray().AsSpan(0, keys.Length).SequenceEqual(keys), "every position as it was");
        Step(context, 50);                                                  // a step to the end of what was reserved

        // And back: the counterpart, grown for less, takes a longer one.
        Check(context.MoveCache(layer, Device.Cpu) > 0 && beside.FindCache(layer)!.Keys.ToArray().AsSpan(0, keys.Length).SequenceEqual(keys), "and back");
        Step(beside, 4);
    }

    internal static void SharingEncoderPass(Device device)
    {
        device = SharingDevice(device);
        const int Vocabulary = 40, Width = 32, Texts = 16, Length = 24;
        float[] ids = [.. Enumerable.Range(0, Texts * Length).Select(i => (float)(i * 7 % Vocabulary))];
        int[] lengths = [.. Enumerable.Range(0, Texts).Select(i => Length - i % 5)];
        long Work(int layers)
        {
            using var encoder = LibraryEncoder(device, Vocabulary, Width, Length, seed: 3, layers);
            long most = 0;
            for (int pass = 0; pass < 2; pass++)                            // the first also makes what is kept (tables)
            {
                using var noGrad = Autograd.NoGrad();
                using var scope = new TensorScope();
                var input = Tensor.From(ids, [Texts, Length], device);
                long before = SharingInUse(device);
                device.Backend.MarkMemoryPeak();
                encoder.Encode(input, lengths).ToArray();
                most = (device.Backend.MemoryPeakSinceMark() ?? before) - before;
            }

            return most;
        }

        long two = Work(2), eight = Work(8);
        Check(two > 0 && eight <= two + two / 4, $"beside its weights a pass takes {two} bytes with 2 blocks, {eight} with 8");
    }

    internal static void SharingNoRoom(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(9);
        using var small = SharingNet(device, 1);
        using var large = SharingNet(device, 2, layers: 12);
        float[] wantSmall = Settled(() => SharingPass(small, input, device)), wantLarge = Settled(() => SharingPass(large, input, device));
        long bytes = SharingBytes(small);
        using var one = ModelShare.Join("small", new ShareOptions { Keep = true }, small)!;
        using var two = ModelShare.Join("large", null, large)!;
        Check(two.GiveBack() == SharingBytes(large), $"the large one leaves: {two.State}");
        SharingWithin(device, bytes, () =>
        {
            for (int i = 0; i < 2; i++)
            {
                ThrowsNaming<ResourceLimitExceededException>(() => SharingPass(large, input, device), "a model that does not fit", "large", "small", device.ToString(), "(kept)", "turns", "(this one)");
                Check(SharingPass(small, input, device).SequenceEqual(wantSmall), "the other goes on");
            }

            ThrowsNaming<ResourceLimitExceededException>(() => two.Open(), "a request of it", "large");
            Check(two.State is { Activity: ShareActivity.Idle }, $"nothing is left open: {two.State}");
        });
        Check(SharingPass(large, input, device).SequenceEqual(wantLarge), "with room it runs, bit for bit as before");
    }

    // ---------------------------------------------------------------------------------------------- leaving

    internal static void SharingLeft(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(11);
        long start = SharingInUse(device), host = SharingInUse(Device.Cpu);
        using var listening = new SharingListening(device);
        var parts = new[] { SharingNet(device, 1), SharingNet(device, 2) };
        long bytes = SharingBytes(parts[0]);
        var share = ModelShare.Join("two parts", null, parts)!;
        SharingPass(parts[0], input, device);
        Check(share.GiveBack() == 2 * bytes && SharingInUse(device) == start, $"both parts gave: {share.State}");
        Check(share.State.HostBytes == 2 * bytes, $"the values are in system memory: {share.State}");
        SharingPass(parts[1], input, device);                               // back: the whole model returns for one part's pass
        Check(share.State.AwayBytes == 0, $"{share.State}");
        share.GiveBack();
        parts[0].Dispose();
        Check(DeviceShares.On(device).Any(s => s.Id == share.Id), "one part disposed: the model is still there");
        SharingPass(parts[1], input, device);
        parts[1].Dispose();
        Check(DeviceShares.On(device).All(s => s.Id != share.Id) && listening.Hook.Count("two parts", DeviceShareAction.Left) == 1, $"its last part disposed, the model left: {listening.Hook}");
        Check(SharingInUse(device) == start && SharingInUse(Device.Cpu) <= host, "its memory on the device and in system memory is free");
        share.Dispose();                                                    // again: nothing

        // A model nobody holds and nobody disposed.
        Forgotten(device);
        SharingInUse(device);
        Check(DeviceShares.On(device).All(s => s.Name != "forgotten"), $"a model nobody holds is forgotten: {string.Join("; ", DeviceShares.On(device))}");

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static void Forgotten(Device device) => ModelShare.Join("forgotten", null, SharingNet(device, 3));
    }

    internal static void SharingCancelled(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(13);
        using var first = SharingNet(device, 1);
        using var second = SharingNet(device, 2);
        float[] wantA = Settled(() => SharingPass(first, input, device)), wantB = Settled(() => SharingPass(second, input, device));
        long bytes = SharingBytes(first);
        using var one = ModelShare.Join("one", null, first)!;
        using var two = ModelShare.Join("two", null, second)!;
        two.GiveBack();
        SharingWithin(device, bytes / 4, () =>
        {
            using (var run = one.Open())
            {
                using var stop = new CancellationTokenSource();
                Exception? thrown = null;
                var waiting = new Thread(() =>
                {
                    try
                    {
                        using var other = two.Open(stop.Token);
                    }
                    catch (Exception e)
                    {
                        thrown = e;
                    }
                });
                waiting.Start();
                Check(SpinWait.SpinUntil(() => two.State.Activity == ShareActivity.Waiting, TimeSpan.FromSeconds(30)), $"the second waits: {two.State}");
                Check(SharingPass(first, input, device).SequenceEqual(wantA), "the first goes on while it does");
                stop.Cancel();
                Check(waiting.Join(TimeSpan.FromSeconds(30)) && thrown is OperationCanceledException, $"cancelled: {thrown}");
                Check(two.State is { Activity: ShareActivity.Idle } state && state.Waited > TimeSpan.Zero && one.State.AwayBytes == 0, $"nothing was taken: {one.State}; {two.State}");
                Check(run.Step(() => SharingPass(first, input, device)).SequenceEqual(wantA), "the first's next step");
            }

            Check(SharingPass(second, input, device).SequenceEqual(wantB) && SharingPass(first, input, device).SequenceEqual(wantA), "both run afterwards");
        });
    }

    // ---------------------------------------------------------------------------------------------- policies

    // The shortest unused first, as an app may want it; every question noted.
    private sealed class SharingNewestFirst : ISharingPolicy
    {
        public readonly List<string> Asked = [];

        public string Name => "newest-first-test";

        public string Summary => "a test: the model used last gives first";

        public IReadOnlyList<ShareGift> Choose(ShareNeed need)
        {
            lock (Asked)
            {
                Asked.Add($"{need.Model.Name} needs {need.Bytes}");
            }

            return [.. need.Givers.OrderBy(g => g.Idle).Take(1).Select(g => new ShareGift(g, long.MaxValue))];
        }

        public TimeSpan? Turn(ModelShareState running, ShareNeed waiting) => TimeSpan.Zero;
    }

    internal static void SharingPolicyOfAnApp(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(15);
        var nets = Enumerable.Range(1, 3).Select(i => SharingNet(device, i)).ToList();
        var policy = new SharingNewestFirst();
        try
        {
            float[][] want = [.. nets.Select(n => Settled(() => SharingPass(n, input, device)))];
            long each = SharingBytes(nets[0]);
            var shares = nets.Select((n, i) => ModelShare.Join($"m{i}", null, n)!).ToList();
            shares.ForEach(s => s.GiveBack());
            SharingPolicies.Register(policy);
            SharingPolicies.Use(policy.Name, device);
            SharingWithin(device, each * 5 / 2, () =>
            {
                SharingPass(nets[0], input, device);
                SharingPass(nets[1], input, device);
                Check(SharingPass(nets[2], input, device).SequenceEqual(want[2]), "the third model");
                Check(shares[1].State.AwayBytes == each && shares[0].State.AwayBytes == 0 && policy.Asked.Count > 0,
                    $"the app's policy decided (the last used gave, all it had): {string.Join("; ", shares.Select(s => s.State))}; asked: {string.Join(", ", policy.Asked)}");

                // none: nobody gives, nobody waits; what does not fit is refused at once.
                SharingPolicies.Use(SharingPolicies.None, device);
                ThrowsNaming<ResourceLimitExceededException>(() => SharingPass(nets[1], input, device), "no room and nobody gives", "none", "m1", "m0");
                Check(shares[0].State.AwayBytes == 0 && shares[2].State.AwayBytes == 0, "nothing was taken");

                // idle: an open request keeps its room though it rests; the other model gives.
                SharingPolicies.Use(SharingPolicies.Idle, device);
                using (var run = shares[0].Open())
                {
                    Check(SharingPass(nets[1], input, device).SequenceEqual(want[1]) && shares[2].State.AwayBytes > 0 && shares[0].State.AwayBytes == 0,
                        $"the model without a request gave: {string.Join("; ", shares.Select(s => s.State))}");
                }
            });
            shares.ForEach(s => s.Dispose());
        }
        finally
        {
            SharingPolicies.Use(null, device);
            SharingPolicies.Unregister(policy.Name);
            nets.ForEach(n => n.Dispose());
        }
    }

    internal static void SharingNested(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(17);
        using var outer = SharingNet(device, 1);
        using var inner = SharingNet(device, 2);
        using var third = SharingNet(device, 3);
        float[] wantOuter = Settled(() => SharingPass(outer, input, device)), wantInner = Settled(() => SharingPass(inner, input, device)), wantThird = Settled(() => SharingPass(third, input, device));
        long bytes = SharingBytes(outer);
        using var one = ModelShare.Join("outer", null, outer)!;
        using var two = ModelShare.Join("inner", null, inner)!;
        using var other = ModelShare.Join("third", null, third)!;
        two.GiveBack();
        SharingWithin(device, bytes / 4, () =>
        {
            using (var run = one.Open())
            {
                Check(SharingPass(outer, input, device).SequenceEqual(wantOuter), "the outer model");
                Check(SharingPass(inner, input, device).SequenceEqual(wantInner), "the inner model, inside the outer's request");
                Check(one.State.AwayBytes == 0 && other.State.AwayBytes > 0, $"its room came from the third: {one.State}; {two.State}; {other.State}");
                using var again = one.Open();                               // a request inside its own is part of it
                Check(SharingPass(outer, input, device).SequenceEqual(wantOuter), "a nested request of the same model");
            }

            Check(SharingPass(third, input, device).SequenceEqual(wantThird), "the third returns");
        });
    }

    // ---------------------------------------------------------------------------------------------- training, reads outside a run

    internal static void SharingTraining(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(19);
        using var trained = SharingNet(device, 1);
        using var other = SharingNet(device, 2);
        using var reference = SharingNet(device, 1);
        float[] wantOther = Settled(() => SharingPass(other, input, device));
        long bytes = SharingBytes(trained);
        using var one = ModelShare.Join("trained", null, trained)!;
        using var two = ModelShare.Join("other", null, other)!;

        void Train(Sequential network)
        {
            network.Train();
            using var scope = new TensorScope();
            using var optimizer = new Sgd(network.Parameters(), 0.01f);
            for (int step = 0; step < 2; step++)
            {
                optimizer.ZeroGrad();
                var y = network.Forward(Tensor.From(input, [2, SharingWidth], device));
                (y * y).Mean().Backward();
                optimizer.Step();
            }

            network.Eval();
        }

        Check(one.GiveBack() == bytes, "the values before training are in system memory");
        Train(trained);
        Train(reference);
        Check(one.State.CanGiveBytes == 0 && one.GiveBack() == 0, $"trained: it keeps its memory ({one.State})");
        float[] want = Settled(() => SharingPass(reference, input, device));
        Check(SharingPass(trained, input, device).SequenceEqual(want), "what it learned, as a network trained alone");
        Check(one.State.CanGiveBytes >= bytes && one.GiveBack() >= bytes, $"a run without gradients: it may give again ({one.State})");
        SharingWithin(device, bytes * 2, () =>
        {
            Check(SharingPass(other, input, device).SequenceEqual(wantOther) && SharingPass(trained, input, device).SequenceEqual(want), "the trained values returned, not the ones copied before");
        });
    }

    internal static void SharingStray(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(21);
        using var network = SharingNet(device, 1);
        float[] want = Settled(() => SharingPass(network, input, device));
        var weight = network.Parameters().First();
        float[] values = weight.ToArray();
        long bytes = SharingBytes(network);
        using var share = ModelShare.Join("read", null, network)!;
        using var other = SharingNet(device, 2);
        using var beside = ModelShare.Join("beside", null, other)!;

        Check(share.GiveBack() == bytes, "everything away");
        Check(weight.ToArray().SequenceEqual(values), "a weight read while it is away");
        Check(share.State is var state && state.AwayBytes < bytes, $"it returned alone: {state}");
        using (Autograd.NoGrad())
        {
            using var doubled = weight * 2f;                                 // a kernel's input
            Check(doubled.ToArray().Zip(values).All(p => p.First == p.Second * 2f), "a kernel on it");
        }

        Check(share.GiveBack() == 0 && weight.ToArray().SequenceEqual(values), $"it stays on the device from then on: {share.State}");
        Check(SharingPass(network, input, device).SequenceEqual(want) && share.State.AwayBytes == 0, "a pass brings the rest back");

        // Written into: what is in system memory is no longer it.
        var last = network.Parameters().Last();
        float[] changed = [.. last.ToArray().Select(v => v + 1f)];
        Check(share.GiveBack() > 0, "away again");
        last.Load(changed);
        Check(last.ToArray().SequenceEqual(changed), "a weight written while it was away");
        SharingPass(network, input, device);
        share.GiveBack();
        SharingPass(network, input, device);
        Check(last.ToArray().SequenceEqual(changed), "and it returns as written");

        // Moved to the CPU while its values are away: they go there without the device.
        using var moving = SharingNet(device, 4);
        float[][] all = [.. moving.Parameters().Select(p => p.ToArray())];
        var third = ModelShare.Join("moving", null, moving)!;
        third.GiveBack();
        moving.To(Device.Cpu);
        Check(moving.Parameters().Zip(all).All(p => p.First.Device == Device.Cpu && p.First.ToArray().SequenceEqual(p.Second)), "a network moved while it was away");
        Check(third.State is { AwayBytes: 0, DeviceBytes: 0 }, $"nothing of it is left on the device: {third.State}");
        third.Dispose();
    }

    internal static void SharingIdle(Device device)
    {
        device = SharingDevice(device);
        float[] input = SharingInput(23);
        long start = SharingInUse(device);
        using var network = SharingNet(device, 1);
        float[] want = Settled(() => SharingPass(network, input, device));
        long bytes = SharingBytes(network);
        using var share = ModelShare.Join("idle", null, network)!;
        Check(DeviceShares.GiveBack(device) == bytes && share.State.AwayBytes == bytes && SharingInUse(device) == start, $"everything leaves when an app asks: {share.State}");
        Check(SharingPass(network, input, device).SequenceEqual(want), "and returns at the next request");
        using (var run = share.Open())
        {
            Check(DeviceShares.GiveBack(device) == 0, "nothing of an open request");
        }

        var before = ComputeResources.SharingIdleRelease;
        try
        {
            ComputeResources.SharingIdleRelease = TimeSpan.FromMilliseconds(50);
            for (int i = 0; i < 12; i++)                                    // the timer may be a moment early: it is set again then
            {
                ComputeResources.SharingIdleRelease = TimeSpan.FromMilliseconds(20 + i);
                Check(SharingPass(network, input, device).SequenceEqual(want), $"pass {i}");
                Check(SpinWait.SpinUntil(() => share.State.AwayBytes == bytes, TimeSpan.FromSeconds(30)), $"it leaves after the idle time, {i}: {share.State}");
            }

            Check(SharingPass(network, input, device).SequenceEqual(want), "and returns");
        }
        finally
        {
            ComputeResources.SharingIdleRelease = before;
        }
    }

    // ---------------------------------------------------------------------------------------------- language models

    internal static void SharingAnswers(Device device)
    {
        device = SharingDevice(device);
        var options = new GenerationOptions { Temperature = 0f, NumPredict = 24, ChunkSize = 4, Seed = 5 };
        string[] prompts = ["the fox", "a letter to", "the river runs"];
        using var first = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, Share = new ShareOptions { Name = "first" } });
        using var second = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, Share = new ShareOptions { Name = "second" } });
        ModelShare firstShare = first.Share!, secondShare = second.Share!;
        Check(first.Share is { Name: "first" } && second.Share is { Name: "second" } && DeviceShares.On(device).Count >= 2, $"both joined: {string.Join("; ", DeviceShares.On(device))}");
        var a = first.CreateGenerator();
        var b = second.CreateGenerator();
        string[] want = Settled(() => prompts.Select(p => a.Generate(p, options).Text).ToArray());
        string[] batch = Settled(() => a.GenerateBatch(prompts, options).Select(r => r.Text).ToArray());
        b.Generate(prompts[0], options);
        long takesA = firstShare.State.ExpectedBytes, takesB = secondShare.State.ExpectedBytes;
        Check(takesA > SharingBytes(first.Network) / 2 && takesB > 0, $"what an answer takes was measured: {takesA}, {takesB}");
        Check(firstShare.GiveBack() > 0 && secondShare.GiveBack() > 0, "both away");

        // One of them and a quarter of the other.
        SharingWithin(device, Math.Max(takesA, takesB) + (Math.Min(takesA, takesB) / 4), () =>
        {
            using var listening = new SharingListening(device);
            for (int round = 0; round < 3; round++)
            {
                for (int i = 0; i < prompts.Length; i++)
                {
                    Check(a.Generate(prompts[i], options).Text == want[i] && b.Generate(prompts[i], options).Text == want[i], $"round {round}, prompt {i}: the text of a model alone");
                }
            }

            Check(listening.Hook.Count("first", DeviceShareAction.GaveBack) > 0 && listening.Hook.Count("second", DeviceShareAction.TookBack) > 0, $"they took turns: {listening.Hook}");
            Check(a.GenerateBatch(prompts, options).Select(r => r.Text).SequenceEqual(batch) && b.GenerateBatch(prompts, options).Select(r => r.Text).SequenceEqual(batch), "batches");

            // Two answers read in alternation on one thread: each rests while the other computes.
            using (var one = a.Stream(prompts[0], options).GetEnumerator())
            using (var two = b.Stream(prompts[1], options).GetEnumerator())
            {
                string textOne = "", textTwo = "";
                bool more = true, others = true;
                while (more || others)
                {
                    more = more && one.MoveNext();
                    textOne += more ? one.Current.Text : "";
                    others = others && two.MoveNext();
                    textTwo += others ? two.Current.Text : "";
                }

                Check(textOne == want[0] && textTwo == want[1], $"read in alternation: '{textOne}' and '{textTwo}', not '{want[0]}' and '{want[1]}'");
            }

            // Two threads, each its model.
            var failures = new ConcurrentQueue<string>();
            var threads = new[] { a, b }.Select((generator, g) => new Thread(() =>
            {
                for (int i = 0; i < 6; i++)
                {
                    try
                    {
                        string text = generator.Generate(prompts[i % 3], options).Text;
                        if (text != want[i % 3])
                        {
                            failures.Enqueue($"thread {g}, request {i}: '{text}'");
                        }
                    }
                    catch (Exception e)
                    {
                        failures.Enqueue($"thread {g}, request {i}: {e.GetType().Name} {e.Message}");
                    }
                }
            })).ToList();
            threads.ForEach(t => t.Start());
            Check(threads.TrueForAll(t => t.Join(TimeSpan.FromSeconds(240))), $"an answer waits for good: {string.Join("; ", DeviceShares.On(device))}");
            Check(failures.IsEmpty, string.Join("; ", failures));

            // An answer stopped by its reader leaves nothing open; the model runs again.
            foreach (var chunk in a.Stream(prompts[2], options))
            {
                break;
            }

            using (var stop = new CancellationTokenSource())
            {
                foreach (var chunk in b.Stream(prompts[2], options, stop.Token))
                {
                    stop.Cancel();
                }
            }

            Check(DeviceShares.On(device).Where(s => s.Name is "first" or "second").All(s => s.Activity == ShareActivity.Idle), $"nothing is left open: {string.Join("; ", DeviceShares.On(device))}");
            Check(b.Generate(prompts[2], options).Text == want[2] && a.Generate(prompts[2], options).Text == want[2], "afterwards");
        });

        // Kept conversations: what was fed is not fed again though the cache left the device in between.
        a.KeepCache = b.KeepCache = true;
        string turn = prompts[0] + want[0];
        string wantTurn = Settled(() =>
        {
            a.ReleaseCache();
            a.Generate(prompts[0], options);
            return a.Generate(turn, options).Text;
        });
        long takes = Math.Max(firstShare.State.ExpectedBytes, takesA);
        firstShare.GiveBack();
        secondShare.GiveBack();
        SharingWithin(device, takes * 5 / 4, () =>
        {
            a.ReleaseCache();
            a.Generate(prompts[0], options);
            for (int i = 0; i < 3; i++)
            {
                b.Generate(prompts[1], options);
                var (text, _, stats) = a.Generate(turn, options);
                Check(text == wantTurn && stats.CachedTokens > 0, $"turn {i}: {stats.CachedTokens} tokens read from the kept cache, '{text}' (alone '{wantTurn}')");
            }
        });
    }

    internal static void SharingLoads(Device device)
    {
        device = SharingDevice(device);
        var options = new GenerationOptions { Temperature = 0f, NumPredict = 12, Seed = 5 };
        const string Prompt = "the fox";
        string want;
        using (var alone = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device }))
        {
            var generator = alone.CreateGenerator();
            want = Settled(() => generator.Generate(Prompt, options).Text);
            Check(alone.Share is { HasCompany: false }, "alone on the device");
        }

        using var large = SharingNet(device, 1, layers: 16);
        using var share = ModelShare.Join("large", null, large)!;
        long bytes = SharingBytes(large);
        SharingWithin(device, bytes / 16, () =>
        {
            long own = share.RoomToLoad() ?? -1;
            Check(own >= 0 && own <= ComputeResources.DeviceMemoryLimit(device), $"a model's own room: {own}");
            using var beside = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device });
            Check(beside.Share is { } its && its.RoomToLoad() >= bytes, $"the load counted on the other's room: {beside.Share?.RoomToLoad()} of {bytes}");
            var placed = beside.Network.Parameters().Concat(beside.Network.Buffers()).Select(p => p.Device).Distinct().ToList();
            Check(placed.Count == 1 && placed[0] == device, $"the whole model is on the device: {string.Join(", ", placed)}");
            Check(beside.CreateGenerator().Generate(Prompt, options).Text == want, "its text is the text of a model alone");
        });
        Check(DeviceShares.On(device).Select(s => s.Name).SequenceEqual(["large"]), $"disposed, it left: {string.Join("; ", DeviceShares.On(device))}");

        // Kept room and no other: the load fails, nothing of it stays.
        share.Options = new ShareOptions { Keep = true };
        SharingPass(large, SharingInput(1), device);
        long before = SharingInUse(device);
        SharingWithin(device, 4096, () =>
        {
            string? refused = null;
            try
            {
                using var beside = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightPlacement = WeightPlacements.AllOnDevice });
            }
            catch (Exception e) when (e is ResourceLimitExceededException or InsufficientMemoryException)
            {
                refused = e.Message;
            }

            Check(refused is not null && refused.Contains("large", StringComparison.Ordinal), $"refused with who holds the memory: {refused}");
        });
        Check(DeviceShares.On(device).Select(s => s.Name).SequenceEqual(["large"]) && SharingInUse(device) == before, $"a failed load leaves nothing: {string.Join("; ", DeviceShares.On(device))}, {SharingInUse(device) - before} bytes");
        share.Options = new ShareOptions();
    }
}
