// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.RegularExpressions;
using Idrak;
using Idrak.Gpu.Vulkan;

// The Vulkan runtime chooses by what the device reports or what is measured on it, never by vendor or card: devices
// another kind reaches are found by UUID, memory paths and sizes come from the reported heaps and limits, and the runtime
// policy (descriptor mode, batch size, batches in flight) is measured at start and kept per device and driver.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanRuntimeGroup =
    [
        ("vulkan runtime: a GPU another provider reaches (same UUID) is found by UUID (first match; none for an empty or unknown UUID)", VulkanSameGpuByUuid),
        ("vulkan runtime: devices are numbered by what they report (type, then UUID), whatever order the loader lists them in", VulkanDeviceOrder),
        ("vulkan runtime: mapped memory, staging and page sizes come from the reported heaps and limits", VulkanSizesFromReport),
        ("vulkan runtime: storage memory candidates come from the reported heaps (host memory only on shared-memory devices, listed a second time on it when larger than their own); the choice compares what a step pays (its inputs' upload, the device's reads, its output's download, one measured quantity), candidates within 3% of the fastest step (or the measurement's own spread past it) tie (re-timed head to head; staging out of a tie with a mapped memory), whatever their bandwidths or order", VulkanMappedByDeviceType),
        ("vulkan runtime: descriptor mode, batch size and batches in flight are measured at start (the descriptor mode by a dispatch's host and device time, a tie within 3% re-timed head to head, neither mode the default), cached per device and driver, overridable; the storage memory kept is the fastest step's or one tied with it", VulkanRuntimeMeasured),
        ("vulkan runtime: no vendor ids or card names in the code of src/Idrak.Gpu/Vulkan (comments may say where something was measured)", VulkanNoVendorNames),
        ("vulkan runtime: the pipeline cache file is read back as written, and refused and deleted where it is another device's (foreign), another driver's (stale), cut short, changed on disk, of another format, past its bound or its driver header is not the device's; it lies beside the tuning cache, off with IDRAK_VULKAN_PIPELINE_CACHE=0", d => { CpuOnly(d); VulkanPipelineCacheFileChecks(); }),
        ("vulkan runtime: a backend's pipeline cache is written to its file when it is disposed, the file is the device's (its header and the driver's), a backend after reads it and finds every pipeline in it where the driver keeps them, and a corrupted file is dropped and written again", VulkanPipelineCacheOnDevice),
        ("vulkan runtime: a batch's device time is bounded (IDRAK_VULKAN_BATCH_MS): the commands a batch of a kind may hold follow the retired ones (as many as take the bound at the latest one's time a command, growing at most twice a batch, from one command, at most the batch size); a setting of 0 turns it off", VulkanBatchCapRule),
        ("vulkan runtime: on the device a long pass of dependent commands is cut into batches of about the bound's device time each (a prompt's pass apart from other work), past the first few from one command, and gives the same bits as without the bound; on Vulkan devices", VulkanBatchBoundOnDevice),
    ];

    // The batch caps' rule (VulkanBackend.BatchCap), on made-up batches.
    internal static void VulkanBatchCapRule(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(VulkanBatchCapRule)))
        {
            return;
        }

        const double Bound = 250_000;
        Check(VulkanBackend.BatchCap(1, 1, 20, Bound, 1745) == 2, "a first batch of one quick command: the cap doubles, no more");
        Check(VulkanBackend.BatchCap(16, 16, 20, Bound, 1745) == 32, "quick batches: twice a batch");
        Check(VulkanBackend.BatchCap(110, 110, 1_000_000, Bound, 1745) == 27, "a batch of a second's work: the cap falls at once to what takes the bound");
        Check(VulkanBackend.BatchCap(27, 27, 240_000, Bound, 1745) == 28, "a batch near the bound: about as many again");
        Check(VulkanBackend.BatchCap(1000, 1000, 1000, Bound, 1745) == 1745, "at most the batch size");
        Check(VulkanBackend.BatchCap(8, 0, 0, Bound, 1745) == 8 && VulkanBackend.BatchCap(8, 8, 1e9, 0, 1745) == 8, "nothing counted, or no bound: the cap stays");
        Check(VulkanBackend.BatchCap(8, 8, 1e9, Bound, 1745) == 1, "a batch far past the bound: one command");
    }

    // A long pass of dependent element-wise additions over a few MiB, recorded with the bound off (its bits the reference),
    // then timed batch by batch under a bound large enough for every cap to grow (the device's time a command), then under a
    // bound of about thirty commands' time from caps of one command, as a prompt's pass: the same bits; the pass's commands
    // in batches of its own kind, more of them than the commands over twice that; each batch past the slow start within a
    // few bounds (commands of one length: a cut passes the bound by about a command; the device's own noise beside it).
    internal static void VulkanBatchBoundOnDevice(Device device)
    {
        if (device.Type != DeviceType.Vulkan || VulkanKernelsOff)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        if (!backend.DeviceTimestamps)
        {
            Console.WriteLine("    no device timestamps: no bound here");
            return;
        }

        const int N = 1 << 20, Commands = 400;
        double bound = backend.BatchBoundMs;
        var x = backend.Allocate(N, zeroed: false);
        var y = backend.Allocate(N, zeroed: true);
        try
        {
            backend.Upload([.. Enumerable.Range(0, N).Select(i => 1e-3f * (i % 97))], x);
            float[] Run(double ms, bool pass, out List<(int Kind, int Commands, double Us)>? batches)
            {
                batches = backend.BoundBatchesForTests(ms, keep: true);
                backend.Upload(new float[N], y);
                backend.PassKindForTests(pass);
                for (int c = 0; c < Commands; c++)
                {
                    backend.Binary(BinaryOp.Add, y, x, y, N);                  // y += x, each after the last
                }

                backend.PassKindForTests(false);
                var values = new float[N];
                backend.Download(y, values);
                return values;
            }

            var reference = Run(0, pass: false, out _);
            _ = Run(1e9, pass: false, out var free);
            double perCommand = free!.Sum(b => b.Us) / Math.Max(1, free!.Sum(b => b.Commands));
            double small = 30 * perCommand / 1000;                             // ms: about thirty commands a batch
            var bounded = Run(small, pass: true, out var cut);
            Check(bounded.AsSpan().SequenceEqual(reference), "the bounded pass's values are the unbounded one's, bit for bit");
            var passBatches = cut!.Where(b => b.Kind == 0).ToList();
            int settled = passBatches.Count - Math.Min(passBatches.Count, 8);
            double worst = passBatches.Skip(8).Select(b => b.Us).DefaultIfEmpty(0).Max();
            Check(passBatches.Count >= Commands / 60 && passBatches.Sum(b => b.Commands) >= Commands,
                $"{passBatches.Count} batches of the pass ({passBatches.Sum(b => b.Commands)} commands) under a bound of {small:F3} ms, {perCommand:F1} us a command");
            Check(worst <= 4 * small * 1000, $"past the slow start the longest batch took {worst / 1000:F3} ms, the bound {small:F3} ms ({settled} batches)");
            Console.WriteLine($"    {Commands} commands of {perCommand:F1} us: {free!.Count} batches unbounded (caps grown from one), {passBatches.Count} under {small:F3} ms, the longest past the first 8 {worst / 1000:F3} ms");
        }
        finally
        {
            backend.BoundBatchesForTests(bound, keep: false);
            x.Release();
            y.Release();
        }
    }

    // A pipeline cache file's identity, the driver data a device's driver would give (its header, then the pipelines'
    // bytes), and every way a kept file is refused.
    private static void VulkanPipelineCacheFileChecks()
    {
        string folder = Path.Combine(Path.GetTempPath(), "idrak-pipeline-cache-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            var identity = new VulkanPipelineCacheFile.Identity(Guid.NewGuid(), Guid.NewGuid(), 0x2040607u, 0x1234u, 0x5678u, Guid.NewGuid());
            byte[] Driver(uint version = 1, uint vendor = 0x1234u, uint deviceId = 0x5678u, Guid? uuid = null, uint size = 32, int pipelines = 4000)
            {
                var data = new byte[32 + pipelines];
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(data, size);
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(4), version);
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(8), vendor);
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(12), deviceId);
                (uuid ?? identity.PipelineCache).TryWriteBytes(data.AsSpan(16, 16));
                for (int i = 32; i < data.Length; i++)
                {
                    data[i] = (byte)(i * 37 + 11);
                }

                return data;
            }

            string file = Path.Combine(folder, "pipelines.bin");
            Check(VulkanPipelineCacheFile.Load(file, identity, long.MaxValue, out var none) is null && none is null, "no file: nothing read, nothing refused");
            var written = Driver();
            Check(VulkanPipelineCacheFile.Store(file, identity, written) && !Directory.EnumerateFiles(folder, "*.tmp").Any(), "written through a temporary file, moved into place");
            var read = VulkanPipelineCacheFile.Load(file, identity, long.MaxValue, out var refusal);
            Check(read is not null && refusal is null && read.AsSpan().SequenceEqual(written), $"read back as written ({refusal})");

            // Each refusal: the file deleted, nothing read, the reason named.
            void Refused(string what, Action<string> make, VulkanPipelineCacheFile.Identity reader, long max, string reason)
            {
                make(file);
                var got = VulkanPipelineCacheFile.Load(file, reader, max, out var why);
                Check(got is null && why is not null && why.Contains(reason, StringComparison.Ordinal) && !File.Exists(file), $"{what}: refused ({why}), the file deleted");
            }

            void Kept(byte[] data) => VulkanPipelineCacheFile.Store(file, identity, data);
            Refused("another device", f => Kept(written), identity with { Device = Guid.NewGuid() }, long.MaxValue, "foreign");
            Refused("another vendor and device ID", f => Kept(written), identity with { DeviceId = 0x9999u }, long.MaxValue, "foreign");
            Refused("another driver", f => Kept(written), identity with { Driver = Guid.NewGuid() }, long.MaxValue, "stale");
            Refused("another driver version", f => Kept(written), identity with { DriverVersion = 0x2040608u }, long.MaxValue, "stale");
            Refused("another pipeline cache UUID", f => Kept(written), identity with { PipelineCache = Guid.NewGuid() }, long.MaxValue, "stale");
            Refused("past the bound", f => Kept(written), identity, written.Length - 1, "past the bound");
            Refused("a byte of the data changed", f =>
            {
                Kept(written);
                var bytes = File.ReadAllBytes(f);
                bytes[^7] ^= 0x40;
                File.WriteAllBytes(f, bytes);
            }, identity, long.MaxValue, "does not match the hash");
            Refused("cut short", f =>
            {
                Kept(written);
                var bytes = File.ReadAllBytes(f);
                File.WriteAllBytes(f, bytes[..^100]);
            }, identity, long.MaxValue, "cut short");
            Refused("another format", f => File.WriteAllBytes(f, [.. "NOTIDRAK"u8, .. new byte[200]]), identity, long.MaxValue, "another format");
            Refused("shorter than a header", f => File.WriteAllBytes(f, new byte[20]), identity, long.MaxValue, "shorter");
            Refused("the driver header's version", f => Kept(Driver(version: 2)), identity, long.MaxValue, "version 2");
            Refused("the driver header's device", f => Kept(Driver(vendor: 0x4321u)), identity, long.MaxValue, "another device");
            Refused("the driver header's pipeline cache UUID", f => Kept(Driver(uuid: Guid.NewGuid())), identity, long.MaxValue, "stale");
            Refused("the driver header's size", f => Kept(Driver(size: 16)), identity, long.MaxValue, "states 16 bytes");

            // Where it lies: beside the tuning cache, named by the device; none with the tuning cache off or the setting off.
            string? before = Environment.GetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE"), bound = Environment.GetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE_MB");
            try
            {
                Environment.SetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE", null);
                string tuning = Path.Combine(folder, "vulkan-tuning.tsv");
                Check(VulkanPipelineCacheFile.PathFor(tuning, "abc") == Path.Combine(folder, "vulkan-pipelines-abc.bin") && VulkanPipelineCacheFile.PathFor(null, "abc") is null,
                    "the file lies beside the tuning cache, named by the device; none without a tuning cache");
                Environment.SetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE", "0");
                Check(VulkanPipelineCacheFile.PathFor(tuning, "abc") is null && !VulkanPipelineCacheFile.Enabled, "IDRAK_VULKAN_PIPELINE_CACHE=0: none kept");
                Environment.SetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE_MB", "5");
                Check(VulkanPipelineCacheFile.MaxBytes == 5L << 20, $"IDRAK_VULKAN_PIPELINE_CACHE_MB=5: {VulkanPipelineCacheFile.MaxBytes} bytes");
                Environment.SetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE_MB", null);
                Check(VulkanPipelineCacheFile.MaxBytes == VulkanPipelineCacheFile.DefaultMaxBytes, "unset: the default bound");
            }
            finally
            {
                Environment.SetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE", before);
                Environment.SetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE_MB", bound);
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A backend keeping its pipeline cache in a file of its own (VulkanBackend.CreateWithPipelineCache): written when it is
    // disposed (the pipelines its start and a few kernels built: a fill, a copy, a product); the file the
    // device's; a second backend reads it and, where the device reports creation feedback and the driver's data holds more
    // than its header, finds every pipeline it builds in it; a corrupted file is dropped (the cache made empty) and written
    // again when that backend is disposed.
    internal static void VulkanPipelineCacheOnDevice(Device device)
    {
        if (device.Kind != "vulkan")
        {
            Skip($"{device} is not a Vulkan device");
            return;
        }

        string folder = Path.Combine(Path.GetTempPath(), "idrak-pipeline-device-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            int ordinal = device.Ordinal;
            string file = Path.Combine(folder, "pipelines.bin");
            var identity = VulkanPipelineCacheFile.Identity.Of(VulkanBackend.FactsOf(ordinal));
            (string? File, long BytesRead, string? Refusal, int Built, int FromCache, int WithFeedback, TimeSpan Building) first, second, third;

            // A few kernels run (a fill, a copy, a product): their pipelines built on first use, their results read back.
            void Run(VulkanBackend backend)
            {
                const int M = 8, K = 16, N = 12;
                var a = backend.Allocate(M * K, zeroed: false);
                var b = backend.Allocate(K * N, zeroed: false);
                var c = backend.Allocate(M * N, zeroed: false);
                var copy = backend.Allocate(M * K, zeroed: false);
                try
                {
                    backend.Fill(a, M * K, 0.5f);
                    backend.Fill(b, K * N, 2f);
                    backend.Copy(a, copy, M * K);
                    backend.BatchedMatMul(copy, b, c, 1, M, N, K, false, false, 0f);
                    var got = new float[M * N];
                    backend.Download(c, got);
                    Check(got.All(v => v == K), $"{backend.Name}: the kernels' results ({got[0]}, wanted {K})");
                }
                finally
                {
                    backend.Return(a);
                    backend.Return(b);
                    backend.Return(c);
                    backend.Return(copy);
                }
            }

            using (var backend = VulkanBackend.CreateWithPipelineCache(ordinal, file))
            {
                Run(backend);
                first = backend.PipelineCacheState;
            }

            Check(first.Built > 0 && first.BytesRead == 0 && first.Refusal is null && File.Exists(file), $"the first backend built {first.Built} pipelines on an empty cache, written at its dispose ({first.Refusal})");
            var data = VulkanPipelineCacheFile.Load(file, identity, long.MaxValue, out var refusal);
            Check(data is not null && refusal is null && VulkanPipelineCacheFile.DriverHeaderRefusal(data, identity) is null,
                $"the file is the device's: its header and the driver's name this device and pipeline cache UUID ({refusal})");
            using (var backend = VulkanBackend.CreateWithPipelineCache(ordinal, file))
            {
                Run(backend);
                second = backend.PipelineCacheState;
            }

            bool holds = data!.Length > VulkanPipelineCacheFile.DriverHeaderBytes;
            Check(second.BytesRead == data.Length && second.Refusal is null, $"the second backend read the file ({second.BytesRead} of {data.Length} bytes; {second.Refusal})");
            if (second.WithFeedback == second.Built && holds)
            {
                Check(second.FromCache == second.Built, $"every pipeline the second backend built was found in the cache: {second.FromCache} of {second.Built}");
            }

            var bytes = File.ReadAllBytes(file);
            bytes[^1] ^= 0x5a;
            File.WriteAllBytes(file, bytes);
            using (var backend = VulkanBackend.CreateWithPipelineCache(ordinal, file))
            {
                Run(backend);
                third = backend.PipelineCacheState;
            }

            Check(third.BytesRead == 0 && third.Refusal is { } why && why.Contains("does not match the hash", StringComparison.Ordinal),
                $"a corrupted file is dropped: the third backend read nothing ({third.Refusal})");
            Check(VulkanPipelineCacheFile.Load(file, identity, long.MaxValue, out var again) is not null && again is null, $"and written again at its dispose ({again})");
            Console.WriteLine($"    {device}: {first.Built} pipelines built cold in {first.Building.TotalMilliseconds:0} ms; then {second.FromCache} of {second.Built} found in the {data.Length}-byte cache in {second.Building.TotalMilliseconds:0} ms "
                              + $"({(second.WithFeedback == second.Built ? "creation feedback reported" : "no creation feedback")}{(holds ? "" : "; the driver keeps no pipelines in it")})");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A kind whose devices report the UUIDs given (never opened).
    private sealed class FakeUuidKind(string name, params Guid?[] uuids) : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => name;

        public string Display => name.ToUpperInvariant();

        public string Summary => "a test kind whose devices report the UUIDs given";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => _devices ??= [.. uuids.Select((uuid, i) => new Device(this, new FakeUuidFound(i, uuid)))];

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "A test kind.";
    }

    private sealed class FakeUuidFound(int ordinal, Guid? uuid) : IFoundDevice
    {
        public int Ordinal => ordinal;

        public string Name => "fake";

        public DeviceType Type => DeviceType.Other;

        public Guid? Uuid => uuid;

        public long? MemoryBytes => null;

        public string? Driver => null;

        public bool Listed => false;

        public string? Note => null;

        public bool IsOpen => false;

        public Backend Open() => throw new NotSupportedException();

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;
    }

    internal static void VulkanSameGpuByUuid(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                      // checked once
        }

        Guid a = Guid.NewGuid(), b = Guid.NewGuid(), c = Guid.NewGuid();
        IDeviceKind[] others = [new FakeUuidKind("first", a, null, b), new FakeUuidKind("second", c, b)];
        Check(Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(b, others) == ("FIRST", "first:2"), "the first kind reaching the GPU names it");
        Check(Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(c, others) == ("SECOND", "second:0"), "a later kind's device");
        Check(Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(Guid.NewGuid(), others) is null, "an unknown UUID: driven by nobody else");
        Check(Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(Guid.Empty, others) is null && Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(null, others) is null, "no UUID: never matched");
        Check(Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(a, []) is null, "no other kind");

        // The CUDA kind reports its devices' UUIDs (none without its driver), and a Vulkan device it reaches is listed by
        // name only, whatever its vendor.
        var cuda = Idrak.Gpu.Cuda.CudaDevices.Kind;
        Check(cuda.Devices.Count == 0 || cuda.Devices[0].Found.Uuid is not null, "CUDA devices report a UUID");
        var vulkan = Idrak.Gpu.Vulkan.VulkanDevices.Kind;
        for (int i = 0; i < vulkan.Devices.Count; i++)
        {
            var found = vulkan.Devices[i].Found;
            Check(found.Uuid == VulkanBackend.DeviceKind(i).Uuid, $"vulkan:{i} reports its deviceUUID");
            var driver = Idrak.Gpu.Vulkan.VulkanDevices.DrivenBy(found.Uuid, [cuda]);
            Check(driver is null || (!found.Listed && found.Note == $"driven by CUDA as {driver.Value.Device}: by name only"),
                $"vulkan:{i}: driven by CUDA, so by name only");
            if (driver is not null)
            {
                Console.WriteLine($"    vulkan:{i} ({found.Name}): driven by CUDA as {driver.Value.Device}");
            }
        }
    }

    internal static void VulkanDeviceOrder(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        const uint Other = 0, Integrated = 1, Discrete = 2, Virtual = 3, Cpu = 4;
        static Guid Id(byte first) => new([first, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        Guid driverA = Id(0xA0), driverB = Id(0xB0);
        VulkanBackend.DeviceOrderKey[] expected =
        [
            new(Discrete, Id(0x10), driverA, null, "gpu b"),             // discrete first, by UUID bytes
            new(Discrete, Id(0x90), driverA, null, "gpu a"),
            new(Integrated, Id(0x05), driverA, null, "igpu"),            // then integrated; one Vulkan device through two drivers: by driver UUID
            new(Integrated, Id(0x05), driverB, null, "igpu"),
            new(Integrated, Guid.Empty, driverA, (0, 3, 0, 0), "z"),     // no UUID: after those with one, by PCI address
            new(Integrated, Guid.Empty, driverA, (0, 4, 0, 0), "a"),
            new(Integrated, Guid.Empty, driverA, null, "b"),             // then by name
            new(Virtual, Id(0x01), driverA, null, "virtual"),
            new(Cpu, Id(0x00), driverA, null, "software"),
            new(Other, Id(0x00), driverA, null, "other"),
        ];

        // Whatever order the loader lists them in (it changes between processes on a laptop with two Vulkan devices), the same
        // numbering.
        var rng = new Random(7);
        for (int trial = 0; trial < 200; trial++)
        {
            var listed = expected.OrderBy(_ => rng.Next()).ToArray();
            int[] order = VulkanBackend.DeviceOrder(listed);
            Check(order.Select(i => listed[i]).SequenceEqual(expected), $"order {trial}: {string.Join(", ", order.Select(i => listed[i].Name))}");
        }

        Check(VulkanBackend.DeviceOrder([]).Length == 0, "no devices");

        // The UUID's bytes as reported, not Guid's field order: a smaller first byte comes first, whatever the 4th.
        Guid low = new([0x01, 0, 0, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), high = new([0x02, 0, 0, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        Check(VulkanBackend.DeviceOrder([new(Discrete, high, driverA, null, "x"), new(Discrete, low, driverA, null, "x")]) is [1, 0], "UUID bytes in order");

        // The devices found here are numbered in that order.
        var keys = Enumerable.Range(0, VulkanBackend.DeviceCount).Select(VulkanBackend.OrderKey).ToArray();
        Check(VulkanBackend.DeviceOrder(keys).SequenceEqual(Enumerable.Range(0, keys.Length)), "vulkan:N follow the reported order");
        for (int i = 0; i < keys.Length; i++)
        {
            Console.WriteLine($"    vulkan:{i}: {keys[i].Name}, type {keys[i].Type}, uuid {keys[i].DeviceUuid:N}");
        }

        // The tuning cache names a device by its UUID (never its ordinal); without one, by PCI address and name.
        Check(VulkanBackend.DeviceKey(new VulkanDeviceFacts { DeviceUuid = Id(0x42) }, "x") == Id(0x42).ToString("N"), "tuning cache: keyed by UUID");
        string a = VulkanBackend.DeviceKey(new VulkanDeviceFacts(), "Soft GPU/1"), b = VulkanBackend.DeviceKey(new VulkanDeviceFacts(), "Soft GPU/2");
        Check(a != b && !a.Contains('/') && !a.Contains('\t'), $"tuning cache without a UUID: by name ({a}, {b})");
        Check(VulkanBackend.DeviceKey(new VulkanDeviceFacts { PciAddress = (0, 1, 0, 0) }, "same") != VulkanBackend.DeviceKey(new VulkanDeviceFacts { PciAddress = (0, 2, 0, 0) }, "same"),
            "tuning cache without a UUID: by PCI address too");
    }

    internal static void VulkanMappedByDeviceType(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        const uint Local = 0x1, Visible = 0x2, Coherent = 0x4, Cached = 0x8;
        const uint Integrated = 1, Discrete = 2, Cpu = 4;
        const ulong LocalHeap = 0x1, GiB = 1UL << 30, MiB = 1UL << 20;
        const StorageMemory Staging = StorageMemory.Staging, MappedDevice = StorageMemory.MappedDevice,
            MappedCached = StorageMemory.MappedCached, MappedUncached = StorageMemory.MappedUncached;

        // The candidates as "kind:type, …", and the page size storages get in a type (4096 allocations of at most 4 GiB).
        static string Candidates((uint, int)[] types, (ulong, ulong)[] heaps, uint deviceType) =>
            string.Join(", ", VulkanBackend.StorageCandidates(types, heaps, deviceType).Select(c => $"{VulkanBackend.StorageName(c.Kind)}:{c.Type}"));
        static long Pages(int type, (uint Flags, int Heap)[] types, (ulong Size, ulong Flags)[] heaps) =>
            VulkanBackend.PageSize(heaps[types[type].Heap].Size, 4 * GiB, 4096, null);

        // (a) An APU: a 2 GiB device-local carve-out, a 256 MiB device-local window the host sees, and system memory the
        // device reaches (host-visible, cached or not). Staging into the carve-out, or the system heap mapped, cached or
        // write-combined; the window is too small to hold storages. Pages from the chosen type's heap.
        (uint, int)[] apu = [(Local, 0), (Visible | Coherent, 1), (Local | Visible | Coherent, 2), (Visible | Coherent | Cached, 1)];
        (ulong, ulong)[] apuHeaps = [(2 * GiB, LocalHeap), (14 * GiB, 0), (256 * MiB, LocalHeap)];
        string found = Candidates(apu, apuHeaps, Integrated);
        Check(found == "staging:0, mapped-cached:3, mapped-uncached:1", $"APU: {found}");
        Check(Pages(0, apu, apuHeaps) == 16L << 20 && Pages(3, apu, apuHeaps) == 64L << 20 && Pages(1, apu, apuHeaps) == 64L << 20,
            "APU: pages of 16 MiB in the carve-out, 64 MiB in the 14 GiB system heap");
        Check(Candidates(apu, apuHeaps, Discrete) == "staging:0", "the same report from a discrete GPU: staging only (host memory is across the bus)");

        // The APU's system memory is larger than its carve-out: it is listed a second time, its storages there (cached or
        // write-combined, measured). A discrete card, and a device whose one heap is all its memory, are not.
        static string SystemMemory((uint, int)[] types, (ulong, ulong)[] heaps, uint deviceType) =>
            string.Join(", ", VulkanBackend.SystemMemoryCandidates(types, heaps, deviceType).Select(c => $"{VulkanBackend.StorageName(c.Kind)}:{c.Type}"));
        found = SystemMemory(apu, apuHeaps, Integrated);
        Check(found == "mapped-cached:3, mapped-uncached:1", $"APU listed again on system memory: {found}");
        Check(SystemMemory(apu, apuHeaps, Discrete) == "", "a discrete GPU: not listed again");
        Check(SystemMemory([(Local, 0), (Local | Visible | Coherent, 0), (Local | Visible | Coherent | Cached, 0)], [(16 * GiB, LocalHeap)], Integrated) == "",
            "an integrated GPU with one heap: not listed again (its memory is all one)");
        Check(SystemMemory([(Local, 0), (Visible | Coherent | Cached, 1)], [(16 * GiB, LocalHeap), (8 * GiB, 0)], Integrated) == "",
            "system memory smaller than the carve-out: not listed again");

        // The same APU with a device-local, cached type on the small window only: the window is still too small.
        (uint, int)[] apuWindowCached = [(Local, 0), (Visible | Coherent, 1), (Local | Visible | Coherent | Cached, 2)];
        found = Candidates(apuWindowCached, apuHeaps, Integrated);
        Check(found == "staging:0, mapped-uncached:1", $"APU, cached window: {found}");

        // (b) An integrated device with one large device-local, host-visible heap: staging, mapped (cached type; the same
        // type as mapped-cached, so once), and write-combined.
        (uint, int)[] igpu = [(Local, 0), (Local | Visible | Coherent, 0), (Local | Visible | Coherent | Cached, 0)];
        (ulong, ulong)[] igpuHeaps = [(16 * GiB, LocalHeap)];
        found = Candidates(igpu, igpuHeaps, Integrated);
        Check(found == "staging:0, mapped-device:2, mapped-uncached:1" && Pages(2, igpu, igpuHeaps) == 128L << 20, $"integrated, one heap: {found}, pages of 128 MiB");
        found = Candidates([(Local | Visible | Coherent | Cached, 0)], igpuHeaps, Cpu);
        Check(found == "staging:0, mapped-device:0", $"a CPU driver with one memory type: {found}");

        // (c) A discrete card with a 256 MiB BAR window: staging only, pages from device memory.
        (uint, int)[] window = [(Local, 0), (Visible | Coherent, 1), (Visible | Coherent | Cached, 1), (Local | Visible | Coherent, 2)];
        (ulong, ulong)[] windowHeaps = [(8 * GiB, LocalHeap), (32 * GiB, 0), (256 * MiB, LocalHeap)];
        found = Candidates(window, windowHeaps, Discrete);
        Check(found == "staging:0" && Pages(0, window, windowHeaps) == 64L << 20, $"discrete, 256 MiB window: {found}, pages of 64 MiB of the 8 GiB");

        // (d) The same card with resizable BAR (its whole memory host-visible): staging or mapped device memory.
        (uint, int)[] bar = [(Local, 0), (Visible | Coherent, 1), (Visible | Coherent | Cached, 1), (Local | Visible | Coherent, 0)];
        (ulong, ulong)[] barHeaps = [(8 * GiB, LocalHeap), (32 * GiB, 0)];
        found = Candidates(bar, barHeaps, Discrete);
        Check(found == "staging:0, mapped-device:3" && Pages(3, bar, barHeaps) == 64L << 20, $"discrete, resizable BAR: {found}");

        // Nothing host-visible at all: staging whatever the type.
        Check(Candidates([(Local, 0)], [(4 * GiB, LocalHeap)], Integrated) == "staging:0", "integrated without host-visible memory: staging");

        // The choice compares what a step pays, one measured quantity (a step: its inputs' upload, the device's reads, its
        // output's download, µs), made-up numbers here (GB/s: device, upload, download; then the step). The fastest step
        // first; every candidate within 3% of it ties (re-timed head to head by the backend), whatever its bandwidths.
        static VulkanBackend.StorageTiming T(StorageMemory kind, double device, double upload, double step) => new(kind, device, upload, upload, step);
        int[] ties = new int[4];
        string Ties(VulkanBackend.StorageTiming[] timings) => string.Join(" ", ties.Take(VulkanBackend.StorageTies(timings, ties)));
        // An APU like the one above: the carve-out reads fastest, cached system memory uploads faster but reads slower; a
        // step reads far more than it uploads: staging alone.
        VulkanBackend.StorageTiming[] measured = [T(Staging, 39, 6.3, 330), T(MappedCached, 27, 12.2, 470)];
        Check(Ties(measured) == "0", $"APU: the faster step (the device's reads) alone ({Ties(measured)})");
        measured = [T(Staging, 39, 6.3, 330), T(MappedCached, 27, 12.2, 470), T(MappedUncached, 38.2, 9, 334)];
        Check(Ties(measured) == "2", $"within 3% of the fastest step: a tie, whatever the uploads, staging out of it beside a mapped memory (its copies wait for the whole queue) ({Ties(measured)})");
        measured = [T(Staging, 10, 2, 900), T(MappedDevice, 10, 8, 700)];
        Check(Ties(measured) == "1", $"the same memory (a CPU driver): the step that uploads faster is the faster step ({Ties(measured)})");
        measured = [T(Staging, 10, 5, 500), T(MappedDevice, 10, 5, 500)];
        Check(Ties(measured) == "1", $"equal steps: a tie, not the earlier candidate; staging out of it beside a mapped memory ({Ties(measured)})");
        measured = [T(Staging, 500, 12, 40), T(MappedDevice, 498, 10, 39.5)];
        Check(Ties(measured) == "1", $"resizable BAR: a tie, staging out of it beside the mapped device memory ({Ties(measured)})");
        Check(VulkanBackend.StorageTies([], ties) == 0 && VulkanBackend.StorageTies([T(Staging, 1, 1, 0)], ties) == 0, "nothing measured: none");

        // The timings as the cache keeps them, read back.
        measured = [T(Staging, 39.25, 6.3, 330.5), T(MappedUncached, 38.2, 9.125, 334)];
        string text = VulkanBackend.FormatTimings(measured);
        Check(VulkanBackend.ParseTimings(text).SequenceEqual(measured) && VulkanBackend.ParseTimings("junk,staging=1/2").Count == 0
              && VulkanBackend.ParseTimings("staging=1/2/3").Count == 0 && VulkanBackend.ParseTimings(null).Count == 0, $"timings round trip ({text})");

        // Deciding before measuring: a forced memory, then IDRAK_VULKAN_STORAGE, then the cache, each only when the device
        // has that candidate; a single candidate needs no measurement.
        var apuCandidates = VulkanBackend.StorageCandidates(apu, apuHeaps, Integrated);
        var none = new Dictionary<string, string>();
        static (string?, string?) Of(Dictionary<string, string> cached) =>
            (cached.GetValueOrDefault(VulkanBackend.StorageKey), cached.GetValueOrDefault(VulkanBackend.StorageTimingsKey));
        var cache = new Dictionary<string, string> { [VulkanBackend.StorageKey] = "mapped-uncached", [VulkanBackend.StorageTimingsKey] = text };
        Check(VulkanBackend.DecideStorage(apuCandidates, Staging, "mapped-cached", Of(cache)) is (Staging, "override", _), "IDRAK_VULKAN_STAGING first");
        Check(VulkanBackend.DecideStorage(apuCandidates, null, "Mapped-Cached", Of(cache)) is (MappedCached, "override", _), "IDRAK_VULKAN_STORAGE next");
        Check(VulkanBackend.DecideStorage(apuCandidates, null, "mapped-device", Of(cache)) is (MappedUncached, "cached", var t) && t.SequenceEqual(measured),
            "a memory the device lacks: ignored; the cached choice and its timings");
        Check(VulkanBackend.DecideStorage(apuCandidates, null, null, Of(none)) is (null, "measured", _), "nothing decided: measured");
        Check(VulkanBackend.DecideStorage(apuCandidates, null, null, Of(new Dictionary<string, string> { [VulkanBackend.StorageKey] = "mapped-device" })) is (null, "measured", _),
            "a cached choice that is no longer a candidate: measured again");
        var windowCandidates = VulkanBackend.StorageCandidates(window, windowHeaps, Discrete);
        Check(VulkanBackend.DecideStorage(windowCandidates, null, "mapped-cached", Of(none)) is (Staging, "only candidate", _), "one candidate: no measurement");
        foreach (var kind in Enum.GetValues<StorageMemory>())
        {
            Check(VulkanBackend.ParseStorage(VulkanBackend.StorageName(kind)) == kind, $"{kind}: named {VulkanBackend.StorageName(kind)}");
        }
    }

    internal static void VulkanSizesFromReport(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        const uint Local = 0x1, Visible = 0x2, Coherent = 0x4, Cached = 0x8;
        const ulong LocalHeap = 0x1, GiB = 1UL << 30, MiB = 1UL << 20;

        // Mapped device memory: on a heap about as large as the device's memory, host-cached type first.
        static StorageMemory[] Kinds((uint, int)[] types, (ulong, ulong)[] heaps) => [.. VulkanBackend.StorageCandidates(types, heaps, 2).Select(c => c.Kind)];
        Check(VulkanBackend.StorageCandidates([(Local | Visible | Coherent, 0), (Local | Visible | Coherent | Cached, 0)], [(16 * GiB, LocalHeap)], 2)
                  .Single(c => c.Kind == StorageMemory.MappedDevice).Type == 1, "shared heap: mapped (cached type)");
        Check(Kinds([(Local, 0), (Visible | Coherent, 1), (Local | Visible | Coherent, 2)], [(8 * GiB, LocalHeap), (32 * GiB, 0), (256 * MiB, LocalHeap)])
                is [StorageMemory.Staging], "a 256 MiB window of an 8 GiB device: staging");
        Check(Kinds([(Local, 0), (Visible | Coherent, 1), (Local | Visible | Coherent, 0)], [(8 * GiB, LocalHeap), (32 * GiB, 0)])
                is [StorageMemory.Staging, StorageMemory.MappedDevice], "the whole device memory host-visible: mapped too");
        Check(Kinds([(Visible | Coherent, 0)], [(4 * GiB, 0)]) is [StorageMemory.Staging], "no device-local heap: staging");

        // Staging buffer: 1/512 of its heap as a power of two, within the largest allocation, at least the atom size.
        Check(VulkanBackend.StagingSize(8 * GiB, 4 * GiB, 64, null) == 16L << 20, "staging: 16 MiB of an 8 GiB heap");
        Check(VulkanBackend.StagingSize(48 * GiB, 4 * GiB, 64, null) == 64L << 20, "staging: 64 MiB of a 48 GiB heap (power of two)");
        Check(VulkanBackend.StagingSize(64 * GiB, 32 * MiB, 64, null) == 32L << 20, "staging: within maxMemoryAllocationSize");
        Check(VulkanBackend.StagingSize(16 * MiB, 0, 256, null) == 32L << 10 && VulkanBackend.StagingSize(0, 0, 256, null) == 256,
            "staging: small heaps, at least nonCoherentAtomSize");
        Check(VulkanBackend.StagingSize(8 * GiB, 4 * GiB, 64, 1_000_001) == 1_000_000, "staging: the setting, in whole floats");

        // Pages: 1/128 of the heap, raised until half the allocation cap covers the heap, within the largest allocation.
        Check(VulkanBackend.PageSize(8 * GiB, 4 * GiB, 4096, null) == 64L << 20, "pages: 64 MiB of an 8 GiB heap");
        Check(VulkanBackend.PageSize(16 * GiB, 16 * GiB, 64, null) == 512L << 20, "pages: raised so 32 allocations cover 16 GiB");
        Check(VulkanBackend.PageSize(64 * GiB, 128 * MiB, 4096, null) == 128L << 20, "pages: within maxMemoryAllocationSize");
        Check(VulkanBackend.PageSize(8 * GiB, 4 * GiB, 4096, 3 << 20) == 3L << 20, "pages: the setting");
    }

    internal static void VulkanRuntimeMeasured(Device device)
    {
        if (device.Type != DeviceType.Cpu || VulkanBackend.DeviceCount == 0)
        {
            return;
        }

        // The memory kept is the fastest step's or one tied with it within 3% (the backend re-times a tie head to head).
        static bool Kept(VulkanBackend.StorageTiming[] timings, StorageMemory kept)
        {
            var into = new int[timings.Length];
            int count = VulkanBackend.StorageTies(timings, into);
            return into.Take(count).Any(i => timings[i].Kind == kept);
        }

        string? saved = VulkanBackend.TuningCacheFile;
        string file = Path.Combine(Path.GetTempPath(), $"idrak-vulkan-tuning-{Environment.ProcessId}.tsv");
        File.Delete(file);
        VulkanBackend.TuningCacheFile = file;
        try
        {
            for (int i = 0; i < VulkanBackend.DeviceCount; i++)
            {
                var first = VulkanBackend.CreateSeparate(i, preferMapped: true);
                var measured = first.Measured;
                bool push = first.PushDescriptors;
                int batch = first.MaxBatchCommands, inFlight = first.MaxInFlight;
                var (storage, storageChoice, storageTimings) = (first.StorageKind, first.StorageChoice, first.StorageTimings.ToArray());
                int candidates = first.StorageCandidateList.Count;
                Check(storageChoice == (candidates > 1 ? "measured" : "only candidate") && first.StorageCandidateList.Any(c => c.Kind == storage)
                      && (candidates == 1 || (storageTimings.Length == candidates && storageTimings.All(t => t.Device > 0 && t.Upload > 0 && t.Download > 0 && t.Step > 0)
                                              && Kept(storageTimings, storage))),
                    $"vulkan:{i}: storage memory {first.DescribeStorage()}");
                Check(first.UnifiedMemory == (storage != StorageMemory.Staging) && (candidates == 1 || (first.Allocations == 0 && first.PageCount == 0)),
                    $"vulkan:{i}: nothing left behind by the measurement ({first.Allocations} allocations, {first.PageCount} pages; the hand-off check {first.HandOffChoice})");
                first.Shutdown();
                Check(first.PushDescriptorsChoice == "measured" && measured.Sets > 0 && measured.Record > 0 && batch >= 1 && inFlight >= 2,
                    $"vulkan:{i}: measured ({measured}; batches of {batch}, {inFlight} in flight)");
                Check(File.Exists(file) && File.ReadAllLines(file).Any(l => l.Contains("\tbatch-commands/", StringComparison.Ordinal) || l.Contains("/batch-commands/", StringComparison.Ordinal)),
                    $"vulkan:{i}: kept in {file}");

                var second = VulkanBackend.CreateSeparate(i, preferMapped: true);
                Check(second.StorageKind == storage && second.StorageChoice == (storageChoice == "measured" ? "cached" : storageChoice)
                      && second.StorageTimings.SequenceEqual(storageTimings), $"vulkan:{i}: storage memory read back from the cache ({second.DescribeStorage()})");
                Check(second.PushDescriptorsChoice == "cached" && second.PushDescriptors == push && second.MaxBatchCommands == batch && second.MaxInFlight == inFlight
                      && second.Measured == default, $"vulkan:{i}: read back from the cache, not measured again");
                second.Shutdown();

                var staging = VulkanBackend.CreateSeparate(i, preferMapped: false);
                Check(staging.StorageKind == StorageMemory.Staging && staging.StorageChoice == "override" && !staging.UnifiedMemory,
                    $"vulkan:{i}: staging on request (IDRAK_VULKAN_STAGING)");
                staging.Shutdown();
                Check(File.ReadAllLines(file).Any(l => l.Contains($"/{VulkanBackend.StorageKey}\t", StringComparison.Ordinal)) == (candidates > 1)
                      && File.ReadAllLines(file).Any(l => l.Contains("/push-descriptors/3\t", StringComparison.Ordinal)),
                    $"vulkan:{i}: the storage memory and the runtime policy kept side by side");

                var sets = VulkanBackend.CreateSeparate(i, preferMapped: true, pushDescriptors: false);
                Check(!sets.PushDescriptors && sets.PushDescriptorsChoice == "override", $"vulkan:{i}: descriptor sets on request");
                sets.Shutdown();
                Console.WriteLine($"    vulkan:{i}: {(push ? "pushed descriptors" : "descriptor sets")}, batches of {batch}, {inFlight} in flight ({measured})");
            }
        }
        finally
        {
            VulkanBackend.TuningCacheFile = saved;
            File.Delete(file);
        }
    }

    internal static void VulkanNoVendorNames(Device device)
    {
        _ = device;
        string folder = RepositoryPath("src", "Idrak.Gpu", "Vulkan");
        var vendorIds = new Regex(@"0x0*(10DE|1002|1022|8086|13B5|5143|106B|1010|14E4|10005|1AE0|19E5)\b", RegexOptions.IgnoreCase);
        var names = new Regex(@"\b(NVIDIA|AMD|ATI|Intel|Radeon|GeForce|Quadro|Tesla|RTX|GTX|Arc|Iris|UHD|Adreno|Mali|Qualcomm|Apple|PowerVR|Imagination|Broadcom|MoltenVK|lavapipe|llvmpipe|SwiftShader|RADV|ANV|NVK|Mesa|Snapdragon|Exynos)\b",
            RegexOptions.IgnoreCase);
        var found = new List<string>();
        foreach (string path in Directory.EnumerateFiles(folder, "*.cs", SearchOption.AllDirectories))
        {
            string[] lines = File.ReadAllLines(path);
            for (int n = 0; n < lines.Length; n++)
            {
                string code = CodeOf(lines[n]);
                if (vendorIds.Match(code) is { Success: true } id)
                {
                    found.Add($"{Path.GetFileName(path)}:{n + 1}: {id.Value}");
                }

                if (names.Match(code) is { Success: true } name)
                {
                    found.Add($"{Path.GetFileName(path)}:{n + 1}: {name.Value}");
                }
            }
        }

        Check(found.Count == 0, $"vendor ids or names in code: {string.Join("; ", found.Take(10))}");

        // The code of a line: nothing on a comment line, and a trailing // comment dropped (one outside a string).
        static string CodeOf(string line)
        {
            string trimmed = line.TrimStart();
            if (trimmed.StartsWith("//", StringComparison.Ordinal) || trimmed.StartsWith("*", StringComparison.Ordinal) || trimmed.StartsWith("/*", StringComparison.Ordinal))
            {
                return "";
            }

            bool inString = false;
            for (int i = 0; i + 1 < line.Length; i++)
            {
                if (line[i] == '"' && (i == 0 || line[i - 1] != '\\'))
                {
                    inString = !inString;
                }
                else if (!inString && line[i] == '/' && line[i + 1] == '/')
                {
                    return line[..i];
                }
            }

            return line;
        }
    }
}
