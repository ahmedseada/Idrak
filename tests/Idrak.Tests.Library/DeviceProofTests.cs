// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Operations;

// A device proves itself (DeviceProof): its results against the CPU backend's on seeded inputs, an operation that differs
// refused (its host or composed path from then on), a device whose basic copy or product differs refused as a whole.
internal abstract partial class Tests
{
    // The device a proof test proves: the device of the run, or on the CPU's pass the minimal test device.
    private static Device Proved(Device device) => device == Device.Cpu ? MinimalKind.Devices[0] : device;

    internal static void DeviceProvesItself(Device device)
    {
        var proved = Proved(device);
        var backend = proved.Backend;                                     // opened: its open proof ran, or its record was read
        if (DeviceProof.Setting(Environment.GetEnvironmentVariable("IDRAK_DEVICE_PROOF")).Depth is null)
        {
            Check(proved.Proof is null, "no proof with IDRAK_DEVICE_PROOF=off");
            return;
        }

        var open = proved.Proof;
        Check(open is { DeviceRefused: null } && Device.Cpu.Proof is null, $"{proved} proved as it opened ({open?.Summary}); the CPU proves nothing");
        Check(open!.Cases.Any(c => c.Operation == "Copy") && open.Cases.Any(c => c.Operation == "Move" && c.Type == "int32")
              && open.Cases.Any(c => c.Operation == "BatchedMatMul"), $"the open proof's cases: {string.Join(", ", open.Cases.Select(c => c.Operation + (c.Type is { } t ? "(" + t + ")" : "")))}");
        Check(open.Cases.Where(c => c.Operation == "StoredMatMul").All(c => c.Type is not null && backend.Reads(TypeOf(c.Type).Description)),
            "the open proof's stored products: one per type the device reads");
        foreach (var differs in open.Differing)
        {
            Check(open.Refused.Any(r => r.StartsWith(differs.Operation + " ", StringComparison.Ordinal)), $"{differs.Operation} differs and is refused: {differs.Difference}");
        }

        // The full proof: every case, every type handed in (a type the device does not read: its stored product on the
        // host), each timed where it ran; its record read back as the next start reads it. Each case proved is a step done
        // for the runner's watchdog: its length grows with what the JIT cache and the measured choices hold (minutes when
        // both are cold), a case that never ends is still reported hung.
        var seen = new List<ProvedCase>();
        var full = DeviceProof.Run(proved, ProofDepth.Full, BuiltInTypes.All, new SyncProgress<ProvedCase>(c =>
        {
            seen.Add(c);
            Idrak.Tests.Runner.TestRunner.Progressed();
        }));
        Check(ReferenceEquals(proved.Proof, full) && full.Depth == ProofDepth.Full && seen.Count == full.Cases.Count && !full.Recorded, $"the full proof: {full.Summary}");
        foreach (var type in BuiltInTypes.All.Types)
        {
            Check(full.Cases.Any(c => c.Operation == "Move" && c.Type == type.Name) && full.Cases.Any(c => c.Operation == "StoredMatMul" && c.Type == type.Name),
                $"{type.Name}: moved and multiplied");
        }

        foreach (var c in full.Cases.Where(c => c.Outcome == ProofOutcome.Agrees))
        {
            Check(c.DeviceMs > 0 && c.CpuMs > 0, $"{c.Operation} timed on both sides: {c.DeviceMs} / {c.CpuMs} ms");
        }

        Check(full.Differing.Count == 0 || full.Differing.All(d => d.Operation is not ("Copy" or "Move" or "BatchedMatMul")),
            $"{proved}: {string.Join("; ", full.Differing.Select(d => $"{d.Operation} {d.Type}: {d.Difference}"))}");
        if (ProofRecords.Folder() is not null)
        {
            var recorded = ProofRecords.Load(proved, backend, ProofDepth.Full);
            Check(recorded is { Recorded: true, Depth: ProofDepth.Full } && recorded.Cases.Count == full.Cases.Count
                  && recorded.Cases.Zip(full.Cases).All(p => p.First.Operation == p.Second.Operation && p.First.Outcome == p.Second.Outcome && p.First.Type == p.Second.Type),
                "the record holds the proof as it ran");
        }
    }

    private static IElementType TypeOf(string name) => BuiltInTypes.All.Types.First(t => t.Name == name);

    // The proof's XRounding case alone, for each type the device rounds x for as a kernel writes it (none on the CPU and on
    // devices without such writers): every writer agrees with the product's own rounding and the host's, bit for bit; a
    // type a device reads but has no writer for keeps its line, "no writer on this device", with nothing run.
    internal static void DeviceRoundsXAsItWrites(Device device)
    {
        var backend = Proved(device).Backend;
        int seed = 0x5eed;
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (backend.XRoundingWriters(type.Description) == 0)
            {
                if (device.Type != DeviceType.Cpu && backend.Reads(type.Description) && !backend.Refused(Ops.StoredMatMul.Index))
                {
                    var none = ProofCases.XRounding.Run(backend, type, seed++, ProofDepth.Full);
                    Check(none.Outcome == ProofOutcome.OnHost && none.Difference is { } why && why.StartsWith("no writer on this device", StringComparison.Ordinal)
                          && none.DeviceMs is null && none.CpuMs is null, $"XRounding ({type.Name}) without a writer: {none.Outcome}: {none.Difference}");
                }

                continue;
            }

            var first = backend.XRoundingWriter(0, type.Description, new Random(seed));
            var proved = ProofCases.XRounding.Run(backend, type, seed++, ProofDepth.Full);
            Console.WriteLine($"  XRounding ({type.Name}, {first?.Digits} digit(s), chunk sums {first?.Chunk}): {proved.Outcome}{(proved.Difference is { } d ? ": " + d : "")}");
            Check(proved.Outcome == ProofOutcome.Agrees, $"XRounding ({type.Name}): {proved.Outcome}: {proved.Difference}");
        }
    }

    internal static void DeviceProofRefuses(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateTempSubdirectory("idrak-proof-").FullName;
        try
        {
            WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = folder, ["IDRAK_DEVICE_PROOF"] = null }, () =>
            {
                // An operation whose results differ is refused as the device opens: it takes its host path from then on,
                // and the refusal is reported.
                var gather = new Device(WrongKind.Instance, new WrongFound(new WrongBackend(wrongGather: true, wrongCopy: false), 0));
                var refused = new List<DeviceFailed>();
                ProofReport? report;
                using (Telemetry.Subscribe(new FailedHook(refused)))
                {
                    var opened = gather.Backend;
                    report = gather.Proof;
                    Check(report is { Recorded: false, DeviceRefused: null, Differing: [{ Operation: "Gather", Outcome: ProofOutcome.Differs }], Refused: ["Gather → host"] }
                          && report.Summary == "1 differ: Gather → host" && opened.Refused(Ops.Gather.Index) && !opened.Refused(Ops.Fill.Index),
                        $"the wrong gather differs and is refused, alone: {report?.Summary}");
                    Check(refused.Any(e => e.Operation == "Gather" && e.RetriedOnHost), "the refusal is reported");
                }

                using (var table = Tensor.From([1f, 2f, 3f, 4f, 5f, 6f], [3, 2], gather))
                using (var ids = Tensor.Indices([2, 0], gather))
                using (var rows = table.EmbeddingLookup(ids))
                {
                    Check(rows.ToArray() is [5f, 6f, 1f, 2f], $"a refused gather runs on the host: {string.Join(", ", rows.ToArray())}");
                }

                // A warm start (the same device opened again) reads the record: the same refusal, nothing run.
                var again = new Device(WrongKind.Instance, new WrongFound(new WrongBackend(wrongGather: true, wrongCopy: false), 0));
                var warm = again.Backend;
                Check(again.Proof is { Recorded: true, Refused: ["Gather → host"] } warmReport && warmReport.Cases.Count == report!.Cases.Count
                      && warm.Refused(Ops.Gather.Index) && warmReport.Summary == "1 differ: Gather → host, recorded",
                    $"the record read at a warm start: {again.Proof?.Summary}");

                // The proof run again: the refused operation is not proved again.
                var rerun = DeviceProof.Run(gather, ProofDepth.Open, null);
                Check(rerun.Cases.Single(c => c.Operation == "Gather").Outcome == ProofOutcome.Refused && rerun.Summary == "1 differ: Gather → host",
                    $"a refused operation is reported refused: {rerun.Summary}");

                // A basic copy that differs refuses the whole device, for the process.
                var copy = new Device(WrongKind.Instance, new WrongFound(new WrongBackend(wrongGather: false, wrongCopy: true), 1));
                for (int i = 0; i < 2; i++)
                {
                    try
                    {
                        _ = copy.Backend;
                        Check(false, "a device whose copy differs is refused");
                    }
                    catch (DeviceException e)
                    {
                        Check(e.Message.Contains("refused by its proof", StringComparison.Ordinal) && e.Message.Contains("Copy differs", StringComparison.Ordinal)
                              && copy.Proof?.DeviceRefused is not null && copy.Proof.Summary.StartsWith("refused: Copy", StringComparison.Ordinal), e.Message);
                    }
                }
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        // The settings.
        Check(DeviceProof.Setting(null) == (ProofDepth.Open, false) && DeviceProof.Setting("full") == (ProofDepth.Full, false)
              && DeviceProof.Setting("OFF") == (null, false) && DeviceProof.Setting("throw") == (ProofDepth.Open, true), "IDRAK_DEVICE_PROOF's values");
        try
        {
            DeviceProof.Setting("sometimes");
            Check(false, "an unknown setting is refused");
        }
        catch (InvalidOperationException e)
        {
            Check(e.Message.Contains("open, full, off or throw", StringComparison.Ordinal), e.Message);
        }
    }

    internal static void DefaultFromRecords(Device device)
    {
        CpuOnly(device);
        Check(Device.DefaultSet && Device.Default == device, $"the runner pins the default to the device of its pass ({Device.Default})");
        string folder = Directory.CreateTempSubdirectory("idrak-proof-default-").FullName;
        try
        {
            WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = folder, ["IDRAK_DEVICE_PROOF"] = null }, () =>
            {
                var backend = new WrongBackend(wrongGather: false, wrongCopy: false);
                var kind = new PickKind();
                var listed = new Device(kind, new WrongFound(backend, 0, listed: true));
                var hidden = new Device(kind, new WrongFound(new WrongBackend(wrongGather: false, wrongCopy: false), 1));
                kind.Found = [listed, hidden];
                IDeviceKind[] kinds = [CpuDevices.Kind, kind];
                ProofReport Proved(Device on, double deviceMs, double cpuMs, string? refused = null) => new(on.ToString(), ProofDepth.Open,
                    [new ProvedCase("Copy", null, ProofOutcome.Agrees, null, null, null), new ProvedCase("BatchedMatMul", null, ProofOutcome.Agrees, null, deviceMs, cpuMs)],
                    [], refused, Recorded: false, 1);

                Check(DeviceProof.Fastest(kinds, out string none) == Device.Cpu && none.Contains("no listed device", StringComparison.Ordinal), $"no record: {none}");
                ProofRecords.Save(listed, backend, Proved(listed, 0.01, 0.1));
                ProofRecords.Save(hidden, backend, Proved(hidden, 0.001, 0.1));
                Check(DeviceProof.Fastest(kinds, out string fastest) == listed && fastest.Contains("0.01 ms, the CPU's 0.1 ms", StringComparison.Ordinal),
                    $"the fastest listed device that agrees (one reached by name only is not picked): {fastest}");
                ProofRecords.Save(listed, backend, Proved(listed, 0.5, 0.1));
                Check(DeviceProof.Fastest(kinds, out string slower) == Device.Cpu && slower.Contains("0.5 ms", StringComparison.Ordinal), $"slower than the CPU: {slower}");
                ProofRecords.Save(listed, backend, Proved(listed, 0.01, 0.1, refused: "Copy differs"));
                Check(DeviceProof.Fastest(kinds, out string refusedWhy) == Device.Cpu, $"a refused device is not picked: {refusedWhy}");
                ProofRecords.Save(listed, backend, Proved(listed, 0.01, 0.1));
                WithEnvironment(new Dictionary<string, string?> { ["IDRAK_DEVICE_PROOF"] = "off" }, () =>
                    Check(DeviceProof.Fastest(kinds, out string off) == Device.Cpu && off.Contains("IDRAK_DEVICE_PROOF=off", StringComparison.Ordinal), $"the proof off: {off}"));
                WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = "0" }, () =>
                    Check(DeviceProof.Fastest(kinds, out string unkept) == Device.Cpu, $"no records kept: {unkept}"));
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A test kind whose devices the test hands it.
    private sealed class PickKind : IDeviceKind
    {
        public IReadOnlyList<Device> Found { get; set; } = [];

        public string Name => "pick";

        public string Display => "Pick";

        public string Summary => "a test kind whose devices the test makes";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => Found;

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "A test device: proves the default is picked from the proofs' records.";
    }

    private sealed class FailedHook(List<DeviceFailed> events) : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public void OnDeviceFailed(in DeviceFailed e)
        {
            if (e.Device == "wrong")
            {
                lock (events)
                {
                    events.Add(e);
                }
            }
        }
    }

    // A test kind for devices whose kernels give wrong results.
    private sealed class WrongKind : IDeviceKind
    {
        public static readonly WrongKind Instance = new();

        public string Name => "wrong";

        public string Display => "Wrong";

        public string Summary => "a test device whose kernels give wrong results";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => [];

        public string? UnavailableReason => "a test kind: its devices are made by the test";

        public string? Fix => null;

        public string Why => "A test device: proves a device's proof refuses what differs.";
    }

    private sealed class WrongFound(WrongBackend backend, int ordinal, bool listed = false) : IFoundDevice
    {
        public int Ordinal => ordinal;

        public string Name => backend.Name;

        public DeviceType Type => DeviceType.Other;

        public Guid? Uuid => null;

        public long? MemoryBytes => null;

        public string? Driver => null;

        public bool Listed => listed;

        public string? Note => "test backend";

        public bool IsOpen => true;

        public Backend Open() => backend;

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;
    }

    // Memory and copies (as the minimal backend's), a gather of its own that writes zeros, a copy that flips a bit.
    private sealed class WrongBackend(bool wrongGather, bool wrongCopy) : Backend
    {
        private readonly MemoryAccountant _memory = new(() => null, "wrong");

        public override BackendCapabilities Capabilities { get; } = CpuBackend.Instance.Capabilities;

        public override string Kind => "wrong";

        public override string Name => wrongCopy ? "wrong copy" : "wrong gather";

        public override Storage Allocate(int length, bool zeroed)
        {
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

        public override void Upload(ReadOnlySpan<float> source, Storage destination) => source.CopyTo(((MinimalStorage)destination).Data);

        public override void Download(Storage source, Span<float> destination) => ((MinimalStorage)source).Data.AsSpan(0, destination.Length).CopyTo(destination);

        public override void DownloadRange(Storage source, int offset, Span<float> destination) =>
            ((MinimalStorage)source).Data.AsSpan(offset, destination.Length).CopyTo(destination);

        public override void Synchronize()
        {
        }

        public override void Copy(Storage x, Storage y, int n)
        {
            ((MinimalStorage)x).Data.AsSpan(0, n).CopyTo(((MinimalStorage)y).Data);
            if (wrongCopy && n > 0)
            {
                ((MinimalStorage)y).Data[0] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(((MinimalStorage)y).Data[0]) ^ 1);
            }
        }

        public override void GatherKernel(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
        {
            if (!wrongGather)
            {
                base.GatherKernel(table, indices, y, count, dim, vocabulary);
                return;
            }

            ((MinimalStorage)y).Data.AsSpan(0, count * dim).Clear();
        }
    }
}
