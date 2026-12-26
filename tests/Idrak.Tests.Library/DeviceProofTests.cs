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

        // The work a model step runs (the default device's measure): each step type the device reads, its decoding and its
        // prompt product, agreeing, timed on both sides at its shape; then the head to head's timers on the device, by its
        // own clock where it keeps one.
        var stepTypes = ModelStep.Types(backend, DeviceProof.OpenTypes).ToList();
        var steps = open.Cases.Where(c => c.Operation is ModelStep.Decode or ModelStep.Prompt).ToList();
        foreach (var step in steps)
        {
            Console.WriteLine($"    {step.Operation} ({step.Type}) {step.Shape}: {step.Outcome}, device {step.DeviceMs:0.####} ms, cpu {step.CpuMs:0.####} ms");
        }

        Check(stepTypes.All(t => steps.Count(s => s.Type == t.Name) == 2)
              && steps.All(s => s.Outcome == ProofOutcome.Agrees && s.DeviceMs > 0 && s.CpuMs > 0 && s.Shape is not null),
            $"the open proof's model step ({string.Join(", ", stepTypes.Select(t => t.Name))}): {string.Join("; ", steps.Select(s => $"{s.Operation} {s.Type} {s.Outcome} {s.Shape}"))}");
        if (stepTypes.Count > 0)
        {
            using var timers = new ModelStep.Timers(backend, DeviceProof.OpenTypes, 7);
            double sample = timers.Sample();
            bool clock = backend.DeviceTiming?.TimeQueued(static () => { }, 1) is not null;
            Console.WriteLine($"    head to head's step on {proved}: {sample:0.###} ns a weight value, {(timers.Clocked ? "by the device's clock" : "by the host's")}");
            Check(timers.Any && sample > 0 && timers.Clocked == clock, $"the head to head's step: {sample} ns a weight value, clocked {timers.Clocked} (the device's clock {clock})");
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

    // The precision gate's shares (ComputeResources.PrecisionShare, Int8PrecisionShare) decide both the lanes a device offers
    // and the bound its proof holds them to. A copy of a type's description (`with`: a plan of its own, made under the shares
    // in use) read at the default (nothing set) offers lanes that take x as one int8 digit (the int8 default of a scaled
    // integer block type, ProductPrecision.Int8Share; a device may offer lanes of more digits beside them), which the proof's
    // StoredReference passes; a copy read under an eighth
    // set takes x as no fewer than two int8 digits wherever a lane takes int8 digits, and its proof agrees; the default's
    // copy proved under an eighth set fails (its plan, made at the default, still held). Each case is run alone
    // (ProofCases.StoredReference.Run): nothing is refused. The CPU's integer lanes round x to one digit whatever the shares:
    // it has nothing to show here.
    internal static void DeviceProofHoldsTheShare(Device device)
    {
        if (device.Type == DeviceType.Cpu)
        {
            Console.WriteLine("  cpu: its integer lanes round x to one int8 digit whatever the shares (no gate)");
            return;
        }

        var backend = device.Backend;
        const int K = 1024;
        (int M, int N)[] shapes = [(4, 37), (67, 131)];                 // (StoredReference's shapes)
        List<XRounding> Roundings(TypeDescription description) =>
            [.. shapes.SelectMany(s => Enumerable.Range(0, backend.StoredProductWays(description, s.M, K))
                .Select(way => backend.StoredProductRounding(way, description, s.M, s.N, K)).OfType<XRounding>())];

        double? saved = ComputeResources.PrecisionShareSetting, savedInt8 = ComputeResources.Int8PrecisionShare;
        int seed = 0x5a4e;
        try
        {
            foreach (var type in new IElementType[] { Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type })
            {
                (ComputeResources.PrecisionShareSetting, ComputeResources.Int8PrecisionShare) = (null, null);
                var atDefault = new TestType($"{type.Name} (the default shares)", type.Description with { });
                if (!backend.Reads(atDefault.Description) || backend.Refused(Ops.StoredMatMul.Index))
                {
                    Console.WriteLine($"  {type.Name}: {device} does not read it");
                    continue;
                }

                var defaultWays = Roundings(atDefault.Description);
                var passes = ProofCases.StoredReference.Run(backend, atDefault, seed, ProofDepth.Full);
                int one = defaultWays.Count(r => r is { Form: XForm.Int8Blocks, Terms: 1 });
                Console.WriteLine($"  {type.Name} at the default shares: {defaultWays.Count} ways, {one} taking x as one int8 digit; proof {passes.Outcome}");
                Check(one > 0, $"{type.Name} at the default shares: one-digit lanes offered ({string.Join("; ", defaultWays)})");
                Check(passes.Outcome == ProofOutcome.Agrees, $"{type.Name} at the default shares: the proof {passes.Outcome}: {passes.Difference}");

                ComputeResources.PrecisionShareSetting = ProductPrecision.Share;
                var eighth = new TestType($"{type.Name} (an eighth set)", type.Description with { });
                var eighthWays = Roundings(eighth.Description);
                var proved = ProofCases.StoredReference.Run(backend, eighth, seed++, ProofDepth.Full);
                Console.WriteLine($"  {type.Name} under an eighth set: {eighthWays.Count} ways, int8 digits {string.Join(", ", eighthWays.Where(r => r.Form == XForm.Int8Blocks).Select(r => r.Terms).Distinct())}; proof {proved.Outcome}");
                Check(eighthWays.Count > 0 && eighthWays.All(r => r.Form != XForm.Int8Blocks || r.Terms >= 2), $"{type.Name} under an eighth set: no lane takes x as one int8 digit ({string.Join("; ", eighthWays)})");
                Check(proved.Outcome == ProofOutcome.Agrees, $"{type.Name} under an eighth set: the proof {proved.Outcome}: {proved.Difference}");

                var fails = ProofCases.StoredReference.Run(backend, atDefault, seed++, ProofDepth.Full);
                Console.WriteLine($"  {type.Name}'s one-digit lanes under an eighth set: {fails.Outcome}: {fails.Difference}");
                Check(fails.Outcome == ProofOutcome.Differs && fails.Difference is { } why && why.Contains("exceeds the type's gate", StringComparison.Ordinal),
                    $"{type.Name}'s one-digit lanes under an eighth set: the proof {fails.Outcome}: {fails.Difference}");
            }
        }
        finally
        {
            (ComputeResources.PrecisionShareSetting, ComputeResources.Int8PrecisionShare) = (saved, savedInt8);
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
                        $"the wrong gather differs and is refused, alone: {report?.Summary} ({string.Join(", ", report?.Cases.Select(c => $"{c.Operation} {c.Outcome}{(c.Difference is { } d ? ": " + d : "")}") ?? [])})");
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
                var otherBackend = new WrongBackend(wrongGather: false, wrongCopy: false);
                var kind = new PickKind();
                var listed = new Device(kind, new WrongFound(backend, 0, listed: true));
                var hidden = new Device(kind, new WrongFound(new WrongBackend(wrongGather: false, wrongCopy: false), 1));
                var other = new Device(kind, new WrongFound(otherBackend, 2, listed: true));
                kind.Found = [listed, hidden];
                IDeviceKind[] kinds = [CpuDevices.Kind, kind];

                // Each device opened first, as a device that recorded its proof was: its record walks the proof's own cases
                // in their order, so the records written below (a few cases each) are not its own proof's, and a device
                // opened after them (the head to head below) would prove itself again and write its record over them.
                _ = (listed.Backend, hidden.Backend, other.Backend);

                // A record of a model step of the step's type (asked among the open types) on a weight of 1000 x 1000 values:
                // its decoding product `decode` ms on the device and `cpuDecode` on the CPU, its prompt's `prompt` and
                // `cpuPrompt`; a step's score (ns a weight value) is then the prompt's ms plus 256 times the decoding product's.
                string stepType = ModelStep.Types(CpuBackend.Instance, DeviceProof.OpenTypes).First().Name;
                ProvedCase[] Steps(double decode, double prompt, double cpuDecode, double cpuPrompt) =>
                [
                    new(ModelStep.Decode, stepType, ProofOutcome.Agrees, null, decode, cpuDecode) { Shape = "1x1000x1000" },
                    new(ModelStep.Prompt, stepType, ProofOutcome.Agrees, null, prompt, cpuPrompt) { Shape = $"{ModelStep.PromptRows}x1000x1000" },
                ];
                ProofReport Proved(Device on, ProvedCase[] steps, string? refused = null) => new(on.ToString(), ProofDepth.Open,
                    [new ProvedCase("Copy", null, ProofOutcome.Agrees, null, null, null), new ProvedCase("BatchedMatMul", null, ProofOutcome.Agrees, null, null, null), .. steps],
                    [], refused, Recorded: false, 1);

                Check(DeviceProof.Fastest(kinds, out string none) == Device.Cpu && none.Contains("no listed device", StringComparison.Ordinal), $"no record: {none}");
                ProofRecords.Save(listed, backend, Proved(listed, Steps(0.01, 1.0, 0.1, 10.0)));          // 3.56 against the CPU's 35.6
                ProofRecords.Save(hidden, backend, Proved(hidden, Steps(0.001, 0.1, 0.1, 10.0)));
                var read = ProofRecords.Steps(listed);
                Check(read is { Count: 2 } && read.All(s => s.Shape is not null) && ModelStep.Score(read, cpu: false) is { } recordedScore && Math.Abs(recordedScore - 3.56) < 1e-9
                      && ModelStep.Score(read, cpu: true) is { } cpuScore && Math.Abs(cpuScore - 35.6) < 1e-9,
                    $"the step's cases read back with their shapes, scored: {string.Join(", ", read?.Select(s => $"{s.Operation} {s.DeviceMs} {s.CpuMs} {s.Shape}") ?? [])}");
                Check(DeviceProof.Fastest(kinds, out string fastest) == listed && fastest.Contains("pick:0 3.56", StringComparison.Ordinal)
                      && fastest.Contains("cpu 35.6", StringComparison.Ordinal) && !fastest.Contains("pick:1", StringComparison.Ordinal),
                    $"the fastest listed device at a model step (one reached by name only is not picked): {fastest}");
                ProofRecords.Save(listed, backend, Proved(listed, Steps(0.2, 10.0, 0.1, 10.0)));          // 61.2
                Check(DeviceProof.Fastest(kinds, out string slower) == Device.Cpu && slower.StartsWith("the CPU", StringComparison.Ordinal)
                      && slower.Contains("pick:0 61.2", StringComparison.Ordinal), $"slower than the CPU: {slower}");
                ProofRecords.Save(listed, backend, Proved(listed, Steps(0.01, 1.0, 0.1, 10.0), refused: "Copy differs"));
                Check(DeviceProof.Fastest(kinds, out string refusedWhy) == Device.Cpu, $"a refused device is not picked: {refusedWhy}");
                ProofRecords.Save(listed, backend, Proved(listed, [new(ModelStep.Decode, stepType, ProofOutcome.Agrees, null, 0.01, 0.1) { Shape = "1x1000x1000" }]));
                Check(DeviceProof.Fastest(kinds, out string half) == Device.Cpu && half.Contains("no listed device", StringComparison.Ordinal),
                    $"a step without its prompt is no step: {half}");
                ProofRecords.Save(listed, backend, Proved(listed, Steps(0.01, 1.0, 0.1, 10.0)));
                WithEnvironment(new Dictionary<string, string?> { ["IDRAK_DEVICE_PROOF"] = "off" }, () =>
                    Check(DeviceProof.Fastest(kinds, out string off) == Device.Cpu && off.Contains("IDRAK_DEVICE_PROOF=off", StringComparison.Ordinal), $"the proof off: {off}"));
                WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = "0" }, () =>
                    Check(DeviceProof.Fastest(kinds, out string unkept) == Device.Cpu, $"no records kept: {unkept}"));

                // Two listed devices within 3 % of each other tie, whatever their order: re-timed head to head. These test devices
                // read no step type of their own, so none runs a step and the least score stands; a head to head the default's
                // record holds for this very tie decides it without re-timing, even for the device with the higher score, until
                // a tied record changes.
                kind.Found = [listed, hidden, other];
                ProofRecords.Save(other, otherBackend, Proved(other, Steps(0.01, 1.05, 0.1, 10.0)));      // 3.61: within 3 % of 3.56
                Check(DeviceProof.Fastest(kinds, out string unrun) == listed && unrun.Contains("could not be re-timed", StringComparison.Ordinal),
                    $"a tie no device could re-time: the least score stands: {unrun}");
                string tie = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"{ProofRecords.Who(listed)} {ModelStep.Score(Steps(0.01, 1.0, 0.1, 10.0), cpu: false):R}; {ProofRecords.Who(other)} {ModelStep.Score(Steps(0.01, 1.05, 0.1, 10.0), cpu: false):R}");
                ProofRecords.Decide(tie, other.ToString(), "pick:0 3.7, pick:2 3.5 ns a weight value");
                Check(DeviceProof.Fastest(kinds, out string decided) == other && decided.Contains("re-timed head to head, pick:0 3.7, pick:2 3.5", StringComparison.Ordinal)
                      && decided.Contains("(recorded)", StringComparison.Ordinal), $"the recorded head to head decides the tie: {decided}");
                ProofRecords.Save(other, otherBackend, Proved(other, Steps(0.01, 1.04, 0.1, 10.0)));
                Check(DeviceProof.Fastest(kinds, out string changed) == listed && changed.Contains("could not be re-timed", StringComparison.Ordinal),
                    $"a tied record that changed is a new tie: {changed}");
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A listed device with no model step recorded (an empty proof folder) is opened and proved by the default's pick: picked
    // where its step is faster, the proof's time said; the CPU picked while it is listed is said as a device notice.
    internal static void DefaultProvesUnrecorded(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateTempSubdirectory("idrak-proof-unrecorded-").FullName;
        var notices = new List<DeviceFailed>();
        using var hook = Telemetry.Subscribe(new DefaultNotices(notices));
        try
        {
            WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = folder, ["IDRAK_DEVICE_PROOF"] = null }, () =>
            {
                var kind = new PickKind();
                IDeviceKind[] kinds = [CpuDevices.Kind, kind];
                bool Said(string what) => notices.Any(n => n.Message.Contains(what, StringComparison.Ordinal));

                // Its clock reports a thousandth of its time: its step scores faster than the CPU's.
                var fast = new Device(kind, new StepFound(new StepBackend(clockShare: 0.001), 0));
                kind.Found = [fast];
                Check(fast.Proof is null && ProofRecords.Steps(fast) is null, "an empty proof folder: the device unopened, no step recorded");
                var picked = DeviceProof.Fastest(kinds, out string why);
                Check(fast.Proof is { Recorded: false, DeviceRefused: null } && ProofRecords.Steps(fast) is { } recorded
                      && ModelStep.Score(recorded, cpu: false) is not null, $"the pick opened it: its open proof timed the step and recorded it ({fast.Proof?.Summary})");
                Check(picked == fast && why.StartsWith("the fastest", StringComparison.Ordinal) && why.Contains("pick:0 proved as it opened in ", StringComparison.Ordinal)
                      && notices.Count == 0, $"faster: picked, what proving it took said, no notice: {why}");
                Check(DeviceProof.Fastest(kinds, out string warm) == fast && warm.Contains("(recorded)", StringComparison.Ordinal)
                      && !warm.Contains("proved as it opened", StringComparison.Ordinal), $"the next pick reads its record: {warm}");

                // A thousand times its time: slower than the CPU, the CPU picked and said.
                var slow = new Device(kind, new StepFound(new StepBackend(clockShare: 1000), 1));
                kind.Found = [slow];
                Check(DeviceProof.Fastest(kinds, out string slower) == Device.Cpu && slower.StartsWith("the CPU", StringComparison.Ordinal)
                      && slower.Contains("pick:1 proved as it opened in ", StringComparison.Ordinal) && Said("the default device is the CPU, not pick:1"),
                    $"slower: the CPU, said as a notice: {slower}");

                // The proof off and no records kept: the CPU, said; a device that does not open: left out, the CPU said.
                notices.Clear();
                WithEnvironment(new Dictionary<string, string?> { ["IDRAK_DEVICE_PROOF"] = "off" }, () =>
                    Check(DeviceProof.Fastest(kinds, out string off) == Device.Cpu && Said("IDRAK_DEVICE_PROOF=off"), $"the proof off: the CPU, said: {off}"));
                notices.Clear();
                WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = "0" }, () =>
                    Check(DeviceProof.Fastest(kinds, out string unkept) == Device.Cpu && Said("IDRAK_TUNING_CACHE=0"), $"no records kept: the CPU, said: {unkept}"));
                notices.Clear();
                var broken = new Device(kind, new StepFound(null, 2));
                kind.Found = [broken];
                Check(DeviceProof.Fastest(kinds, out string unopened) == Device.Cpu && unopened.Contains("pick:2 did not open", StringComparison.Ordinal)
                      && Said("the default device is the CPU, not pick:2"), $"a device that does not open: left out, the CPU said: {unopened}");
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A device's proof records of builds run in turn are kept side by side (ProofRecords): each build reads its own, the pick
    // the one used last; past ComputeResources.TuningBuildsKept the least recently used is left out; a file of the older
    // format (one record) is read and written again as this format's.
    internal static void ProofRecordsKeptPerBuild(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateTempSubdirectory("idrak-proof-builds-").FullName;
        int bound = ComputeResources.TuningBuildsKept;
        try
        {
            WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = folder }, () =>
            {
                var kind = new PickKind();
                var on = new Device(kind, new StepFound(new StepBackend(1, "build a"), 0));
                kind.Found = [on];
                StepBackend[] builds = [new(1, "build a"), new(1, "build b"), new(1, "build c")];
                string stepType = ModelStep.Types(CpuBackend.Instance, DeviceProof.OpenTypes).First().Name;
                ProofReport Report(double decode) => new(on.ToString(), ProofDepth.Open,
                [
                    new ProvedCase("Copy", null, ProofOutcome.Agrees, null, null, null),
                    new ProvedCase(ModelStep.Decode, stepType, ProofOutcome.Agrees, null, decode, 0.1) { Shape = "1x1000x1000" },
                    new ProvedCase(ModelStep.Prompt, stepType, ProofOutcome.Agrees, null, 1.0, 10.0) { Shape = $"{ModelStep.PromptRows}x1000x1000" },
                ], [], null, Recorded: false, 1);
                double? Decode(ProofReport? report) => report?.Cases.FirstOrDefault(c => c.Operation == ModelStep.Decode)?.DeviceMs;

                ProofRecords.Save(on, builds[0], Report(0.01));
                ProofRecords.Save(on, builds[1], Report(0.02));
                Check(ProofRecords.Steps(on)?.First(s => s.Operation == ModelStep.Decode).DeviceMs == 0.02, "the pick reads the record saved last");
                Check(Decode(ProofRecords.Load(on, builds[0], ProofDepth.Open)) == 0.01 && Decode(ProofRecords.Load(on, builds[1], ProofDepth.Open)) == 0.02,
                    "two builds saving in turn each read their own record");

                ComputeResources.TuningBuildsKept = 2;
                _ = ProofRecords.Load(on, builds[0], ProofDepth.Open);                // used now: the most recently used
                ProofRecords.Save(on, builds[2], Report(0.03));
                Check(ProofRecords.Load(on, builds[1], ProofDepth.Open) is null && Decode(ProofRecords.Load(on, builds[0], ProofDepth.Open)) == 0.01
                      && Decode(ProofRecords.Load(on, builds[2], ProofDepth.Open)) == 0.03, "past the bound the least recently used is left out");

                string path = Directory.GetFiles(Path.Combine(folder, "proof"), "*-open.txt").Single();
                string text = System.IO.File.ReadAllText(path);
                int second = text.IndexOf("idrak-proof 2", 1, StringComparison.Ordinal);
                System.IO.File.WriteAllText(path, (second > 0 ? text[..second] : text).Replace("idrak-proof 2", "idrak-proof 1", StringComparison.Ordinal));
                Check(Decode(ProofRecords.Load(on, builds[2], ProofDepth.Open)) == 0.03 && ProofRecords.Load(on, builds[0], ProofDepth.Open) is null,
                    "a file of the older format (one record) is read");
                ProofRecords.Save(on, builds[0], Report(0.04));
                Check(!System.IO.File.ReadAllText(path).Contains("idrak-proof 1", StringComparison.Ordinal)
                      && Decode(ProofRecords.Load(on, builds[2], ProofDepth.Open)) == 0.03 && Decode(ProofRecords.Load(on, builds[0], ProofDepth.Open)) == 0.04,
                    "written again as this format's, its record kept beside the new one");
            });
        }
        finally
        {
            ComputeResources.TuningBuildsKept = bound;
            Directory.Delete(folder, recursive: true);
        }
    }

    // The default's pick waits for a device's proof (no record holds its step) at most ComputeResources.DefaultPickWait
    // times the best's proof: a slow one is left out, said, and recorded as not finished, so the next pick skips it without
    // waiting; its proof goes on, and once it has ended its record holds its step and the pick scores it.
    internal static void DefaultPickWaitsBounded(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateTempSubdirectory("idrak-proof-wait-").FullName;
        double wait = ComputeResources.DefaultPickWait;
        try
        {
            WithEnvironment(new Dictionary<string, string?> { ["IDRAK_TUNING_CACHE"] = folder, ["IDRAK_DEVICE_PROOF"] = null }, () =>
            {
                ComputeResources.DefaultPickWait = 0.2;
                var kind = new PickKind();
                IDeviceKind[] kinds = [CpuDevices.Kind, kind];
                var fast = new Device(kind, new StepFound(new StepBackend(clockShare: 0.001), 0));
                var slow = new Device(kind, new StepFound(new StepBackend(clockShare: 0.01), 1, openMs: 4000));  // past 0.2 times the fast one's proof
                kind.Found = [fast, slow];
                var watch = System.Diagnostics.Stopwatch.StartNew();
                Check(DeviceProof.Fastest(kinds, out string first) == fast && first.Contains("pick:1 still proving past 0.2 times pick:0's proof", StringComparison.Ordinal)
                      && first.Contains("left out of this pick, recorded as not finished", StringComparison.Ordinal),
                    $"the slow device not waited for, what happened to it said: {first}");
                double firstMs = watch.Elapsed.TotalMilliseconds;
                Check(ProofRecords.Facts(slow)?.Unfinished is { } unfinished && unfinished.Contains("slower than pick:0", StringComparison.Ordinal),
                    $"recorded as not finished: {ProofRecords.Facts(slow)?.Unfinished}");
                watch.Restart();
                Check(DeviceProof.Fastest(kinds, out string next) == fast && next.Contains("pick:1 not proved: still proving past", StringComparison.Ordinal)
                      && watch.Elapsed.TotalMilliseconds < firstMs, $"the next pick skips it without waiting ({watch.Elapsed.TotalMilliseconds:0} ms, the first {firstMs:0} ms): {next}");
                _ = slow.Backend;                                                  // its proof, going on since, ended
                var facts = ProofRecords.Facts(slow);
                var picked = DeviceProof.Fastest(kinds, out string later);
                Check(facts is { Steps: not null, Unfinished: null } && picked == fast && later.Contains("pick:1 ", StringComparison.Ordinal)
                      && !later.Contains("not proved", StringComparison.Ordinal),
                    $"once its proof ended, its record holds its step and the pick scores it: {later}");
            });
        }
        finally
        {
            ComputeResources.DefaultPickWait = wait;
            Directory.Delete(folder, recursive: true);
        }
    }

    // The default's notices (DeviceProof.Fastest's CPU while a device is listed).
    private sealed class DefaultNotices(List<DeviceFailed> events) : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public void OnDeviceFailed(in DeviceFailed e)
        {
            if (e.Operation == "default device")
            {
                lock (events)
                {
                    events.Add(e);
                }
            }
        }
    }

    // A listed test device whose backend times a model step (null: one that does not open).
    private sealed class StepFound(StepBackend? backend, int ordinal, int openMs = 0) : IFoundDevice
    {
        public int Ordinal => ordinal;

        public string Name => "step test device";

        public DeviceType Type => DeviceType.Other;

        public Guid? Uuid => null;

        public long? MemoryBytes => null;

        public string? Driver => null;

        public bool Listed => true;

        public string? Note => "test backend";

        public bool IsOpen => false;

        public Backend Open()
        {
            Thread.Sleep(openMs);                                              // a slow device's start, as a driver's can be
            return backend ?? throw new DeviceException("pick", "a test device that does not open");
        }

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;
    }

    // Memory and copies as the minimal backend's, every stored type read, a stored product of its own (the host's, so its
    // results are the CPU's and a model step's proof runs), a small memory (the step's weight small), and a clock of its
    // own that reports `clockShare` of the host's time (faster or slower than the CPU as the test asks).
    private sealed class StepBackend(double clockShare, string? kernels = null) : Backend, IMemoryReport, IDeviceTiming
    {
        // The build its records name (ProofRecords.Identity), as another build's kernels would: the test's, else its own.
        public override string KernelsIdentity => kernels ?? base.KernelsIdentity;

        private readonly MemoryAccountant _memory = new(() => null, "step");

        public override BackendCapabilities Capabilities { get; } = CpuBackend.Instance.Capabilities;

        public override string Kind => "step";

        public override string Name => "step test device";

        public long LastCacheBytes => 0;

        public double? TimeQueued(Action run, int runs)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            for (int i = 0; i < runs; i++)
            {
                run();
            }

            return System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds * clockShare;
        }

        long? IMemoryReport.ReportAvailableMemory() => 64L << 20;

        long? IMemoryReport.ReportFreeMemory() => null;

        public override bool Reads(TypeDescription description) => true;

        [ReadsStored(nameof(weight))]
        public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k) => base.StoredMatMulKernel(x, weight, y, m, n, k);

        public override Storage Allocate(int length, bool zeroed)
        {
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

        public override void Copy(Storage x, Storage y, int n) => ((MinimalStorage)x).Data.AsSpan(0, n).CopyTo(((MinimalStorage)y).Data);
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

        // It reads the int32 indices (and a stored table) as the devices' gathers do: an override that does not say so is
        // handed none (the stored-operand guard runs those calls on the host), so the wrong gather would never run.
        [ReadsStored(nameof(table), nameof(indices))]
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
