// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Operations;
using Idrak.Abstraction.Types;

namespace Idrak.Abstraction.Devices;

/// <summary>How much of <see cref="DeviceProof"/> runs.</summary>
public enum ProofDepth
{
    /// <summary>
    /// The proof a device runs when it is opened: each case once on a few thousand values at most, the typed cases for the
    /// types handed in (the stored product of each type the device reads; as a device opens, float32 and int32), then the
    /// work a model step runs (<see cref="ModelStep"/>) timed on both sides, recorded so a warm start reads the record and
    /// the default device is chosen from it (<see cref="DeviceProof.Fastest"/>).
    /// </summary>
    Open,

    /// <summary>Every case, every type handed in, odd shapes beside the open proof's, each case timed on the device and the CPU (on demand).</summary>
    Full,
}

/// <summary>What one case of a device's proof found.</summary>
public enum ProofOutcome
{
    /// <summary>The device's results agree with the CPU's: bit for bit where the case asks it, else within the operation's tolerance.</summary>
    Agrees,

    /// <summary>The device has no kernel of its own for the operation (or does not read the type where it lives): it runs on the host already.</summary>
    OnHost,

    /// <summary>The device's results differ from the CPU's: the operation is refused on the device (it takes its host or composed path).</summary>
    Differs,

    /// <summary>The operation was refused on the device before the case ran (an earlier proof, its record): it runs its default path.</summary>
    Refused,

    /// <summary>The device's operation threw: the operation is refused on the device as one that differs.</summary>
    Failed,
}

/// <summary>One case of a device's proof: its operation, the type it ran with, what it found and, when timed, each side's time per call.</summary>
/// <param name="Operation">The operation (<see cref="Operation.Name"/>; "Copy" and "Move" for the device's copies).</param>
/// <param name="Type">The stored type the case ran with (<see cref="IElementType.Name"/>), or null for float32 values.</param>
/// <param name="Outcome">What it found.</param>
/// <param name="Difference">How the device's results differ (the first element, how many, by how much), or why it failed; null when they agree.</param>
/// <param name="DeviceMs">The device's settled time per call in ms (<see cref="Faster"/>), when timed.</param>
/// <param name="CpuMs">The CPU's settled time per call in ms, when timed.</param>
public sealed record ProvedCase(string Operation, string? Type, ProofOutcome Outcome, string? Difference, double? DeviceMs, double? CpuMs)
{
    /// <summary>
    /// The shape a model step's case was timed at ("1x4096x4096": rows, outputs, inputs; <see cref="ModelStep"/>), which
    /// its times are read against; null for every other case.
    /// </summary>
    public string? Shape { get; init; }
}

/// <summary>What a device's proof found: each case, the operations it refused, and whether the whole device was refused.</summary>
/// <param name="Device">The device ("cuda:0").</param>
/// <param name="Depth">How much ran.</param>
/// <param name="Cases">Each case, in the order they ran.</param>
/// <param name="Refused">
/// The operations refused on the device (they take their host or composed path), each with that path ("Gather → host"),
/// and the types whose stored product the device no longer reads ("StoredMatMul (float4_e2m1) → host").
/// </param>
/// <param name="DeviceRefused">Why the whole device was refused (a basic copy or product differs), or null.</param>
/// <param name="Recorded">Whether the report was read from the device's record (a warm start) rather than run.</param>
/// <param name="Milliseconds">How long the proof (or reading its record) took.</param>
public sealed record ProofReport(string Device, ProofDepth Depth, IReadOnlyList<ProvedCase> Cases, IReadOnlyList<string> Refused, string? DeviceRefused, bool Recorded, double Milliseconds)
{
    /// <summary>What the device's kernels ran as when the cases ran (<see cref="Backend.KernelPaths"/>), recorded with them.</summary>
    public IReadOnlyList<string> Paths { get; init; } = [];

    /// <summary>The cases whose results agree.</summary>
    public int Agreeing => Cases.Count(c => c.Outcome == ProofOutcome.Agrees);

    /// <summary>The cases whose results differ or whose operation threw.</summary>
    public IReadOnlyList<ProvedCase> Differing => [.. Cases.Where(c => c.Outcome is ProofOutcome.Differs or ProofOutcome.Failed)];

    /// <summary>
    /// One line for a listing: "12 agree", "2 differ: Gather → host, StridedCopy → host" (the cases that differ now or
    /// differed before, their operations refused), "refused: …", with ", recorded" after a report read from the record.
    /// </summary>
    public string Summary
    {
        get
        {
            int differing = Cases.Count(c => c.Outcome is ProofOutcome.Differs or ProofOutcome.Failed or ProofOutcome.Refused);
            string text = DeviceRefused is { } why ? "refused: " + why
                : differing > 0 ? string.Create(CultureInfo.InvariantCulture, $"{differing} differ: {string.Join(", ", Refused)}")
                : string.Create(CultureInfo.InvariantCulture, $"{Agreeing} agree");
            return Recorded ? text + ", recorded" : text;
        }
    }
}

/// <summary>
/// One case of a device's proof (<see cref="DeviceProof"/>): an operation run on the device and on the CPU on the same
/// seeded inputs, the results compared.
/// </summary>
public interface IProofCase
{
    /// <summary>The operation it proves (<see cref="Operation.Name"/>; "Copy" and "Move" for the device's copies).</summary>
    string Operation { get; }

    /// <summary>Whether it runs once for each stored type (a stored product, a move of stored words) rather than once on float32 values.</summary>
    bool Typed { get; }

    /// <summary>
    /// Runs the case on <paramref name="device"/> and on the CPU: <paramref name="type"/> for a typed case, the inputs drawn
    /// from <paramref name="seed"/>; at <see cref="ProofDepth.Full"/> on odd shapes too, and timed.
    /// </summary>
    /// <param name="device">The device's backend.</param>
    /// <param name="type">The stored type of a typed case; null otherwise.</param>
    /// <param name="seed">The seed of its inputs.</param>
    /// <param name="depth">How much of the case runs.</param>
    ProvedCase Run(Backend device, IElementType? type, int seed, ProofDepth depth);
}

/// <summary>
/// Proves a device: each case (<see cref="Cases"/>) runs an operation on the device and on the CPU backend on the same
/// seeded inputs and compares the results (<see cref="Comparisons.Difference(ReadOnlySpan{float}, ReadOnlySpan{float}, float)"/>):
/// copies, gathers, permutes and integer paths bit for bit, the rest within each operation's tolerance; a stored
/// tensor's words, type and bytes must survive an upload, a copy inside the device and a move to the CPU (no widening).
/// An operation whose results differ (or that throws) is refused on the device (<see cref="Backend.Refuse"/>): it then
/// takes its host or composed path; a type whose stored product differs is no longer read by the device
/// (<see cref="Backend.RefuseType"/>: its products go through the host, its layers to the CPU). When the basic copy,
/// move or float32 product differs, the whole device is refused.
/// </summary>
/// <remarks>
/// A device runs the open proof when it is opened (<see cref="Device.Backend"/>; the CPU's kind never), unless
/// IDRAK_DEVICE_PROOF says otherwise: open (the default), full, off, or throw (a case that differs stops the device). Its
/// report is <see cref="Device.Proof"/>. The proof is recorded under the cache folder (tuning/proof, a file a device and
/// depth, keyed by its UUID or name, its driver and its kernels' and the CPU's builds; IDRAK_TUNING_CACHE=0 keeps none):
/// a warm start reads the record, refuses what it refused, and runs nothing.
/// </remarks>
public static class DeviceProof
{
    // The types a device proves as it opens: float32's stored product (where it reads float32 weights as stored) and
    // the moves of float32 and int32 words.
    private static readonly IElementType[] s_openTypes = [F32.Type, I32.Type];

    // Idrak.Abstraction's own types, each referenced directly: the full proof's when none are handed in, and the types
    // a record's refused stored products are named among.
    private static readonly IElementType[] s_ownTypes =
    [
        F32.Type, BF16.Type, F16.Type, F64.Type, F8E4M3.Type, F8E5M2.Type, F4E2M1.Type, F8E8M0.Type,
        I8.Type, U8.Type, I16.Type, U16.Type, I32.Type, U32.Type, I64.Type, U64.Type, I4.Type, U2.Type, Bool.Type,
    ];

    /// <summary>The types a device proves as it opens, and the model step's types are asked among (<see cref="ModelStep.Types"/>).</summary>
    internal static IReadOnlyList<IElementType> OpenTypes => s_openTypes;

    /// <summary>Every case, in the order they run: the basic copy first, the products last, a model step's work at the end.</summary>
    public static IReadOnlyList<IProofCase> Cases { get; } = Array.AsReadOnly<IProofCase>(
    [
        ProofCases.Copy, ProofCases.Move, ProofCases.Fill, ProofCases.Unary, ProofCases.Binary, ProofCases.Affine,
        ProofCases.SumRows, ProofCases.Softmax, ProofCases.RmsNorm, ProofCases.Gather, ProofCases.Permute, ProofCases.StridedCopy,
        ProofCases.MatMul, ProofCases.StoredMatMul, ProofCases.StoredReference, ProofCases.StoredGather, ProofCases.StoredGroup,
        ProofCases.XRounding, ProofCases.DecodeStep, ProofCases.PromptStep,
    ]);

    /// <summary>
    /// Runs the proof on <paramref name="device"/> (never read from its record): every case at <paramref name="depth"/>,
    /// the typed ones for each type of <paramref name="types"/> (none handed in: float32 and int32 at the open depth,
    /// Idrak.Abstraction's own types at the full one) that applies: at the open depth the stored product of each type the
    /// device reads (<see cref="Backend.Reads"/>), every type at the full one; the rounding of x as a kernel writes it, at
    /// either depth, only for the types the device has such kernels for (<see cref="Backend.XRoundingWriters"/>). Refuses each operation (or stored type)
    /// that differs, records a full proof's report, and keeps it as <see cref="Device.Proof"/>.
    /// </summary>
    /// <param name="device">The device; the CPU proves nothing (every case agrees with itself).</param>
    /// <param name="depth">How much runs.</param>
    /// <param name="types">The stored types to prove, or null.</param>
    /// <param name="progress">Each case as it is proved, or null.</param>
    /// <exception cref="DeviceException">The whole device was refused (its basic copy, move or float32 product differs).</exception>
    public static ProofReport Run(Device device, ProofDepth depth, ITypeProvider? types, IProgress<ProvedCase>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        var report = Prove(device, device.Backend, depth, types?.Types, progress, record: depth == ProofDepth.Full);
        device.Proof = report;
        return report.DeviceRefused is { } why ? throw Refusal(device, why) : report;
    }

    /// <summary>The proof IDRAK_DEVICE_PROOF asks for when a device is opened: its depth, or null for none; and whether a difference throws.</summary>
    /// <exception cref="InvalidOperationException">The setting is none of open, full, off and throw.</exception>
    internal static (ProofDepth? Depth, bool Throws) Setting(string? setting)
    {
        string text = setting?.Trim() ?? "";
        return text.Length == 0 || text.Equals("open", StringComparison.OrdinalIgnoreCase) || text == "1" ? (ProofDepth.Open, false)
            : text.Equals("full", StringComparison.OrdinalIgnoreCase) ? (ProofDepth.Full, false)
            : text.Equals("throw", StringComparison.OrdinalIgnoreCase) ? (ProofDepth.Open, true)
            : TuningFiles.IsOff(text) ? (null, false)
            : throw new InvalidOperationException($"IDRAK_DEVICE_PROOF is '{text}': open, full, off or throw.");
    }

    /// <summary>
    /// The proof a device runs as it opens (<see cref="Device"/>, on <paramref name="backend"/>, the device's backend not
    /// yet handed out): its record when one matches, else the proof IDRAK_DEVICE_PROOF asks for; null when it asks for
    /// none or the device is the CPU.
    /// </summary>
    /// <exception cref="DeviceException">The whole device was refused, or (IDRAK_DEVICE_PROOF=throw) a case differs.</exception>
    internal static ProofReport? Opened(Device device, Backend backend)
    {
        if (ReferenceEquals(device.DeviceKind, CpuDevices.Kind) || backend is CpuBackend or DeferredBackend)
        {
            return null;                                                   // the deferred device holds no memory: nothing to prove
        }

        var (depth, throws) = Setting(Environment.GetEnvironmentVariable("IDRAK_DEVICE_PROOF"));
        if (depth is not { } asked)
        {
            return null;
        }

        var report = Recorded(device, backend, asked) ?? Prove(device, backend, asked, null, null, record: true);
        device.Proof = report;                                             // kept with a refusal too
        if (report.DeviceRefused is { } why)
        {
            throw Refusal(device, why);
        }

        if (throws && report.Differing is [var first, ..])
        {
            throw new DeviceException(device.Kind, $"{device} differs from the CPU (IDRAK_DEVICE_PROOF=throw): {first.Operation}{(first.Type is { } t ? " (" + t + ")" : "")}: {first.Difference}");
        }

        return report;
    }

    /// <summary>
    /// The default device the saved proofs pick: the one that runs a model step's work fastest (<see cref="ModelStep"/>).
    /// Each listed device of <paramref name="kinds"/> (the CPU's kind aside) whose record (its open proof's, else its full
    /// one's; the device and driver it names this one's; not refused) holds its model step agreeing and timed, and the CPU,
    /// are scored by that step's time a weight value (<see cref="ModelStep.Score"/>: a prompt's rows prompted at once and as
    /// many decoded one at a time; each device by its own clock, the CPU by settled host rounds, its fastest among the
    /// records): the least wins. A listed device with no such record (a fresh cache or tuning folder, a driver update) is
    /// opened, and its open proof times the step and records it (once: a warm start reads the record); one its record
    /// refused is left out, as is one that does not open. Every one within 3 % of the least ties (the owner's tie rule),
    /// and the tied ones are re-timed head to head, each opened and timed its own way, the least total winning by any
    /// amount: once, the outcome recorded beside the proofs and read while the tied records stand
    /// (<see cref="ProofRecords.Decided"/>). The CPU when no listed device proved a step, when the proof is off
    /// (IDRAK_DEVICE_PROOF=off) or no records are kept (IDRAK_TUNING_CACHE=0). <paramref name="why"/> says which, with the
    /// times and the devices proved here; and wherever the CPU is picked while another device is listed, the reason goes out
    /// as a device notice too (<see cref="Telemetry.DeviceFailed"/>, at <see cref="TelemetryLevel.Devices"/>: a verbose
    /// run's lines, an app's log), so it is never silent.
    /// </summary>
    public static Device Fastest(IEnumerable<IDeviceKind> kinds, out string why)
    {
        ArgumentNullException.ThrowIfNull(kinds);

        // Each kind lists its devices at once, side by side (its driver's start: CUDA's, Vulkan's instance and devices, the
        // HIP runtime's search), so the pick waits for the slowest rather than for them all in turn.
        var others = kinds.Where(kind => !ReferenceEquals(kind, CpuDevices.Kind)).ToList();
        Parallel.ForEach(others, kind =>
        {
            try
            {
                _ = kind.Devices;
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                // a kind that cannot list its devices lists none below either
            }
        });

        var listed = new List<Device>();
        foreach (var kind in others)
        {
            try
            {
                listed.AddRange(kind.Devices.Where(found => found.Found.Listed));
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
            }
        }

        if (Setting(Environment.GetEnvironmentVariable("IDRAK_DEVICE_PROOF")).Depth is null)
        {
            return OnCpu(listed, "the CPU: the proof is off (IDRAK_DEVICE_PROOF=off)", out why);
        }

        if (ProofRecords.Folder() is null)
        {
            return OnCpu(listed, "the CPU: no proof is recorded (IDRAK_TUNING_CACHE=0)", out why);
        }

        var scored = new List<(Device Device, double Score)>();
        var proved = new List<string>();
        var left = new List<string>();
        double cpu = double.MaxValue;
        string types = "";
        (Device Device, double Score, double? Ms)? best = null;              // the best scored so far, its proof's time

        // A device's step scored (the CPU's beside it, the fastest among the records), the best kept with its proof's time.
        void Score(Device device, IReadOnlyList<ProvedCase> steps, double? ms)
        {
            if (ModelStep.Score(steps, cpu: false) is { } score && ModelStep.Score(steps, cpu: true) is { } cpuScore)
            {
                scored.Add((device, score));
                cpu = Math.Min(cpu, cpuScore);
                types = types.Length > 0 ? types : string.Join(", ", Once(steps.Select(s => s.Type)));
                if (best is not { } b || score < b.Score)
                {
                    best = (device, score, ms);
                }
            }
        }

        // The recorded steps first, then each device without one proved as it opens, in the order listed: past
        // ComputeResources.DefaultPickWait times the best's proof the pick goes on without it (recorded as not finished,
        // its proof going on), so the start never waits long on a device that scores behind.
        var unproved = new List<Device>();
        foreach (var device in listed)
        {
            var facts = ProofRecords.Facts(device);
            if (facts?.Steps is { } recorded)
            {
                Score(device, recorded, facts.Value.Ms);
            }
            else if (facts?.Refused is { } refused)
            {
                left.Add($"{device} refused by its recorded proof ({refused})");
            }
            else if (facts?.Unfinished is { } unfinished)
            {
                left.Add($"{device} not proved: {unfinished} (recorded at an earlier start; proved again where its device or driver changes, or where it is named)");
            }
            else
            {
                unproved.Add(device);
            }
        }

        foreach (var device in unproved)
        {
            double share = ComputeResources.DefaultPickWait;
            double? limit = share > 0 && best is { Ms: { } bestMs } ? share * bestMs : null;
            long start = Stopwatch.GetTimestamp();
            try
            {
                if (limit is { } ms)
                {
                    var opening = Task.Run(() => _ = device.Backend);                // opened: its open proof times a model step, recorded
                    if (!opening.Wait(TimeSpan.FromMilliseconds(ms)))
                    {
                        _ = opening.ContinueWith(static t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
                        string past = string.Create(CultureInfo.InvariantCulture,
                            $"still proving past {share:0.##} times {best!.Value.Device}'s proof ({ms:0} ms), so slower than {best.Value.Device}");
                        ProofRecords.Unfinish(device, past);
                        left.Add($"{device} {past}: left out of this pick, recorded as not finished; its proof goes on and records its step when it ends");
                        continue;
                    }
                }
                else
                {
                    _ = device.Backend;                                            // opened: its open proof times a model step, recorded
                }
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                var cause = e is AggregateException { InnerException: { } inner } ? inner : e;
                left.Add($"{device} did not open ({cause.Message})");
                continue;
            }

            var steps = ProofRecords.Steps(device) ?? StepsOf(device.Proof);
            double took = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if (steps is null)
            {
                left.Add($"{device}'s proof timed no model step");
                continue;
            }

            proved.Add(string.Create(CultureInfo.InvariantCulture,
                $"{device} {(device.Proof is { Recorded: false } ? "proved as it opened" : "opened")} in {took:0} ms"));
            Score(device, steps, took);
        }

        string notes = (proved.Count > 0 ? "; " + string.Join(", ", proved) + " (its step recorded for the next start)" : "")
                       + (left.Count > 0 ? "; left out: " + string.Join("; ", left) : "");
        if (scored.Count == 0)
        {
            return OnCpu(listed, "the CPU: no listed device has a model step recorded (its proof times one as it opens)" + notes, out why);
        }

        scored.Add((Device.Cpu, cpu));
        scored.Sort((a, b) => a.Score.CompareTo(b.Score));
        string Scores() => string.Join(", ", scored.Select(s => string.Create(CultureInfo.InvariantCulture, $"{s.Device} {s.Score:0.###}")));
        string basis = string.Create(CultureInfo.InvariantCulture,
            $"a model step's work ({types}: {ModelStep.PromptRows} rows prompted at once and as many decoded one at a time), ns a weight value: {Scores()} (recorded)");
        var tied = scored.Where(s => s.Score * ModelStep.TieMargin <= scored[0].Score).ToList();
        string how = "";
        var won = tied.Count == 1 ? tied[0].Device : HeadToHead(tied, out how);
        why = (won == Device.Cpu ? "the CPU" : "the fastest") + " at " + basis + (tied.Count == 1 ? "" : "; " + how) + notes;
        return won == Device.Cpu ? OnCpu(listed, why, out why) : won;
    }

    // The CPU picked while `listed` devices could have been: the reason as a device notice too (a verbose run's line, an
    // app's log), so a default on the CPU is never silent.
    private static Device OnCpu(List<Device> listed, string reason, out string why)
    {
        why = reason;
        if (listed.Count > 0)
        {
            Telemetry.DeviceFailed(new DeviceFailed(listed[0].Kind, "default device",
                $"the default device is the CPU, not {string.Join(", ", listed)}: {reason}", RetriedOnHost: false,
                Hint: "--device or Device.Default names the device to run on; the default is measured where the proof is on (IDRAK_DEVICE_PROOF) and its records kept (IDRAK_TUNING_CACHE)"));
        }

        return Device.Cpu;
    }

    // A proof's model step (ModelStep.Score: each step type's decoding and prompt products agreeing and timed on both
    // sides), or null: a report not recorded (a cache folder that cannot be written) still scores the device it proved.
    private static IReadOnlyList<ProvedCase>? StepsOf(ProofReport? report)
    {
        if (report is null || report.DeviceRefused is not null)
        {
            return null;
        }

        var steps = report.Cases.Where(c => c.Operation is ModelStep.Decode or ModelStep.Prompt).ToList();
        return ModelStep.Score(steps, cpu: false) is not null && ModelStep.Score(steps, cpu: true) is not null ? steps : null;
    }

    // The tied candidates (within 3 % of the least score) re-timed head to head, once: the outcome the default's record holds
    // for this very tie where it holds one; else each candidate opened (a device that cannot open, or runs no step, is left
    // out) and its step timed its own way (ModelStep.Timers), HeadToHeadRounds rounds, the candidates forwards in even rounds
    // and backwards in odd ones, the least total winning by any amount; recorded. `how` says what decided it.
    private static Device HeadToHead(List<(Device Device, double Score)> tied, out string how)
    {
        long start = Stopwatch.GetTimestamp();
        string line = string.Join("; ", tied.Select(c => string.Create(CultureInfo.InvariantCulture, $"{ProofRecords.Who(c.Device)} {c.Score:R}")));
        if (ProofRecords.Decided(line) is { } decided)
        {
            foreach (var (device, _) in tied)
            {
                if (device.ToString() == decided.Won)
                {
                    how = $"{string.Join(", ", tied.Select(c => c.Device.ToString()))} tie within 3 %: re-timed head to head, {decided.Times} (recorded)";
                    return device;
                }
            }
        }

        var timed = new List<(Device Device, ModelStep.Timers Timers)>();
        try
        {
            foreach (var (device, _) in tied)
            {
                try
                {
                    var timers = new ModelStep.Timers(device.Backend, s_openTypes, 0x5eed);
                    if (timers.Any)
                    {
                        timed.Add((device, timers));
                    }
                    else
                    {
                        timers.Dispose();
                    }
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    // a device that does not open or run its step now is left out of the head to head
                }
            }

            if (timed.Count == 0)
            {
                how = "the tie could not be re-timed (no tied device ran its step): the least score stands";
                return tied[0].Device;
            }

            var totals = new double[timed.Count];
            for (int round = 0; round < HeadToHeadRounds; round++)
            {
                for (int i = 0; i < timed.Count; i++)
                {
                    int at = round % 2 == 0 ? i : timed.Count - 1 - i;
                    totals[at] += timed[at].Timers.Sample();
                }
            }

            int best = 0;
            for (int i = 1; i < totals.Length; i++)
            {
                best = totals[i] < totals[best] ? i : best;
            }

            string times = string.Join(", ", timed.Select((t, i) => string.Create(CultureInfo.InvariantCulture, $"{t.Device} {totals[i] / HeadToHeadRounds:0.###}")))
                           + " ns a weight value";
            ProofRecords.Decide(line, timed[best].Device.ToString(), times);
            how = string.Create(CultureInfo.InvariantCulture,
                $"{string.Join(", ", tied.Select(c => c.Device.ToString()))} tie within 3 %: re-timed head to head, {times} ({Stopwatch.GetElapsedTime(start).TotalMilliseconds:0} ms)");
            return timed[best].Device;
        }
        finally
        {
            foreach (var (_, timers) in timed)
            {
                timers.Dispose();
            }
        }
    }

    // Rounds of the default's head to head (HeadToHead): each candidate's step timed once a round.
    private const int HeadToHeadRounds = 8;

    private static DeviceException Refusal(Device device, string why) =>
        new(device.Kind, $"{device} was refused by its proof: {why}. IDRAK_DEVICE_PROOF=off opens it unproved.");

    // Runs every case; refuses what differs (the basic cases refuse the device); records the report.
    private static ProofReport Prove(Device device, Backend backend, ProofDepth depth, IReadOnlyList<IElementType>? handed, IProgress<ProvedCase>? progress, bool record)
    {
        long start = Stopwatch.GetTimestamp();
        var types = handed ?? (depth == ProofDepth.Open ? s_openTypes : s_ownTypes);

        // The cases run each lane themselves (StoredProductWay); the products they run besides take the standing or the
        // formula's choice: nothing measured for shapes no model runs (Backend.HoldMeasurements), the CPU's references'
        // included (CpuTuning.HoldMeasurements: their widths and lanes only split the work).
        using var held = backend.HoldMeasurements();
        using var cpuHeld = CpuTuning.HoldMeasurements();
        var cases = new List<ProvedCase>();
        var typesRefused = new List<string>();
        string? deviceRefused = null;
        int seed = 0x5eed;
        foreach (var proof in Cases)
        {
            foreach (var type in Types(proof, backend, depth, types))
            {
                var proved = Safely(proof, backend, type, seed++, depth, types);
                cases.Add(proved);
                progress?.Report(proved);
                if (proved.Outcome is ProofOutcome.Differs or ProofOutcome.Failed)
                {
                    if (proof.Typed && type is not null && proof is ProofCase { Basic: false } && backend.RefuseType(type.Description))
                    {
                        // a stored type the device no longer reads: its products through the host, the operation kept
                        typesRefused.Add(TypeRefusal(proof.Operation, type.Name));
                        Telemetry.DeviceFailed(new DeviceFailed(device.Kind, proof.Operation, $"{device}: {Described(proved)}", RetriedOnHost: true,
                            Hint: $"its proof refused reading {type.Name} where it lives: its products go through the host"));
                    }
                    else if (proof is ProofCase { Op: { } op, Basic: false })
                    {
                        backend.Refuse(op.Index);
                        Telemetry.DeviceFailed(new DeviceFailed(device.Kind, op.Name, $"{device}: {Described(proved)}", RetriedOnHost: true,
                            Hint: "its proof refused the operation: it takes its " + PathOf(op) + " path"));
                    }
                    else
                    {
                        deviceRefused ??= Described(proved);
                    }
                }
            }
        }

        // A module of the device's own that did not load (Backend.KernelFailures) fails the proof: its operations agreed only
        // through the host.
        foreach (string failure in backend.KernelFailures)
        {
            var proved = new ProvedCase("KernelLoad", null, ProofOutcome.Differs, failure, null, null);
            cases.Add(proved);
            progress?.Report(proved);
        }

        var report = new ProofReport(device.ToString(), depth, cases, [.. Refusals(backend), .. typesRefused], deviceRefused, Recorded: false,
            Stopwatch.GetElapsedTime(start).TotalMilliseconds) { Paths = backend.KernelPaths };
        if (record)
        {
            ProofRecords.Save(device, backend, report);
        }

        return report;
    }

    // The types a case runs with: none (null once) for an untyped case; for the stored product the types the device
    // reads (the open proof) or every type (the full proof: an unread one runs on the host); for a move int32 and the
    // types read (open), every type (full); for the rounding of x as a kernel writes it the same, a type no kernel of the
    // device rounds x for (Backend.XRoundingWriters) given its line "no writer on this device" with nothing run on either
    // side, so a set that leaves a type without writers shows it. A model step's cases at either depth: the step's types
    // asked among the types a device proves as it opens (ModelStep.Types), so every record holds the same step.
    private static IEnumerable<IElementType?> Types(IProofCase proof, Backend backend, ProofDepth depth, IReadOnlyList<IElementType> types)
    {
        if (!proof.Typed)
        {
            yield return null;
            yield break;
        }

        if (proof is ProofCase { Clocked: true })
        {
            foreach (var type in ModelStep.Types(backend, s_openTypes))
            {
                yield return type;
            }

            yield break;
        }

        if (ReferenceEquals(proof, ProofCases.StoredGroup) && depth != ProofDepth.Full)
        {
            yield break;                                                   // groups of two types: the full proof's
        }

        bool moves = proof is ProofCase { Basic: true };
        if (moves && !types.Any(t => ReferenceEquals(t, I32.Type)))
        {
            yield return I32.Type;
        }

        foreach (var type in types)
        {
            if (depth == ProofDepth.Full || backend.Reads(type.Description) || (moves && (ReferenceEquals(type, I32.Type) || ReferenceEquals(type, F32.Type))))
            {
                yield return type;
            }
        }
    }

    // A case's run, a throw kept as its failure; the library's own cases are handed the proof's types (a mixed group's
    // partners, StoredGroup).
    private static ProvedCase Safely(IProofCase proof, Backend backend, IElementType? type, int seed, ProofDepth depth, IReadOnlyList<IElementType> types)
    {
        try
        {
            using var handled = DeviceException.Handled();
            return proof is ProofCase own ? own.Run(backend, type, seed, depth, types) : proof.Run(backend, type, seed, depth);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return new ProvedCase(proof.Operation, type?.Name, ProofOutcome.Failed, e.GetType().Name + ": " + e.Message, null, null);
        }
    }

    // `names` in order, each once (equal ones side by side once sorted).
    private static List<string?> Once(IEnumerable<string?> names)
    {
        var sorted = names.Order(StringComparer.Ordinal).ToList();
        var once = new List<string?>(sorted.Count);
        for (int i = 0; i < sorted.Count; i++)
        {
            if (i == 0 || sorted[i] != sorted[i - 1])
            {
                once.Add(sorted[i]);
            }
        }

        return once;
    }

    private static string Described(ProvedCase proved) =>
        $"{proved.Operation}{(proved.Type is { } t ? " (" + t + ")" : "")} {(proved.Outcome == ProofOutcome.Failed ? "failed" : "differs")}: {proved.Difference}";

    // The path a refused operation takes.
    private static string PathOf(Operation op) => op.Fallback switch
    {
        KernelSource.Host => "host",
        KernelSource.Composed => "composed",
        _ => "caller's",
    };

    // The operations refused on the device, each with its path ("Gather → host").
    internal static IReadOnlyList<string> Refusals(Backend backend) =>
        [.. Ops.All.Where(op => backend.Refused(op.Index)).Select(op => op.Name + " → " + PathOf(op))];

    private static string TypeRefusal(string operation, string type) => $"{operation} ({type}) → host";

    // The device's record of a proof at the depth when it matches its identity, walked in the proof's own order (each
    // case's place holding that case of that type, as Prove runs them, then the modules that did not load): its refusals
    // applied as Prove applies them, its report kept; null where a place holds another case, or the count differs (the
    // record is another proof's: the device is proved again whole). Nothing is looked up by name.
    private static ProofReport? Recorded(Device device, Backend backend, ProofDepth depth)
    {
        long start = Stopwatch.GetTimestamp();
        if (ProofRecords.Load(device, backend, depth) is not { } recorded)
        {
            return null;
        }

        var types = depth == ProofDepth.Open ? s_openTypes : s_ownTypes;
        var cases = recorded.Cases;
        var typesRefused = new List<string>();
        int at = 0;
        foreach (var proof in Cases)
        {
            foreach (var type in Types(proof, backend, depth, types))
            {
                if (at >= cases.Count || cases[at].Operation != proof.Operation || cases[at].Type != type?.Name)
                {
                    return null;
                }

                if (cases[at++].Outcome is ProofOutcome.Differs or ProofOutcome.Failed)
                {
                    if (proof.Typed && type is not null && proof is ProofCase { Basic: false } && backend.RefuseType(type.Description))
                    {
                        typesRefused.Add(TypeRefusal(proof.Operation, type.Name));
                    }
                    else if (proof is ProofCase { Op: { } op, Basic: false })
                    {
                        backend.Refuse(op.Index);
                    }
                }
            }
        }

        for (; at < cases.Count; at++)
        {
            if (cases[at].Operation != "KernelLoad")
            {
                return null;
            }
        }

        return recorded with { Refused = [.. Refusals(backend), .. typesRefused], Recorded = true, Milliseconds = Stopwatch.GetElapsedTime(start).TotalMilliseconds };
    }
}

// The proof's records: one text file a device and depth under the cache folder's tuning/proof, one record a build in it
// (its identity: the device, driver and kernels, Identity), the most recently used first, at most
// ComputeResources.TuningBuildsKept: builds run in turn each keep their own proof rather than proving again over the other's.
internal static class ProofRecords
{
    // A record's first line: this format's (records side by side), or the older one's (a file of one record, read the same).
    private const string Header = "idrak-proof 2", OlderHeader = "idrak-proof 1";

    // The records of a file's lines in their order (the most recently used first): each from its first line to the next's.
    private static List<(int Start, int End)> Records(string[] lines)
    {
        var starts = new List<int>();
        for (int i = 0; i < lines.Length; i++)
        {
            if (lines[i] is Header or OlderHeader)
            {
                starts.Add(i);
            }
        }

        var records = new List<(int Start, int End)>(starts.Count);
        for (int i = 0; i < starts.Count; i++)
        {
            records.Add((starts[i], i + 1 < starts.Count ? starts[i + 1] : lines.Length));
        }

        return records;
    }

    // Whether a record names `device` and `driver` (and, where given, `kernels` and `depth`), a case or its refusal after them.
    private static bool Names(string[] lines, (int Start, int End) record, string device, string driver, string? kernels = null, ProofDepth? depth = null) =>
        record.End - record.Start >= 6 && lines[record.Start + 1] == "device: " + device && lines[record.Start + 2] == "driver: " + driver
        && (kernels is null || lines[record.Start + 3] == "kernels: " + kernels) && (depth is null || lines[record.Start + 4] == "depth: " + depth);

    // The most recently used record of `device` and its driver in the file of `depth`: the lines and the record, or null.
    private static (string[] Lines, (int Start, int End) Record)? Latest(Device device, ProofDepth depth)
    {
        if (File(device, depth) is not { } path || !System.IO.File.Exists(path))
        {
            return null;
        }

        var lines = System.IO.File.ReadAllLines(path);
        foreach (var record in Records(lines))
        {
            if (Names(lines, record, Who(device), device.Found.Driver ?? ""))
            {
                return (lines, record);
            }
        }

        return null;
    }

    // A record's lines from its first, its first line this format's.
    private static void AppendRecord(StringBuilder text, string[] lines, (int Start, int End) record)
    {
        text.Append(Header).Append('\n');
        for (int i = record.Start + 1; i < record.End; i++)
        {
            if (lines[i].Length > 0)
            {
                text.Append(lines[i]).Append('\n');
            }
        }
    }

    // The folder, or null when IDRAK_TUNING_CACHE turns the cache off (a path it names holds a proof folder).
    internal static string? Folder()
    {
        string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        if (TuningFiles.IsOff(setting))
        {
            return null;
        }

        return setting is { Length: > 0 } && setting is not "1" && !string.Equals(setting, "true", StringComparison.OrdinalIgnoreCase)
            ? Path.Combine(setting, "proof")
            : Path.Combine(ComputeResources.CacheFolder, "tuning", "proof");
    }

    // What the record belongs to: the device (its UUID, else its kind, ordinal and name), its driver, its kernels (the
    // precision gate's share among them where it is not the default: Backend.KernelsIdentity) and the CPU's build (the
    // reference the device was proved against).
    internal static (string Device, string Driver, string Kernels) Identity(Device device, Backend backend) =>
        (Who(device), device.Found.Driver ?? "", $"{backend.KernelsIdentity}; cpu {Build(typeof(DeviceProof).Assembly)}");

    // The device a record names: "cuda:0 <its UUID>", else its kind and ordinal and its name.
    internal static string Who(Device device)
    {
        var found = device.Found;
        return found.Uuid is { } uuid ? $"{device} {uuid:D}" : $"{device} {found.Name}";
    }

    // An assembly's build: its informational version and its module's id (a new id for every change of its code).
    internal static string Build(Assembly assembly) =>
        $"{assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? assembly.GetName().Version?.ToString() ?? ""} {assembly.ManifestModule.ModuleVersionId:N}";

    private static string? File(Device device, ProofDepth depth)
    {
        if (Folder() is not { } folder)
        {
            return null;
        }

        var found = device.Found;
        string key = (found.Uuid is { } uuid ? $"{device.Kind}-{uuid:N}" : $"{device.Kind}-{device.Ordinal}-{found.Name}") + (depth == ProofDepth.Open ? "-open" : "-full");
        var name = new StringBuilder(key.Length);
        foreach (char ch in key)
        {
            name.Append(char.IsAsciiLetterOrDigit(ch) || ch is '.' or '-' ? ch : '_');
        }

        return Path.Combine(folder, name + ".txt");
    }

    // What the device's record says without opening the device (its open proof's, else its full one's; the most recently
    // used of its device and driver): its model step whole (ModelStep.Score: each step type's decoding and prompt products
    // agreeing, timed on both sides, at their shapes; null where it refused the device), why it refused the device, why its
    // proof did not finish (Unfinish), and how long the proof took; null where there is no such record.
    internal static (IReadOnlyList<ProvedCase>? Steps, string? Refused, string? Unfinished, double? Ms)? Facts(Device device)
    {
        foreach (var depth in (ReadOnlySpan<ProofDepth>)[ProofDepth.Open, ProofDepth.Full])
        {
            try
            {
                if (Latest(device, depth) is not { } latest)
                {
                    continue;
                }

                var (lines, record) = latest;
                var steps = new List<ProvedCase>();
                string? refused = null, unfinished = null;
                double? ms = null;
                for (int i = record.Start + 5; i < record.End; i++)
                {
                    var parts = lines[i].Split('\t');
                    if (lines[i].StartsWith("refused: ", StringComparison.Ordinal))
                    {
                        refused ??= lines[i]["refused: ".Length..];
                    }
                    else if (lines[i].StartsWith("unfinished: ", StringComparison.Ordinal))
                    {
                        unfinished ??= lines[i]["unfinished: ".Length..];
                    }
                    else if (parts is ["ms", var text])
                    {
                        ms = Number(text);
                    }
                    else if (Case(parts) is { Operation: ModelStep.Decode or ModelStep.Prompt } step)
                    {
                        steps.Add(step);
                    }
                }

                bool whole = refused is null && ModelStep.Score(steps, cpu: false) is not null && ModelStep.Score(steps, cpu: true) is not null;
                if (whole || refused is not null || unfinished is not null || depth == ProofDepth.Full)
                {
                    return (whole ? steps : null, refused, unfinished, ms);
                }
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }

        return null;
    }

    // The model step's cases of the device's record (Facts), or null.
    internal static IReadOnlyList<ProvedCase>? Steps(Device device) => Facts(device)?.Steps;

    // Why the device's record (Facts) refused the whole device, or null.
    internal static string? Refusal(Device device) => Facts(device)?.Refused;

    // Records that the device's proof did not finish within the default's pick (`why`): a record of its device and driver
    // alone (its kernels unknown while it opens), first, so later picks skip it until a proof that finishes (its own
    // record, then first) or another device or driver; best effort.
    internal static void Unfinish(Device device, string why)
    {
        try
        {
            if (File(device, ProofDepth.Open) is not { } path)
            {
                return;
            }

            string who = Who(device), driver = device.Found.Driver ?? "";
            var text = new StringBuilder();
            text.Append(Header).Append('\n').Append("device: ").Append(who).Append('\n').Append("driver: ").Append(driver).Append('\n')
                .Append("kernels: -\n").Append("depth: ").Append(ProofDepth.Open).Append('\n').Append("unfinished: ").Append(Line(why)).Append('\n');
            Rewrite(path, (who, driver, "-"), ProofDepth.Open, text.ToString());
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    // A record's case line ("case", the operation, the type or "-", the outcome, the device's and the CPU's ms or "-", the
    // difference or "-", and a model step's shape after them), or null where the line is no case.
    private static ProvedCase? Case(string[] parts)
    {
        if (parts is not ["case", var op, var type, var outcome, var deviceMs, var cpuMs, var difference, ..] || parts.Length > 8
            || !Enum.TryParse<ProofOutcome>(outcome, out var o))
        {
            return null;
        }

        return new ProvedCase(op, type == "-" ? null : type, o, difference == "-" ? null : difference, Number(deviceMs), Number(cpuMs))
        {
            Shape = parts.Length == 8 ? parts[7] : null,
        };
    }

    private const string DefaultHeader = "idrak-default 1";

    // The default's record (DeviceProof.Fastest's head to head): the tie it decided (each tied device as a record names it,
    // with its score as read), the device that won and the times; one file beside the proofs, replaced by the next tie.
    private static string? DefaultFile() => Folder() is { } folder ? Path.Combine(folder, "default.txt") : null;

    // The head to head the default's record holds for tie `tied` (its line as Fastest writes it), or null where it holds
    // another tie, or none.
    internal static (string Won, string Times)? Decided(string tied)
    {
        try
        {
            if (DefaultFile() is not { } path || !System.IO.File.Exists(path))
            {
                return null;
            }

            var lines = System.IO.File.ReadAllLines(path);
            return lines is [DefaultHeader, var line, var won, var times, ..] && line == "tied: " + Line(tied) && won.StartsWith("won: ", StringComparison.Ordinal)
                   && times.StartsWith("times: ", StringComparison.Ordinal)
                ? (won["won: ".Length..], times["times: ".Length..])
                : null;
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    // Records the head to head of tie `tied`: the device that won and the times.
    internal static void Decide(string tied, string won, string times)
    {
        try
        {
            if (DefaultFile() is not { } path)
            {
                return;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var held = TuningFiles.Lock(path);
            string temporary = path + "." + Environment.ProcessId.ToString(CultureInfo.InvariantCulture) + ".tmp";
            System.IO.File.WriteAllText(temporary, $"{DefaultHeader}\ntied: {Line(tied)}\nwon: {Line(won)}\ntimes: {Line(times)}\n");
            System.IO.File.Move(temporary, path, overwrite: true);
        }
        catch (IOException)
        {
            // a cache that cannot be written: the next start re-times the tie
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    // The record of this build of the device (Identity) at `depth`, or null; read behind another build's, it is moved first
    // (used now), so a save leaves out the least recently used.
    internal static ProofReport? Load(Device device, Backend backend, ProofDepth depth)
    {
        try
        {
            if (File(device, depth) is not { } path || !System.IO.File.Exists(path))
            {
                return null;
            }

            var (who, driver, kernels) = Identity(device, backend);
            var lines = System.IO.File.ReadAllLines(path);
            var records = Records(lines);
            int at = records.FindIndex(r => Names(lines, r, who, driver, kernels, depth));
            if (at < 0)
            {
                return null;
            }

            var (start, end) = records[at];
            string? refused = lines[start + 5].StartsWith("refused: ", StringComparison.Ordinal) ? lines[start + 5]["refused: ".Length..] : null;
            var cases = new List<ProvedCase>();
            var paths = new List<string>();
            for (int i = start + (refused is null ? 5 : 6); i < end; i++)
            {
                if (lines[i].Length == 0)
                {
                    continue;
                }

                var parts = lines[i].Split('\t');
                if (parts is ["path", { } kernelPath])
                {
                    paths.Add(kernelPath);
                    continue;
                }

                if (parts is ["ms", _])
                {
                    continue;
                }

                if (Case(parts) is not { } proved)
                {
                    return null;
                }

                cases.Add(proved);
            }

            if (at > 0)
            {
                Rewrite(path, (who, driver, kernels), depth, null);
            }

            return new ProofReport(device.ToString(), depth, cases, [], refused, Recorded: true, 0) { Paths = paths };
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static double? Number(string text) =>
        text != "-" && double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) ? value : null;

    internal static void Save(Device device, Backend backend, ProofReport report)
    {
        try
        {
            if (File(device, report.Depth) is not { } path)
            {
                return;
            }

            var (who, driver, kernels) = Identity(device, backend);
            var text = new StringBuilder();
            text.Append(Header).Append('\n').Append("device: ").Append(who).Append('\n').Append("driver: ").Append(driver).Append('\n')
                .Append("kernels: ").Append(kernels).Append('\n').Append("depth: ").Append(report.Depth).Append('\n');
            if (report.DeviceRefused is { } refused)
            {
                text.Append("refused: ").Append(Line(refused)).Append('\n');
            }

            foreach (var c in report.Cases)
            {
                text.Append(CultureInfo.InvariantCulture, $"case\t{c.Operation}\t{c.Type ?? "-"}\t{c.Outcome}\t{Ms(c.DeviceMs)}\t{Ms(c.CpuMs)}\t{(c.Difference is { } d ? Line(d) : "-")}")
                    .Append(c.Shape is { } shape ? "\t" + Line(shape) : "").Append('\n');
            }

            foreach (var kernelPath in report.Paths)
            {
                text.Append("path\t").Append(Line(kernelPath)).Append('\n');
            }

            text.Append("ms\t").Append(report.Milliseconds.ToString("R", CultureInfo.InvariantCulture)).Append('\n');

            Rewrite(path, (who, driver, kernels), report.Depth, text.ToString());
        }
        catch (IOException)
        {
            // a cache that cannot be written: the next start proves the device again
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    // The file with this build's record first (`ours`, or the one it holds where null), the other builds' after it in
    // their order, at most ComputeResources.TuningBuildsKept in all: read and written under the file's lock across
    // processes, moved into place (a reader never sees half a file).
    private static void Rewrite(string path, (string Device, string Driver, string Kernels) identity, ProofDepth depth, string? ours)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using var held = TuningFiles.Lock(path);
        var lines = System.IO.File.Exists(path) ? System.IO.File.ReadAllLines(path) : [];
        var records = Records(lines);
        int at = records.FindIndex(r => Names(lines, r, identity.Device, identity.Driver, identity.Kernels, depth));
        var text = new StringBuilder();
        if (ours is not null)
        {
            text.Append(ours);
        }
        else if (at >= 0)
        {
            AppendRecord(text, lines, records[at]);
        }
        else
        {
            return;
        }

        int room = ComputeResources.TuningBuildsKept - 1;
        for (int i = 0; i < records.Count && room > 0; i++)
        {
            if (i != at)
            {
                AppendRecord(text, lines, records[i]);
                room--;
            }
        }

        string temporary = path + "." + Environment.ProcessId.ToString(CultureInfo.InvariantCulture) + ".tmp";
        System.IO.File.WriteAllText(temporary, text.ToString());
        System.IO.File.Move(temporary, path, overwrite: true);
    }

    private static string Ms(double? ms) => ms is { } value ? value.ToString("R", CultureInfo.InvariantCulture) : "-";

    // A text on one line of a record, with no tab.
    private static string Line(string text) => text.Replace('\t', ' ').Replace('\r', ' ').Replace('\n', ' ');
}

// The cases: one operation each, run on the device and the CPU on the same seeded inputs. Shapes: the open proof's (at
// most 4K values an operand), then the full proof's odd ones.
// `absent`: why the case has nothing to run on a device for a type (its line's text, the outcome OnHost), or null.
// `clocked`: a model step's case (ModelStep), timed at either depth, each side its own way (Faster.Own: the device by its
// own clock, the CPU by settled host rounds), its shape kept with its times.
internal sealed class ProofCase(string operation, Operation? op, bool basic, bool typed, bool timedOpen, Func<ProofTrial, IElementType?, int, ProofSetup?> setup,
    Func<Backend, IElementType?, string?>? absent = null, bool clocked = false) : IProofCase
{
    public string Operation { get; } = operation;

    public bool Typed { get; } = typed;

    // Whether it is a model step's case, timed each side its own way.
    internal bool Clocked { get; } = clocked;

    // The operation a difference refuses (null: Copy, which only refuses the device).
    internal Operation? Op { get; } = op;

    // Whether a difference refuses the whole device (the copies and the float32 product).
    internal bool Basic { get; } = basic;

    public ProvedCase Run(Backend device, IElementType? type, int seed, ProofDepth depth) => Run(device, type, seed, depth, null);

    // The run, `types` the stored types the running proof goes through (a case of two types takes each type's partner among
    // them), or null outside a proof.
    internal ProvedCase Run(Backend device, IElementType? type, int seed, ProofDepth depth, IReadOnlyList<IElementType>? types)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (Op is { } op && device.Refused(op.Index))
        {
            return new ProvedCase(Operation, type?.Name, ProofOutcome.Refused, null, null, null);
        }

        if (Op is { } own && own.Fallback == KernelSource.Host && !device.OwnKernels.Contains(own)
            || (ReferenceEquals(Op, Ops.StoredMatMul) || ReferenceEquals(Op, Ops.Gather)) && type is not null && !device.Reads(type.Description))
        {
            return new ProvedCase(Operation, type?.Name, ProofOutcome.OnHost, null, null, null);
        }

        if (absent?.Invoke(device, type) is { } why)
        {
            return new ProvedCase(Operation, type?.Name, ProofOutcome.OnHost, why, null, null);
        }

        string? difference = null, timedShape = null;
        double? deviceMs = null, cpuMs = null;
        int shapes = depth == ProofDepth.Open ? 1 : int.MaxValue;
        for (int shape = 0; shape < shapes && difference is null; shape++)
        {
            using var trial = new ProofTrial(device, seed + shape * 7919, types);
            if (setup(trial, type, shape) is not { } made)
            {
                break;
            }

            made.Run(true);
            made.Run(false);
            device.Synchronize();
            foreach (var (output, count, tolerance, label) in made.Outputs)
            {
                if (trial.Compare(output, count, tolerance) is { } differs)
                {
                    difference = $"{made.Shape}{(label is null ? "" : " " + label)}: {differs}";
                    break;
                }
            }

            if (difference is null && made.Check?.Invoke() is { } failed)
            {
                difference = $"{made.Shape}: {failed}";
            }

            if (difference is null && (depth == ProofDepth.Full || timedOpen || Clocked) && shape == 0)
            {
                (double d, double c) = Clocked ? (Faster.Own(device, () => made.Run(true)), Faster.Own(CpuBackend.Instance, () => made.Run(false)))
                    : Faster.Time(() => made.Run(true), () => made.Run(false), device.Synchronize);
                (deviceMs, cpuMs, timedShape) = (d, c, Clocked ? made.Shape : null);
            }
        }

        return new ProvedCase(Operation, type?.Name, difference is null ? ProofOutcome.Agrees : ProofOutcome.Differs, difference, deviceMs, cpuMs) { Shape = timedShape };
    }
}

// What a case's shape runs: the operation on one side (true: the device), the outputs compared (a null tolerance: bit
// for bit; a negative one: a product's, |tolerance| of the CPU output's root mean square, at least 1, so a sum's error is
// weighed against the size of its terms rather than of its result), and a check of its own run after them (the stored
// words' type and bytes).
internal sealed record ProofSetup(string Shape, Action<bool> Run, (ProofPair Output, int Count, float? Tolerance, string? Label)[] Outputs, Func<string?>? Check = null);

// A storage on the device and its twin on the CPU.
internal readonly record struct ProofPair(Storage Device, Storage Cpu)
{
    public Storage On(bool device) => device ? Device : Cpu;
}

// One shape's storages and inputs: the same seeded values on both sides; every storage released at the end.
internal sealed class ProofTrial(Backend device, int seed, IReadOnlyList<IElementType>? types = null) : IDisposable
{
    private readonly List<Storage> _made = [];

    public Backend Device { get; } = device;

    // The stored types the running proof goes through (DeviceProof.Prove's), or null outside a proof.
    public IReadOnlyList<IElementType>? Types { get; } = types;

    public Backend Cpu => CpuBackend.Instance;

    public Random Random { get; } = new(seed);

    public Backend On(bool device) => device ? Device : Cpu;

    public ProofPair Floats(int n, float low = -1f, float high = 1f)
    {
        var values = new float[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = low + (float)Random.NextDouble() * (high - low);
        }

        return Uploaded(values);
    }

    // Random 32-bit words (NaN patterns among them): what a copy must keep bit for bit.
    public ProofPair Words(int n)
    {
        var words = new int[n];
        for (int i = 0; i < n; i++)
        {
            words[i] = Random.Next(int.MinValue, int.MaxValue) ^ (Random.Next(2) << 31);
        }

        return Uploaded(MemoryMarshal.Cast<int, float>(words));
    }

    // Given values, the same on both sides.
    public ProofPair Values(ReadOnlySpan<float> values) => Uploaded(values);

    public ProofPair Zeros(int n) => new(Keep(Device.Allocate(n, zeroed: true)), Keep(Cpu.Allocate(n, zeroed: true)));

    // n int32 indices in [0, bound).
    public ProofPair Indices(int n, int bound)
    {
        var ids = new int[n];
        for (int i = 0; i < n; i++)
        {
            ids[i] = Random.Next(bound);
        }

        var pair = new ProofPair(Keep(Device.Allocate(I32.Type, n, zeroed: false)), Keep(Cpu.Allocate(I32.Type, n, zeroed: false)));
        Device.Upload(MemoryMarshal.Cast<int, float>(ids), pair.Device);
        Cpu.Upload(MemoryMarshal.Cast<int, float>(ids), pair.Cpu);
        return pair;
    }

    // count values of type stored (written from seeded values where the type writes them, else seeded bytes), as words.
    public int[] StoredWords(IElementType type, int count)
    {
        long bytes = type.ByteCount(count);
        var stored = new byte[(bytes + 3) / 4 * 4];
        if (type.Unwritable is null)
        {
            var values = new float[count];
            for (int i = 0; i < count; i++)
            {
                values[i] = (float)(Random.NextDouble() * 2 - 1);
            }

            type.Write(values, stored.AsSpan(0, (int)bytes));
        }
        else
        {
            Random.NextBytes(stored.AsSpan(0, (int)bytes));
        }

        return MemoryMarshal.Cast<byte, int>(stored).ToArray();
    }

    // A typed storage on both sides holding words.
    public ProofPair Stored(IElementType type, int count, int[] words)
    {
        var pair = new ProofPair(Keep(Device.Allocate(type, count, zeroed: false)), Keep(Cpu.Allocate(type, count, zeroed: false)));
        Device.Upload(MemoryMarshal.Cast<int, float>(words.AsSpan()), pair.Device);
        Cpu.Upload(MemoryMarshal.Cast<int, float>(words.AsSpan()), pair.Cpu);
        return pair;
    }

    public Storage Keep(Storage storage)
    {
        _made.Add(storage);
        return storage;
    }

    private ProofPair Uploaded(ReadOnlySpan<float> values)
    {
        var pair = new ProofPair(Keep(Device.Allocate(values.Length, zeroed: false)), Keep(Cpu.Allocate(values.Length, zeroed: false)));
        Device.Upload(values, pair.Device);
        Cpu.Upload(values, pair.Cpu);
        return pair;
    }

    // The first count values of the device's output against the CPU's: within tolerance, or (null) word for word.
    public string? Compare(ProofPair output, int count, float? tolerance)
    {
        var device = new float[count];
        var cpu = new float[count];
        output.Device.Backend.Download(output.Device, device);
        output.Cpu.Backend.Download(output.Cpu, cpu);
        return tolerance switch
        {
            null => Words(cpu, device),
            < 0 => OfRms(cpu, device, -tolerance.Value),
            { } within => Comparisons.Difference(cpu, device, within),
        };
    }

    // A product's outputs: each within tolerance · max(1, rms(expected), |expected|); else the first that is not.
    public static string? OfRms(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tolerance)
    {
        double squares = 0;
        foreach (float e in expected)
        {
            squares += (double)e * e;
        }

        float scale = (float)Math.Max(1.0, Math.Sqrt(squares / Math.Max(1, expected.Length)));
        int first = -1, count = 0;
        float largest = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float difference = MathF.Abs(expected[i] - actual[i]);
            if (!(difference <= tolerance * MathF.Max(scale, MathF.Abs(expected[i]))) && !(float.IsNaN(expected[i]) && float.IsNaN(actual[i])))
            {
                first = first < 0 ? i : first;
                count++;
                largest = float.IsNaN(difference) || float.IsNaN(largest) ? float.NaN : MathF.Max(largest, difference);
            }
        }

        return count == 0 ? null
            : string.Create(CultureInfo.InvariantCulture,
                $"element {first} is {actual[first]:G9}, expected {expected[first]:G9} (tolerance {tolerance:G3} of the outputs' rms {scale:G4}); {count} of {expected.Length} differ, by up to {largest:G9}");
    }

    // Null when the words are equal; else the first that differs and how many do.
    public static string? Words(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        var e = MemoryMarshal.Cast<float, int>(expected);
        var a = MemoryMarshal.Cast<float, int>(actual);
        int first = -1, count = 0;
        for (int i = 0; i < e.Length; i++)
        {
            if (e[i] != a[i])
            {
                first = first < 0 ? i : first;
                count++;
            }
        }

        return count == 0 ? null
            : string.Create(CultureInfo.InvariantCulture, $"word {first} is 0x{a[first]:x8}, expected 0x{e[first]:x8} (bit for bit); {count} of {e.Length} differ");
    }

    public void Dispose()
    {
        foreach (var storage in _made)
        {
            storage.Release();
        }

        _made.Clear();
    }
}

// The cases themselves.
internal static class ProofCases
{
    private const float Exact = 0f;

    // The basic copy: random words (NaN patterns among them) copied inside the device, bit for bit.
    public static readonly ProofCase Copy = new("Copy", null, basic: true, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        int n = shape switch { 0 => 4096, 1 => 4099, 2 => 65537, _ => -1 };
        if (n < 0)
        {
            return null;
        }

        var x = t.Words(n);
        var y = t.Zeros(n);
        return new ProofSetup($"{n}", side => t.On(side).Copy(x.On(side), y.On(side), n), [(y, n, null, null)]);
    });

    // No widening: a stored type's words uploaded, copied inside the device and moved to the CPU keep their words, their
    // type and their bytes.
    public static readonly ProofCase Move = new("Move", null, basic: true, typed: true, timedOpen: false, static (t, type, shape) =>
    {
        type ??= F32.Type;
        int unit = type.Description.UnitValues;
        int count = shape switch { 0 => unit * Math.Max(1, 1024 / unit), 1 => unit * Math.Max(1, 1024 / unit) + Math.Max(1, unit / 2) + 1, _ => -1 };
        if (count < 0)
        {
            return null;
        }

        var words = t.StoredWords(type, count);
        int n = words.Length;
        var uploaded = t.Keep(t.Device.Allocate(type, count, zeroed: false));
        var copied = t.Keep(t.Device.Allocate(type, count, zeroed: true));      // the bytes past the last value (in its word) stay zero, as the source's
        var moved = t.Keep(t.Cpu.Allocate(type, count, zeroed: false));
        var host = t.Keep(t.Cpu.Allocate(type, count, zeroed: false));
        var hostCopied = t.Keep(t.Cpu.Allocate(type, count, zeroed: true));
        return new ProofSetup($"{count} values ({n} words)", side =>
        {
            if (side)
            {
                t.Device.Upload(MemoryMarshal.Cast<int, float>(words.AsSpan()), uploaded);
                t.Device.Copy(uploaded, copied, count);                    // Copy counts values: a typed storage's stored bytes
                t.Device.CopyTo(copied, moved, n);                         // CopyTo counts words: the storage whole
            }
            else
            {
                t.Cpu.Upload(MemoryMarshal.Cast<int, float>(words.AsSpan()), host);   // the CPU's own upload and copy: the reference
                t.Cpu.Copy(host, hostCopied, count);
            }
        }, [(new ProofPair(uploaded, host), n, null, "uploaded"), (new ProofPair(copied, hostCopied), n, null, "copied"), (new ProofPair(moved, hostCopied), n, null, "moved")],
        () =>
        {
            long bytes = (type.ByteCount(count) + 3) / 4 * 4;
            foreach (var (storage, where) in new[] { (uploaded, "on the device"), (copied, "copied"), (moved, "moved to the CPU") })
            {
                if (!ReferenceEquals(storage.Type, type) || storage.ElementCount != count || storage.ByteLength != bytes)
                {
                    return string.Create(CultureInfo.InvariantCulture,
                        $"{where}: {storage.Type.Name}, {storage.ElementCount} values in {storage.ByteLength} bytes; {type.Name}, {count} values in {bytes} bytes expected");
                }
            }

            return null;
        });
    });

    public static readonly ProofCase Fill = new("Fill", Ops.Fill, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        int n = shape switch { 0 => 4096, 1 => 1023, 2 => 65539, _ => -1 };
        if (n < 0)
        {
            return null;
        }

        var y = t.Zeros(n);
        return new ProofSetup($"{n}", side => t.On(side).Fill(y.On(side), n, -0.3713f), [(y, n, null, null)]);
    });

    private static readonly UnaryOp[] s_unary = [UnaryOp.Sigmoid, UnaryOp.Tanh, UnaryOp.Relu, UnaryOp.Square, UnaryOp.Exp, UnaryOp.Gelu, UnaryOp.Silu, UnaryOp.Sqrt];

    public static readonly ProofCase Unary = new("Unary", Ops.Unary, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        int n = shape switch { 0 => 512, 1 => 4099, _ => -1 };
        if (n < 0)
        {
            return null;
        }

        var x = t.Floats(n, -4f, 4f);
        var xs = t.Floats(n, 0f, 8f);
        var outputs = s_unary.Select(_ => t.Zeros(n)).ToArray();
        return new ProofSetup($"{n}", side =>
        {
            for (int i = 0; i < s_unary.Length; i++)
            {
                t.On(side).Unary(s_unary[i], (s_unary[i] == UnaryOp.Sqrt ? xs : x).On(side), outputs[i].On(side), n);
            }
        }, [.. s_unary.Select((op, i) => (outputs[i], n, (float?)1e-5f, (string?)op.ToString()))]);
    });

    private static readonly BinaryOp[] s_binary = [BinaryOp.Add, BinaryOp.Sub, BinaryOp.Mul, BinaryOp.Maximum, BinaryOp.Minimum];

    public static readonly ProofCase Binary = new("Binary", Ops.Binary, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        int n = shape switch { 0 => 1024, 1 => 4099, _ => -1 };
        if (n < 0)
        {
            return null;
        }

        var a = t.Floats(n, -2f, 2f);
        var b = t.Floats(n, -2f, 2f);
        var outputs = s_binary.Select(_ => t.Zeros(n)).ToArray();
        return new ProofSetup($"{n}", side =>
        {
            for (int i = 0; i < s_binary.Length; i++)
            {
                t.On(side).Binary(s_binary[i], a.On(side), b.On(side), outputs[i].On(side), n);
            }
        }, [.. s_binary.Select((op, i) => (outputs[i], n, (float?)1e-6f, (string?)op.ToString()))]);
    });

    public static readonly ProofCase Affine = new("Affine", Ops.Affine, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        int n = shape switch { 0 => 4096, 1 => 4099, _ => -1 };
        if (n < 0)
        {
            return null;
        }

        var x = t.Floats(n, -2f, 2f);
        var y = t.Zeros(n);
        return new ProofSetup($"{n}", side => t.On(side).Affine(x.On(side), y.On(side), n, 1.7f, -0.3f), [(y, n, 1e-6f, null)]);
    });

    public static readonly ProofCase SumRows = new("SumRows", Ops.SumRows, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        var (rows, cols) = shape switch { 0 => (64, 64), 1 => (7, 1031), 2 => (513, 3), _ => (-1, -1) };
        if (rows < 0)
        {
            return null;
        }

        var x = t.Floats(rows * cols);
        var y = t.Zeros(cols);
        return new ProofSetup($"{rows}x{cols}", side => t.On(side).SumRows(x.On(side), y.On(side), rows, cols), [(y, cols, 1e-4f, null)]);
    });

    public static readonly ProofCase Softmax = new("Softmax", Ops.Softmax, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        var (rows, cols) = shape switch { 0 => (32, 64), 1 => (7, 1031), 2 => (3, 4097), _ => (-1, -1) };
        if (rows < 0)
        {
            return null;
        }

        var x = t.Floats(rows * cols, -8f, 8f);
        var y = t.Zeros(rows * cols);
        var log = t.Zeros(rows * cols);
        return new ProofSetup($"{rows}x{cols}", side =>
        {
            t.On(side).Softmax(x.On(side), y.On(side), rows, cols, log: false);
            t.On(side).Softmax(x.On(side), log.On(side), rows, cols, log: true);
        }, [(y, rows * cols, 1e-5f, "softmax"), (log, rows * cols, 1e-5f, "log")]);
    });

    public static readonly ProofCase RmsNorm = new("RmsNorm", Ops.RmsNorm, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        var (rows, cols) = shape switch { 0 => (32, 64), 1 => (7, 1031), _ => (-1, -1) };
        if (rows < 0)
        {
            return null;
        }

        var x = t.Floats(rows * cols, -3f, 3f);
        var y = t.Zeros(rows * cols);
        var inv = t.Zeros(rows);
        return new ProofSetup($"{rows}x{cols}", side => t.On(side).RmsNorm(x.On(side), y.On(side), inv.On(side), rows, cols, 1e-6f),
            [(y, rows * cols, 1e-5f, "y"), (inv, rows, 1e-5f, "inv")]);
    });

    // A permute of a [5, 7, 9] tensor's values (and, at the full depth, a rank-4 one, added into y), bit for bit.
    public static readonly ProofCase Permute = new("Permute", Ops.Permute, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        (int[] dims, int[] strides, bool accumulate) = shape switch
        {
            0 => (new[] { 9, 5, 7 }, new[] { 1, 63, 9 }, false),                                // [5, 7, 9] permuted (2, 0, 1)
            1 => (new[] { 13, 3, 11, 7 }, new[] { 1, 1001, 13, 143 }, true),                    // [3, 7, 11, 13] permuted (3, 0, 2, 1), added
            _ => (Array.Empty<int>(), Array.Empty<int>(), false),
        };
        if (dims.Length == 0)
        {
            return null;
        }

        int n = dims.Aggregate(1, (a, d) => a * d);
        var x = t.Floats(n, -2f, 2f);
        var y = accumulate ? t.Floats(n, -2f, 2f) : t.Zeros(n);
        return new ProofSetup(string.Join("x", dims) + (accumulate ? " added" : ""), side => t.On(side).Permute(x.On(side), y.On(side), dims, strides, accumulate),
            [(y, n, accumulate ? 1e-6f : null, null)]);
    });

    // An embedding lookup: rows of a float32 table by int32 indices, bit for bit.
    public static readonly ProofCase Gather = new("Gather", Ops.Gather, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        var (vocabulary, dim, count) = shape switch { 0 => (64, 64, 48), 1 => (1031, 257, 77), _ => (-1, -1, -1) };
        if (vocabulary < 0)
        {
            return null;
        }

        var table = t.Floats(vocabulary * dim, -2f, 2f);
        var ids = t.Indices(count, vocabulary);
        var y = t.Zeros(count * dim);
        return new ProofSetup($"{count} of {vocabulary}x{dim}", side => t.On(side).Gather(table.On(side), ids.On(side), y.On(side), count, dim, vocabulary),
            [(y, count * dim, null, null)]);
    });

    // A permute (and, at the full depth, a slice with an offset and a broadcast) of random words, bit for bit.
    public static readonly ProofCase StridedCopy = new("StridedCopy", Ops.StridedCopy, basic: false, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        (int[] dims, long[] strides, long offset, int source) = shape switch
        {
            0 => (new[] { 8, 32, 16 }, new long[] { 512, 1, 32 }, 0L, 4096),                     // [8, 16, 32] permuted (0, 2, 1)
            1 => (new[] { 13, 3, 11, 7 }, new long[] { 1, 1001, 13, 143 }, 0L, 3003),            // [3, 7, 11, 13] permuted (3, 0, 2, 1)
            2 => (new[] { 5, 9, 17 }, new long[] { 0, 40, 2 }, 3L, 400),                          // a broadcast, a strided slice past an offset
            _ => (Array.Empty<int>(), Array.Empty<long>(), -1L, 0),
        };
        if (offset < 0)
        {
            return null;
        }

        int n = dims.Aggregate(1, (a, d) => a * d);
        var x = t.Words(source);
        var y = t.Zeros(n);
        return new ProofSetup(string.Join("x", dims), side => t.On(side).StridedCopy(x.On(side), offset, dims, strides, y.On(side)), [(y, n, null, null)]);
    });

    // The float32 product (both layouts at the full depth, and an accumulating one). Timed at the full depth only: the
    // default device is chosen by a model step's work (DecodeStep, PromptStep), not by this small product, whose time is
    // its launch's.
    public static readonly ProofCase MatMul = new("BatchedMatMul", Ops.BatchedMatMul, basic: true, typed: false, timedOpen: false, static (t, _, shape) =>
    {
        var (m, n, k, transA, transB, beta) = shape switch
        {
            0 => (64, 64, 64, false, false, 0f),
            1 => (7, 131, 97, false, true, 0f),
            2 => (33, 65, 129, true, false, 0.5f),
            _ => (-1, -1, -1, false, false, 0f),
        };
        if (m < 0)
        {
            return null;
        }

        var a = t.Floats(m * k);
        var b = t.Floats(k * n);
        var c = t.Floats(m * n);
        return new ProofSetup($"{m}x{n}x{k}{(transA ? " transA" : "")}{(transB ? " transB" : "")}{(beta != 0 ? " beta" : "")}",
            side => t.On(side).MatMul(a.On(side), b.On(side), c.On(side), m, n, k, transA, transB, beta), [(c, m * n, -1e-4f, null)]);
    });

    // The device's own stored product of a type: y = x · Wᵀ, W stored as the type (the same words on both sides), within
    // 4 % of the outputs' rms: a lane that rounds x to 8-bit integers for an integer dot product (as integer codes are
    // read) is off by about 1 % of it, a misread block by far more.
    // The stored product against float64 products of the CPU's decoded weights (the description's reading in float64) and
    // x, x's row 1 with outliers (every 70th column times 1000) and row 2 tiny (times 1e-6): each output's error over the
    // sum of its terms' magnitudes, for the measured choice and each way the device has (Backend.StoredProductWays). A way
    // agrees where every output is within 1e-5 of that from the product of x as one of
    // the documented paths takes it: as it is (float32), rounded to int8 a block of 32 as the integer lanes round it,
    // rounded to bfloat16, or to float16 in its row's power-of-two scale (the tensor-core lanes'). A misread block,
    // minimum or sub-scale lies past all four where it hides inside StoredMatMul's 4 % of the rms; a path rounding x
    // otherwise is not one of these and differs. Outputs whose terms pass 1e30 (stored bits read as huge values) are not
    // weighed.
    public static readonly ProofCase StoredReference = new("StoredReference", Ops.StoredMatMul, basic: false, typed: true, timedOpen: false, static (t, type, shape) =>
    {
        type ??= F32.Type;
        int unit = type.Description.UnitValues;
        int k = (int)(Math.Max(1024, unit) / unit * (long)unit);
        var (m, n) = shape switch { 0 => (4, 37), 1 => (67, 131), _ => (-1, -1) };
        if (m < 0)
        {
            return null;
        }

        var xs = new float[m * k];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = (float)(t.Random.NextDouble() * 2 - 1);
            int row = i / k;
            xs[i] *= row == 1 && i % k % 70 == 7 ? 1000f : row == 2 ? 1e-6f : 1f;
        }

        var x = t.Values(xs);
        var words = t.StoredWords(type, n * k);
        var weight = t.Stored(type, n * k, words);
        var y = t.Zeros(m * n);
        return new ProofSetup($"{m}x{n}x{k}", side => t.On(side).StoredMatMul(x.On(side), weight.On(side), y.On(side), m, n, k), [],
            () => AgainstFloat64(t.Device, type, xs, words, x, weight, y, m, n, k));
    });

    // The device's stored products against float64 products (StoredReference): the measured choice's (y as the case's run
    // left it), then each way the device has (Backend.StoredProductWays); null where every one agrees, else the first that
    // does not and what it is off by.
    private static string? AgainstFloat64(Backend device, IElementType type, float[] xs, int[] words, ProofPair x, ProofPair weight, ProofPair y, int m, int n, int k)
    {
        var w = new double[(long)n * k];
        type.Read(MemoryMarshal.AsBytes(words.AsSpan())[..(int)type.ByteCount((long)n * k)], w);

        // x as each documented path takes it: as it is; rounded to int8 a block of 32 as the integer lanes round it (scale
        // max / 127, round(x · 127 / max) clamped to ±127); rounded to bfloat16; each row scaled by the power of two that
        // brings its largest magnitude into [2^14, 2^15), rounded to float16 and scaled back (the float16 tensor cores').
        string[] names = ["x in float32", "x rounded to int8 a block of 32", "x rounded to bfloat16", "x rounded to float16 in its row's scale"];
        var ways = new double[names.Length][];
        for (int v = 0; v < ways.Length; v++)
        {
            ways[v] = new double[xs.Length];
        }

        for (int r = 0; r < m; r++)
        {
            float rowMost = 0f;
            for (int b = 0; b < k; b += 32)
            {
                int end = Math.Min(k, b + 32);
                float most = 0f;
                for (int j = b; j < end; j++)
                {
                    most = MathF.Max(most, MathF.Abs(xs[r * k + j]));
                }

                rowMost = MathF.Max(rowMost, most);
                float scale = most / 127f, inverse = most == 0f ? 0f : 127f / most;
                for (int j = b; j < end; j++)
                {
                    float value = xs[r * k + j];
                    ways[0][r * k + j] = value;
                    ways[1][r * k + j] = Math.Clamp(MathF.Round(value * inverse, MidpointRounding.ToEven), -127f, 127f) * (double)scale;
                    uint bits = BitConverter.SingleToUInt32Bits(value);
                    ways[2][r * k + j] = BitConverter.UInt32BitsToSingle((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
                }
            }

            int exponent = (int)((BitConverter.SingleToUInt32Bits(rowMost) >> 23) & 0xFF);
            float rowScale = exponent is 0 or 255 ? 1f : BitConverter.UInt32BitsToSingle((uint)Math.Clamp(268 - Math.Max(exponent, 1), 1, 254) << 23);
            for (int j = 0; j < k; j++)
            {
                ways[3][r * k + j] = (double)(float)(Half)(xs[r * k + j] * rowScale) / rowScale;
            }
        }

        // Each output's float64 product and its terms' magnitude, for each way x is taken (NaN: not weighed, its terms past 1e30).
        var sums = new double[ways.Length][];
        var magnitudes = new double[ways.Length][];
        for (int v = 0; v < ways.Length; v++)
        {
            (sums[v], magnitudes[v]) = (new double[m * n], new double[m * n]);
            for (int r = 0; r < m; r++)
            {
                for (int c = 0; c < n; c++)
                {
                    double sum = 0, magnitude = 0;
                    for (int j = 0; j < k; j++)
                    {
                        double term = ways[v][r * k + j] * w[(long)c * k + j];
                        sum += term;
                        magnitude += Math.Abs(term);
                    }

                    bool weighed = double.IsFinite(magnitude) && magnitude <= 1e30;
                    (sums[v][r * n + c], magnitudes[v][r * n + c]) = (weighed ? sum : double.NaN, Math.Max(magnitude, double.Epsilon));
                }
            }
        }

        var got = new float[m * n];
        string? Judge(string what, XRounding? declared)
        {
            y.Device.Backend.Download(y.Device, got);
            if (declared is { } rounding)
            {
                return JudgeDeclared(what, rounding);
            }

            var worst = new double[ways.Length];
            for (int v = 0; v < ways.Length; v++)
            {
                for (int i = 0; i < got.Length; i++)
                {
                    if (!double.IsNaN(sums[v][i]))
                    {
                        worst[v] = Math.Max(worst[v], float.IsFinite(got[i]) ? Math.Abs(got[i] - sums[v][i]) / magnitudes[v][i] : double.PositiveInfinity);
                    }
                }

                if (worst[v] <= 1e-5)
                {
                    return null;
                }
            }

            return what + ", against float64 products of the decoded weights, up to (of the terms' magnitudes): "
                   + string.Join(", ", worst.Select((e, v) => string.Create(CultureInfo.InvariantCulture, $"{e:E2} with {names[v]}")));
        }

        // A way that says how it takes x (Backend.StoredProductRounding): within float32 arithmetic of the float64 product of
        // x as it says (each output within 1e-5 of its terms' magnitude), its rounding within the type's gate for its form as
        // derived (ProductPrecision.XError) and as measured: each row's relative RMS error against the float64 product of x
        // as it is at most the gate (its share the form's in use: ProductPrecision.ShareOf).
        string? JudgeDeclared(string what, XRounding rounding)
        {
            double gate = ProductPrecision.Gate(type.Description, rounding.Form);
            if (!ProductPrecision.Passes(type.Description, rounding))
            {
                return string.Create(CultureInfo.InvariantCulture,
                    $"{what} takes {rounding}, whose error {ProductPrecision.XError(rounding):E2} exceeds the type's gate {gate:E2} (precision share {ProductPrecision.ShareOf(type.Description, rounding.Form):G4})");
            }

            var taken = Rounded(xs, m, k, rounding);
            double agree = 0, error = 0;
            for (int r = 0; r < m; r++)
            {
                double err2 = 0, exact2 = 0;
                for (int c = 0; c < n; c++)
                {
                    int i = r * n + c;
                    if (double.IsNaN(sums[0][i]))
                    {
                        continue;
                    }

                    double sum = 0, magnitude = 0;
                    for (int j = 0; j < k; j++)
                    {
                        double term = taken[r * k + j] * w[(long)c * k + j];
                        sum += term;
                        magnitude += Math.Abs(term);
                    }

                    agree = Math.Max(agree, float.IsFinite(got[i]) ? Math.Abs(got[i] - sum) / Math.Max(magnitude, double.Epsilon) : double.PositiveInfinity);
                    err2 += (got[i] - sums[0][i]) * (got[i] - sums[0][i]);
                    exact2 += sums[0][i] * sums[0][i];
                }

                error = Math.Max(error, exact2 > 0 ? Math.Sqrt(err2 / exact2) : 0);
            }

            return agree <= 1e-5 && error <= gate ? null : string.Create(CultureInfo.InvariantCulture,
                $"{what} ({rounding}): {agree:E2} of the terms' magnitudes off the float64 product of x so taken, a row's relative error {error:E2} against x as it is (the type's gate {gate:E2})");
        }

        if (Judge("the measured choice", device.StoredProductRounding(-1, type.Description, m, n, k)) is { } chosen)
        {
            return chosen;
        }

        int count = device.StoredProductWays(type.Description, m, k);
        for (int way = 0; way < count; way++)
        {
            if (device.StoredProductWay(way, x.Device, weight.Device, y.Device, m, n, k) is { } name
                && Judge(name, device.StoredProductRounding(way, type.Description, m, n, k)) is { } off)
            {
                return off;
            }
        }

        return null;
    }

    // x as `rounding` takes it, each row of k values (ProductPrecision's forms, as the kernels compute them in float32):
    // int8 digits a block of 32 (scale = largest / 127, q = x · (127 / largest), each digit rint of the rest, within ±127, the
    // rest times 254); float16 terms in each row's power-of-two scale (the one bringing its largest into [2^14, 2^15));
    // bfloat16 terms (each the rest rounded to nearest even); E2M1 digits a block of 16 under the row's power of two
    // (RoundedE2M1Blocks16).
    private static double[] Rounded(float[] xs, int m, int k, XRounding rounding)
    {
        var taken = new double[xs.Length];
        for (int r = 0; r < m; r++)
        {
            var row = xs.AsSpan(r * k, k);
            switch (rounding.Form)
            {
                case XForm.Exact:
                    for (int j = 0; j < k; j++)
                    {
                        taken[r * k + j] = row[j];
                    }

                    break;
                case XForm.Int8Blocks:
                    for (int b = 0; b < k; b += 32)
                    {
                        int end = Math.Min(k, b + 32);
                        float most = 0f;
                        for (int j = b; j < end; j++)
                        {
                            most = MathF.Max(most, MathF.Abs(row[j]));
                        }

                        float scale = most / 127f, inverse = most == 0f ? 0f : 127f / most;
                        for (int j = b; j < end; j++)
                        {
                            float rest = row[j] * inverse;
                            double value = 0, place = 1;
                            for (int d = 0; d < rounding.Terms; d++)
                            {
                                float digit = Math.Clamp(MathF.Round(rest, MidpointRounding.ToEven), -127f, 127f);
                                value += digit * place;
                                rest = (rest - digit) * 254f;
                                place /= 254;
                            }

                            taken[r * k + j] = value * scale;
                        }
                    }

                    break;
                case XForm.Float16:
                {
                    float rowMost = 0f;
                    foreach (float v in row)
                    {
                        rowMost = MathF.Max(rowMost, MathF.Abs(v));
                    }

                    int exponent = (int)((BitConverter.SingleToUInt32Bits(rowMost) >> 23) & 0xFF);
                    float rowScale = exponent is 0 or 255 ? 1f : BitConverter.UInt32BitsToSingle((uint)Math.Clamp(268 - Math.Max(exponent, 1), 1, 254) << 23);
                    for (int j = 0; j < k; j++)
                    {
                        float rest = row[j] * rowScale;
                        double value = 0;
                        for (int d = 0; d < rounding.Terms; d++)
                        {
                            float term = (float)(Half)rest;
                            value += term;
                            rest -= term;
                        }

                        taken[r * k + j] = value / rowScale;
                    }

                    break;
                }

                case XForm.BFloat16:
                    for (int j = 0; j < k; j++)
                    {
                        float rest = row[j];
                        double value = 0;
                        for (int d = 0; d < rounding.Terms; d++)
                        {
                            uint bits = BitConverter.SingleToUInt32Bits(rest);
                            float term = BitConverter.UInt32BitsToSingle((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
                            value += term;
                            rest -= term;
                        }

                        taken[r * k + j] = value;
                    }

                    break;
                case XForm.E2M1Blocks16:
                    RoundedE2M1Blocks16(row, rounding.Terms, taken.AsSpan(r * k, k));
                    break;
                default:
                    throw new NotSupportedException($"The proof has no emulation of {rounding}.");
            }
        }

        return taken;
    }

    // x as E2M1 digits a block of 16 values (XForm.E2M1Blocks16), as the block-scaled float4 kernels compute them in
    // float32 (E2M1Blocks16Row): each value the sum of its digits' numbers times their groups' s.
    private static void RoundedE2M1Blocks16(ReadOnlySpan<float> row, int terms, Span<double> taken)
    {
        int k = row.Length, groups = k / 16, whole = k / 32 * 32;
        var numbers = new float[terms * k];
        var scales = new float[terms * groups];
        float g = E2M1Blocks16Row(row, terms, numbers, scales);
        for (int j = 0; j < k; j++)
        {
            taken[j] = 0;
            if (j >= whole)
            {
                continue;                                                  // (past the whole blocks of 32: none taken)
            }

            for (int d = 0; d < terms; d++)
            {
                float scale = scales[d * groups + E2M1Group(j)] * g, part = numbers[d * k + j] * scale;
                taken[j] += part;
            }
        }
    }

    // The group of 16 value j of a row is in (XForm.E2M1Blocks16): 2b + h of its block b of 32, h 0 for the block's values
    // 0 .. 7 and 16 .. 23, 1 for the rest.
    private static int E2M1Group(int j) => 2 * (j / 32) + (j % 16 >= 8 ? 1 : 0);

    // One row's E2M1 digits a block of 16 values (XForm.E2M1Blocks16), as the block-scaled float4 kernels compute them in
    // float32: the row's power of two G = 2^p (returned), p the least with G · 6 · 448 at or above its largest magnitude M
    // (from M's bits: its exponent less 138, plus 1 where its fraction passes 0.3125; at least −126; 0 for a row of zeros);
    // each block of 32 values two groups (values 0 .. 7 with 16 .. 23, and 8 .. 15 with 24 .. 31); each digit of a group:
    // the UE4M3 v at or above (its rest's largest magnitude / 6) · 2^-p (rounded up to 3 fraction bits, a subnormal's to
    // 2^-9 steps, at most 448; into `scales` [terms, k / 16] at E2M1Group), s = v · G, each value's code the rest times
    // 1 / s (rounded to float32) rounded to E2M1 (to nearest, ties to even, saturated at 6; 0 where s is 0; its number into
    // `numbers` [terms, k]), the rest less the code's number · s.
    private static float E2M1Blocks16Row(ReadOnlySpan<float> row, int terms, Span<float> numbers, Span<float> scales)
    {
        float most = 0f;
        foreach (float v in row)
        {
            most = MathF.Max(most, MathF.Abs(v));
        }

        uint bits = BitConverter.SingleToUInt32Bits(most);
        int p = bits == 0 ? 0 : Math.Max((int)(bits >> 23) - 138 + ((bits & 0x7FFFFFu) > 0x280000u ? 1 : 0), -126);
        float g = BitConverter.UInt32BitsToSingle((uint)(p + 127) << 23), inverse = BitConverter.UInt32BitsToSingle((uint)(127 - p) << 23);
        int k = row.Length, groups = k / 16;
        Span<float> rest = stackalloc float[16];
        Span<int> at = stackalloc int[16];
        for (int b = 0; b + 32 <= k; b += 32)
        {
            for (int group = 0; group < 2; group++)
            {
                for (int i = 0; i < 8; i++)
                {
                    (at[i], at[8 + i]) = (b + 8 * group + i, b + 16 + 8 * group + i);
                }

                for (int i = 0; i < 16; i++)
                {
                    rest[i] = row[at[i]];
                }

                for (int d = 0; d < terms; d++)
                {
                    float largest = 0f;
                    foreach (float v in rest)
                    {
                        largest = MathF.Max(largest, MathF.Abs(v));
                    }

                    float t = largest / 6f * inverse;
                    float v16 = t >= 1f / 64 ? MathF.Min(BitConverter.UInt32BitsToSingle((BitConverter.SingleToUInt32Bits(t) + 0xFFFFFu) & 0xFFF00000u), 448f)
                        : MathF.Ceiling(t * 512f) * (1f / 512);
                    float scale = v16 * g;
                    scales[d * groups + b / 16 + group] = v16;
                    for (int i = 0; i < 16; i++)
                    {
                        float code = scale == 0f ? 0f : E2M1Nearest(rest[i] * (1f / scale)), part = code * scale;
                        numbers[d * k + at[i]] = code;
                        rest[i] -= part;
                    }
                }
            }
        }

        return g;
    }

    // x [rows, cols] as E2M1 digits a block of 16 (E2M1Blocks16Row), as a writer's run records them (XRoundingRun with
    // XForm.E2M1Blocks16): each value's 4-bit code a digit (its sign at 8, then its number's place among 0, 0.5, 1, 1.5, 2,
    // 3, 4 and 6) [digits, rows, cols], each group's v a digit [digits, rows, cols / 16], each row's G [rows].
    private static (sbyte[] Codes, float[] Scales, float[] Sums) E2M1Blocks16OnHost(float[] x, int rows, int cols, int digits)
    {
        int values = rows * cols, groups = cols / 16;
        var codes = new sbyte[digits * values];
        var scales = new float[digits * rows * groups];
        var powers = new float[rows];
        var numbers = new float[digits * cols];
        var rowScales = new float[digits * groups];
        for (int r = 0; r < rows; r++)
        {
            powers[r] = E2M1Blocks16Row(x.AsSpan(r * cols, cols), digits, numbers, rowScales);
            for (int d = 0; d < digits; d++)
            {
                for (int j = 0; j < cols; j++)
                {
                    float number = numbers[d * cols + j];
                    codes[d * values + r * cols + j] = (sbyte)((float.IsNegative(number) ? 8 : 0) + E2M1Magnitude(MathF.Abs(number)));
                }

                rowScales.AsSpan(d * groups, groups).CopyTo(scales.AsSpan((d * rows + r) * groups, groups));
            }
        }

        return (codes, scales, powers);
    }

    // E2M1's numbers by their 3 magnitude bits.
    private static ReadOnlySpan<float> E2M1Numbers => [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

    // The 3 magnitude bits of `a`, an E2M1 number's magnitude (0, 0.5, 1, 1.5, 2, 3, 4 or 6), from its float32 bits: 0 for
    // zero, 1 for E2M1's subnormal 0.5, else its exponent (float32's plus E2M1's bias of 1) then the first mantissa bit.
    private static int E2M1Magnitude(float a)
    {
        uint bits = BitConverter.SingleToUInt32Bits(a);
        int exponent = (int)(bits >> 23) - 126;
        return bits == 0 ? 0 : exponent <= 0 ? 1 : (exponent << 1) | (int)((bits >> 22) & 1);
    }

    // The E2M1 number nearest y (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives), ties to the even code, past 6 saturated.
    private static float E2M1Nearest(float y)
    {
        float a = MathF.Abs(y);
        float q = a <= 0.25f ? 0f : a < 0.75f ? 0.5f : a <= 1.25f ? 1f : a < 1.75f ? 1.5f : a <= 2.5f ? 2f : a < 3.5f ? 3f : a <= 5f ? 4f : 6f;
        return y < 0 ? -q : q;
    }

    public static readonly ProofCase StoredMatMul = new("StoredMatMul", Ops.StoredMatMul, basic: false, typed: true, timedOpen: false, static (t, type, shape) =>
    {
        type ??= F32.Type;
        int unit = type.Description.UnitValues;
        int k = (int)(Math.Max(256, unit) / unit * (long)unit);
        // (Shape 3 a prompt's rows: the lanes a device keeps for more than a few rows, its tensor cores among them.)
        var (m, n) = shape switch { 0 => (4, 4096 / k), 1 => (1, 37), 2 => (7, 37), 3 => (67, 131), _ => (-1, -1) };
        if (m < 0)
        {
            return null;
        }

        n = Math.Max(1, n);
        var x = t.Floats(m * k);
        var weight = t.Stored(type, n * k, t.StoredWords(type, n * k));
        var y = t.Zeros(m * n);
        return new ProofSetup($"{m}x{n}x{k}", side => t.On(side).StoredMatMul(x.On(side), weight.On(side), y.On(side), m, n, k), [(y, m * n, -4e-2f, null)]);
    });

    // The work a model step runs (ModelStep), which the default device is chosen by: the stored product of each step type at
    // a decoding shape (one row) and at a prompt's rows, on a weight as wide as the device and the machine make it
    // (ModelStep.Width), within StoredMatMul's 4 % of the outputs' rms; timed at either depth, the device by its own clock
    // and the CPU by settled host rounds, the shape kept with the times.
    public static readonly ProofCase DecodeStep = new(ModelStep.Decode, Ops.StoredMatMul, basic: false, typed: true, timedOpen: false,
        static (t, type, shape) => Step(t, type, shape, 1), clocked: true);

    public static readonly ProofCase PromptStep = new(ModelStep.Prompt, Ops.StoredMatMul, basic: false, typed: true, timedOpen: false,
        static (t, type, shape) => Step(t, type, shape, ModelStep.PromptRows), clocked: true);

    // A model step's product of `m` rows (one shape at either depth).
    private static ProofSetup? Step(ProofTrial t, IElementType? type, int shape, int m)
    {
        if (type is null || shape > 0)
        {
            return null;
        }

        var (n, k) = ModelStep.Width(t.Device, type, m);
        var x = t.Floats(m * k);
        var weight = t.Stored(type, n * k, ModelStep.Words(type, (long)n * k, t.Random));
        var y = t.Zeros(m * n);
        return new ProofSetup($"{m}x{n}x{k}", side => t.On(side).StoredMatMul(x.On(side), weight.On(side), y.On(side), m, n, k), [(y, m * n, -4e-2f, null)]);
    }

    // The device's own lookup of a table stored as a type (an embedding stored as its checkpoint keeps it): rows of a
    // stored table by int32 indices, each read through the type, against the CPU's described read (within 1e-6 of the
    // rows' rms: the same numbers, an order of a value's factors aside).
    // The type after `type` in the proof's types (`types`, the trial's: round), of another description: a group of mixed
    // types' second, or null.
    private static IElementType? Partner(IReadOnlyList<IElementType>? types, IElementType type)
    {
        if (types is not { Count: > 1 })
        {
            return null;
        }

        int at = -1;
        for (int i = 0; i < types.Count; i++)
        {
            at = ReferenceEquals(types[i], type) ? i : at;
        }

        for (int step = 1; step < types.Count; step++)
        {
            var other = types[(Math.Max(at, 0) + step) % types.Count];
            if (!Equals(other.Description, type.Description))
            {
                return other;
            }
        }

        return null;
    }

    // A grouped pass over weights of two types (the device's StoredMatMulMany and StoredMatMulGatedPair, the queries, keys
    // and values of a model whose values are stored wider, a gate and an up of two types): each product as its own
    // StoredMatMul computes it, or the pass refused and each run alone, as the CPU does for such a group (a grouped pass is
    // of one description); within 4 % of the outputs' rms as StoredMatMul. A pass reading every weight with its first
    // product's type lies far past it. Shapes: a prompt's rows with the second type last and first, a few rows, and the
    // gate/up pair's act(gate) · up.
    public static readonly ProofCase StoredGroup = new("StoredGroup", Ops.StoredMatMulMany, basic: false, typed: true, timedOpen: false, static (t, type, shape) =>
    {
        if (type is null || Partner(t.Types, type) is not { } partner)
        {
            return null;
        }

        int unit = type.Description.UnitValues / DescribedGcd(type.Description.UnitValues, partner.Description.UnitValues) * partner.Description.UnitValues;
        int k = (int)(Math.Max(1024, unit) / unit * (long)unit);
        // (A prompt's products as wide as a small model's, so the integer lanes over narrow codes take them.)
        (int M, IElementType[] Types, int[] N)? made = shape switch
        {
            0 => (67, [type, type, partner], [1024, 512, 512]),
            1 => (67, [partner, type], [1024, 1024]),
            2 => (4, [type, partner], [37, 19]),
            3 => (4, [type, partner], [1024, 1024]),
            _ => null,
        };
        if (made is not { } group || (long)k * group.N.Max() > 1 << 24)
        {
            return null;
        }

        int m = group.M;
        var x = t.Floats(m * k);
        var weights = new ProofPair[group.Types.Length];
        var outputs = new ProofPair[group.Types.Length];
        for (int j = 0; j < weights.Length; j++)
        {
            weights[j] = t.Stored(group.Types[j], group.N[j] * k, t.StoredWords(group.Types[j], group.N[j] * k));
            outputs[j] = t.Zeros(m * group.N[j]);
        }

        (Storage, Storage, int)[] Products(bool side) => [.. Enumerable.Range(0, weights.Length).Select(j => (weights[j].On(side), outputs[j].On(side), group.N[j]))];
        void Alone(bool side)
        {
            for (int j = 0; j < weights.Length; j++)
            {
                t.On(side).StoredMatMul(x.On(side), weights[j].On(side), outputs[j].On(side), m, group.N[j], k);
            }
        }

        if (shape == 3)
        {
            // act(gate) · up, SiLU: the pair's pass, or (as a pair of two types takes) the products and the activation. The
            // products within StoredMatMul's 4 %; act(gate) · up within a quarter of its rms (a gate near 0 times a large up
            // carries the gate's rounding of x a hundred times over; a gate read with the up's type lies past it).
            int n = group.N[0];
            var hidden = t.Zeros(m * n);
            return new ProofSetup($"{m}x{n}x{k} gate {group.Types[0].Name}, up {group.Types[1].Name}", side =>
            {
                if (!t.On(side).StoredMatMulGatedPair(0, x.On(side), m, k, Products(side), hidden.On(side)))
                {
                    Alone(side);
                    t.On(side).GatedActivation(outputs[0].On(side), outputs[1].On(side), hidden.On(side), m * n, 0);
                }
            }, [(outputs[0], m * n, -4e-2f, "gate"), (outputs[1], m * n, -4e-2f, "up"), (hidden, m * n, -0.25f, "act(gate) · up")]);
        }

        return new ProofSetup($"{m}x{string.Join("+", group.N)}x{k} {string.Join(", ", group.Types.Select(g => g.Name))}", side =>
        {
            if (!t.On(side).StoredMatMulMany(x.On(side), m, k, Products(side)))
            {
                Alone(side);
            }
        }, [.. Enumerable.Range(0, outputs.Length).Select(j => (outputs[j], m * group.N[j], (float?)-4e-2f, (string?)group.Types[j].Name))]);
    });

    private static int DescribedGcd(int a, int b) => b == 0 ? Math.Abs(a) : DescribedGcd(b, a % b);

    public static readonly ProofCase StoredGather = new("StoredGather", Ops.Gather, basic: false, typed: true, timedOpen: false, static (t, type, shape) =>
    {
        type ??= F32.Type;
        int unit = type.Description.UnitValues;
        int dim = (int)(Math.Max(256, unit) / unit * (long)unit);
        var (vocabulary, count) = shape switch { 0 => (37, 9), 1 => (101, 33), _ => (-1, -1) };
        if (vocabulary < 0)
        {
            return null;
        }

        var table = t.Stored(type, vocabulary * dim, t.StoredWords(type, vocabulary * dim));
        var ids = t.Indices(count, vocabulary);
        var y = t.Zeros(count * dim);
        return new ProofSetup($"{count} of {vocabulary}x{dim}", side => t.On(side).Gather(table.On(side), ids.On(side), y.On(side), count, dim, vocabulary),
            [(y, count * dim, -1e-6f, null)]);
    });

    // The kernels that round x for a stored product as they write it (Backend.XRoundingWriters: a norm's, a gated
    // activation's, at the type's digits): each writer's digits, block scales and chunk sums bit for
    // bit against the product's own rounding of the same outputs, and both against the host's rounding of them
    // (RoundedOnHost). A difference refuses the type on the device, as a stored product's does. The device's side is every
    // writer's run (its inputs drawn and uploaded, the writer, the product's own rounding of what it wrote, both read back),
    // the CPU's the host's rounding of the same outputs; the first pair is the one judged, and both sides are timed so, as
    // every case is. A type no kernel of the device rounds x for as it writes it has nothing to run: its line says "no
    // writer on this device" (the outcome OnHost: the product rounds x itself), so the case stays visible.
    public static readonly ProofCase XRounding = new("XRounding", Ops.StoredMatMul, basic: false, typed: true, timedOpen: false, static (t, type, shape) =>
    {
        if (type is null || shape > 0 || t.Device.XRoundingWriters(type.Description) is not (> 0 and var writers))
        {
            return null;
        }

        var device = t.Device;
        var description = type.Description;
        var random = t.Random;
        var runs = new XRoundingRun?[writers];
        var hosts = new (sbyte[] Codes, float[] Scales, float[] Sums)?[writers];
        return new ProofSetup($"{writers} writers", side =>
        {
            for (int writer = 0; writer < writers; writer++)
            {
                if (side)
                {
                    runs[writer] = device.XRoundingWriter(writer, description, random);
                }
                else
                {
                    hosts[writer] = runs[writer] is not { } run ? null : run.Form == XForm.E2M1Blocks16 ? E2M1Blocks16OnHost(run.X, run.Rows, run.Cols, run.Digits)
                        : RoundedOnHost(run.X, run.Rows, run.Cols, run.Digits, run.Chunk);
                }
            }
        }, [], () => XRoundingDifference(runs, hosts));
    }, absent: static (device, type) => type is not null && device.XRoundingWriters(type.Description) == 0
        ? "no writer on this device: the product rounds x itself" : null);

    // The first writer whose rounding differs from the product's own or from the host's (where and by what), or null.
    private static string? XRoundingDifference(XRoundingRun?[] runs, (sbyte[] Codes, float[] Scales, float[] Sums)?[] hosts)
    {
        int ran = 0;
        for (int writer = 0; writer < runs.Length; writer++)
        {
            if (runs[writer] is not { } run || hosts[writer] is not { } host)
            {
                continue;
            }

            ran++;
            var (codes, scales, sums) = host;
            bool e2m1 = run.Form == XForm.E2M1Blocks16;
            if ((e2m1 ? FirstOffE2M1(run, run.Codes, run.Scales, run.Sums, run.OwnCodes, run.OwnScales, run.OwnSums, numbers: false)
                : FirstOff(run, run.Codes, run.Scales, run.Sums, run.OwnCodes, run.OwnScales, run.OwnSums)) is { } own)
            {
                return $"{run.Name}: against the product's own rounding of its outputs, {own}";
            }

            if ((e2m1 ? FirstOffE2M1(run, run.OwnCodes, run.OwnScales, run.OwnSums, codes, scales, sums, numbers: true)
                : FirstOff(run, run.OwnCodes, run.OwnScales, run.OwnSums, codes, scales, sums)) is { } off)
            {
                return $"{run.Name}: the product's own rounding against the host's, {off}";
            }
        }

        return ran == 0 ? $"none of the {runs.Length} writers ran" : null;
    }

    // Where two roundings of a run's x first differ (a digit, a block's scale or a chunk's sum, bit for bit), or null.
    private static string? FirstOff(XRoundingRun run, sbyte[] codes, float[] scales, float[] sums, sbyte[] otherCodes, float[] otherScales, float[] otherSums)
    {
        int values = run.Rows * run.Cols;
        for (int i = 0; i < codes.Length; i++)
        {
            if (codes[i] != otherCodes[i])
            {
                return string.Create(CultureInfo.InvariantCulture,
                    $"digit {i / values + 1} of row {i % values / run.Cols}, value {i % run.Cols} (x {run.X[i % values]:R}): {codes[i]} against {otherCodes[i]}");
            }
        }

        static bool Same(float a, float b) => BitConverter.SingleToUInt32Bits(a) == BitConverter.SingleToUInt32Bits(b);
        int blocks = run.Cols / 32;
        for (int i = 0; i < scales.Length; i++)
        {
            if (!Same(scales[i], otherScales[i]))
            {
                return string.Create(CultureInfo.InvariantCulture, $"the scale of row {i / blocks}, block {i % blocks}: {scales[i]:R} against {otherScales[i]:R}");
            }
        }

        int chunks = run.Chunk > 0 ? run.Cols / run.Chunk : 0;
        for (int i = 0; i < sums.Length; i++)
        {
            if (!Same(sums[i], otherSums[i]))
            {
                return string.Create(CultureInfo.InvariantCulture, $"the code sum of row {i / chunks}, chunk {i % chunks}: {sums[i]:R} against {otherSums[i]:R}");
            }
        }

        return codes.Length == otherCodes.Length && scales.Length == otherScales.Length && sums.Length == otherSums.Length ? null
            : $"their lengths: {codes.Length}/{scales.Length}/{sums.Length} against {otherCodes.Length}/{otherScales.Length}/{otherSums.Length}";
    }

    // Where two E2M1 roundings of a run's x first differ (XForm.E2M1Blocks16): a value's code a digit (bit for bit; with
    // `numbers` its E2M1 number, the host's zero signed where a kernel's may not be), a group's scale or a row's power of
    // two (bit for bit), or null.
    private static string? FirstOffE2M1(XRoundingRun run, sbyte[] codes, float[] scales, float[] rows, sbyte[] otherCodes, float[] otherScales, float[] otherRows,
        bool numbers)
    {
        if (codes.Length != otherCodes.Length || scales.Length != otherScales.Length || rows.Length != otherRows.Length)
        {
            return $"their lengths: {codes.Length}/{scales.Length}/{rows.Length} against {otherCodes.Length}/{otherScales.Length}/{otherRows.Length}";
        }

        static float Number(sbyte code) => (code & 8) != 0 ? -E2M1Numbers[code & 7] : E2M1Numbers[code & 7];
        int values = run.Rows * run.Cols;
        for (int i = 0; i < codes.Length; i++)
        {
            if (numbers ? Number(codes[i]) != Number(otherCodes[i]) : codes[i] != otherCodes[i])
            {
                return string.Create(CultureInfo.InvariantCulture,
                    $"digit {i / values + 1} of row {i % values / run.Cols}, value {i % run.Cols} (x {run.X[i % values]:R}): code {codes[i]} against {otherCodes[i]}");
            }
        }

        static bool Same(float a, float b) => BitConverter.SingleToUInt32Bits(a) == BitConverter.SingleToUInt32Bits(b);
        int groups = run.Cols / 16, perDigit = run.Rows * groups;
        for (int i = 0; i < scales.Length; i++)
        {
            if (!Same(scales[i], otherScales[i]))
            {
                return string.Create(CultureInfo.InvariantCulture,
                    $"digit {i / perDigit + 1}'s scale of row {i % perDigit / groups}, group {i % groups}: {scales[i]:R} against {otherScales[i]:R}");
            }
        }

        for (int i = 0; i < rows.Length; i++)
        {
            if (!Same(rows[i], otherRows[i]))
            {
                return string.Create(CultureInfo.InvariantCulture, $"the power of two of row {i}: {rows[i]:R} against {otherRows[i]:R}");
            }
        }

        return null;
    }

    // x [rows, cols] rounded as the integer lanes round it, in float32 as their kernels compute it: each block of 32 its scale
    // largest / 127 and its inverse 127 / largest (0 for a block of zeros), each value's first digit rint(x · inverse) within
    // ±127, each next the rest times 254 so rounded; the digits [digits, rows, cols], the scales [rows, cols / 32], and
    // (chunk > 0) each chunk's digits summed apart and joined as d₁ + d₂ / 254 + … from the last digit's sum down,
    // [rows, cols / chunk].
    private static (sbyte[] Codes, float[] Scales, float[] Sums) RoundedOnHost(float[] x, int rows, int cols, int digits, int chunk)
    {
        int values = rows * cols, blocks = cols / 32, chunks = chunk > 0 ? cols / chunk : 0;
        var codes = new sbyte[digits * values];
        var scales = new float[rows * blocks];
        var sums = new float[rows * chunks];
        var digitSums = new int[digits];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocks; b++)
            {
                float most = 0f;
                for (int j = 32 * b; j < 32 * b + 32; j++)
                {
                    most = MathF.Max(most, MathF.Abs(x[r * cols + j]));
                }

                float inverse = most == 0f ? 0f : 127f / most;
                scales[r * blocks + b] = most / 127f;
                for (int j = 32 * b; j < 32 * b + 32; j++)
                {
                    float rest = x[r * cols + j] * inverse;
                    for (int d = 0; d < digits; d++)
                    {
                        float digit = Math.Clamp(MathF.Round(rest, MidpointRounding.ToEven), -127f, 127f);
                        codes[d * values + r * cols + j] = (sbyte)digit;
                        rest = (rest - digit) * 254f;
                    }
                }
            }

            for (int c = 0; c < chunks; c++)
            {
                Array.Clear(digitSums);
                for (int j = c * chunk; j < (c + 1) * chunk; j++)
                {
                    for (int d = 0; d < digits; d++)
                    {
                        digitSums[d] += codes[d * values + r * cols + j];
                    }
                }

                float sum = digitSums[digits - 1];
                for (int d = digits - 2; d >= 0; d--)
                {
                    sum = digitSums[d] + sum / 254f;
                }

                sums[r * chunks + c] = sum;
            }
        }

        return (codes, scales, sums);
    }
}
