// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Cli.Shared;
using Idrak.Diagnostics;

namespace Idrak.Cli.Commands.Health;

/// <summary>
/// <c>idrak devices</c> (<c>dev</c>): every device with its backend, name, memory, compute units, subgroup size,
/// kernel width, whether a plain run uses it (the test runner's <c>--list-devices</c>), what its proof found, its own
/// kernels, the types it reads, whether it offloads and records graphs, and each backend that found none with the
/// reason. <c>--prove</c> runs each device's full proof (<see cref="DeviceProof"/>), a line a case.
/// </summary>
internal sealed class DevicesCommand : Command
{
    public override string Name => "devices";

    public override IReadOnlyCollection<string> Aliases => ["dev"];

    public override IReadOnlyCollection<string> Flags => ["--prove"];

    public override string Summary => "Every device: backend, name, memory, compute units, proof, kernels, types read";

    public override string Usage => """

        Lists the CPU and every device of every backend, including devices reached by name only (such as a software
        Vulkan driver). With --device, only that device. Each device but the CPU proves itself as it opens: its
        operations run on seeded inputs against the CPU's results (IDRAK_DEVICE_PROOF), recorded so a warm start reads
        the record.

        Columns: Memory (the device's memory; the CPU: what the process may use), CUs (compute units; the CPU: logical
        processors), Lanes (subgroup, warp or wavefront size; the CPU: float lanes per vector), Width (threads per
        workgroup of the kernels, chosen from the device's limits), In a plain run (yes: listed
        and tested by a plain test run; by name: only when named), Proof (what its proof found: "15 agree", "1 differ:
        Gather → host" for an operation it refused, "recorded" when read from the record), Kernels (the library's
        operations it has a kernel of its own for), Types read (the library's stored types its own product reads where
        they live; the others go through the host), Offload (whether it keeps tensors in system memory when full),
        Graphs (whether it records work and replays it).

        Options:
          --prove   run each device's full proof (every case, every type, odd shapes; timed) and list each case with
                    the device's and the CPU's time a call

        Examples:
          idrak devices
          idrak dev -j
          idrak devices -d vulkan:0
          idrak devices --prove -d cuda:0
        """;

    public override int Run(CommandContext context)
    {
        if (context.Flag("--prove"))
        {
            return Prove(context);
        }

        var devices = Machine.Devices(context);
        var missing = context.Option("--device") is null ? DeviceListing.Backends(Machine.Kinds.Kinds).Where(b => b.Count == 0).ToList() : [];
        string yes = Messages.T("yes"), no = Messages.T("no");
        var rows = devices.Select(d => (IReadOnlyList<string>)
        [
            d.Device, d.Backend, d.Error is null ? d.Name : Messages.T("cannot start: {0}", d.Error), Machine.Bytes(d.MemoryBytes), Machine.Number(d.ComputeUnits),
            Machine.Number(d.SubgroupSize), Machine.Number(d.KernelWidth),
            d.Listed ? yes : Messages.T("by name"), d.Proof ?? "-", Machine.Of(d.Kernels, d.Operations), Machine.Of(d.TypesRead, d.Types),
            d.Error is null ? d.Offloads ? yes : no : "-", d.Error is null ? d.Graphs ? yes : no : "-",
            Joined(d.KernelsUnavailable is { } off ? Messages.T("kernels unavailable: {0}", off) : null,
                d.IsDefault ? Messages.T("default device: {0}", Machine.DefaultWhy) : d.Note),
        ]).Concat(missing.Select(b => (IReadOnlyList<string>)[$"{b.Kind}:-", b.Display, Messages.T("none found: {0}", b.UnavailableReason), "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", ""]));
        context.Table([Messages.T("Device"), Messages.T("Backend"), Messages.T("Name"), Messages.T("Memory"), Messages.T("CUs"), Messages.T("Lanes"),
            Messages.T("Width"), Messages.T("In a plain run"), Messages.T("Proof"), Messages.T("Kernels"), Messages.T("Types read"), Messages.T("Offload"),
            Messages.T("Graphs"), Messages.T("Note")], rows);
        if (context.Verbose)
        {
            // -v: what else each device reports (its clock, caches, instruction sets: BackendHardware.Facts), a line a device.
            foreach (var d in devices.Where(d => d.Facts is { Count: > 0 }))
            {
                context.Write($"{d.Device}: {string.Join(", ", d.Facts!.Select(f => $"{f.Key} {f.Value}"))}");
            }
        }

        context.WriteJson(new JsonObject
        {
            ["default"] = Device.Default.ToString(),
            ["defaultWhy"] = Machine.DefaultWhy,
            ["devices"] = new JsonArray([.. devices.Select(d => (JsonNode)Machine.Json(d))]),
            ["backends"] = new JsonArray([.. DeviceListing.Backends(Machine.Kinds.Kinds).Select(b => (JsonNode)Machine.Json(b))]),
        });
        // The listing itself succeeds whatever a device reports; a device asked for by name that cannot start fails.
        static string Joined(string? first, string? second) => first is null ? second ?? "" : second is { Length: > 0 } ? $"{first}; {second}" : first;

        return context.Option("--device") is not null && devices[0].Error is not null ? ExitCodes.Failed : ExitCodes.Ok;
    }

    // --prove: each device's full proof (the CPU's is its own reference: skipped), a line a case as it is proved; the
    // command fails when a device is refused or a case differs.
    private static int Prove(CommandContext context)
    {
        var devices = context.Option("--device") is not null ? [context.Device]
            : Machine.Kinds.Kinds.Where(k => !ReferenceEquals(k, CpuDevices.Kind)).SelectMany(k => k.Devices).ToList();
        var json = new JsonArray();
        bool failed = false;
        foreach (var device in devices)
        {
            if (device == Device.Cpu)
            {
                context.Write(Messages.T("{0}: the CPU is the proof's reference", device));
                continue;
            }

            var cases = new JsonArray();
            ProofReport? report = null;
            string? error = null;
            using (var line = new ProgressLine(context, Messages.T("proving {0}", device)))
            {
                try
                {
                    report = DeviceProof.Run(device, ProofDepth.Full, BuiltInTypes.All, new SyncProgress<ProvedCase>(c =>
                    {
                        line.Label = Messages.T("proving {0}: {1}", device, c.Type is { } t ? $"{c.Operation} {t}" : c.Operation);
                        line.Advance();
                        context.Write($"{device,-10} {(c.Type is { } type ? $"{c.Operation} ({type})" : c.Operation),-28} {Outcome(c.Outcome),-8} "
                            + $"{Messages.T("device {0}", Ms(c.DeviceMs))}  {Messages.T("cpu {0}", Ms(c.CpuMs))}{(c.Shape is { } s ? "  " + s : "")}{(c.Difference is { } d ? "  " + d : "")}");
                        cases.Add((JsonNode)new JsonObject
                        {
                            ["operation"] = c.Operation,
                            ["type"] = c.Type,
                            ["outcome"] = Outcome(c.Outcome),
                            ["difference"] = c.Difference,
                            ["deviceMs"] = c.DeviceMs,
                            ["cpuMs"] = c.CpuMs,
                            ["shape"] = c.Shape,
                        });
                    }));
                }
                catch (DeviceException e)
                {
                    error = e.Message;
                    report = device.Proof;
                }
            }

            failed |= error is not null || report is null || report.Differing.Count > 0;
            foreach (var path in report?.Paths ?? [])
            {
                context.Write($"{device,-10} {path}");                      // what the kernels ran as (the backend's own words)
            }

            context.Write(Messages.T("{0}: {1} ({2:0} ms)", device, error ?? report?.Summary ?? "-", report?.Milliseconds ?? 0));
            json.Add((JsonNode)new JsonObject
            {
                ["device"] = device.ToString(),
                ["summary"] = report?.Summary,
                ["paths"] = new JsonArray([.. (report?.Paths ?? []).Select(p => (JsonNode)p)]),
                ["refused"] = new JsonArray([.. (report?.Refused ?? []).Select(r => (JsonNode)r)]),
                ["error"] = error,
                ["ms"] = report?.Milliseconds,
                ["cases"] = cases,
            });
        }

        context.WriteJson(new JsonObject { ["proofs"] = json });
        return failed ? ExitCodes.Failed : ExitCodes.Ok;
    }

    private static string Outcome(ProofOutcome outcome) => outcome switch
    {
        ProofOutcome.Agrees => "agrees",
        ProofOutcome.OnHost => "on host",
        ProofOutcome.Differs => "differs",
        ProofOutcome.Refused => "refused",
        _ => "failed",
    };

    private static string Ms(double? ms) => ms is { } value ? value.ToString(value < 0.1 ? "0.0000" : "0.000", System.Globalization.CultureInfo.InvariantCulture) + " ms" : "-";
}
