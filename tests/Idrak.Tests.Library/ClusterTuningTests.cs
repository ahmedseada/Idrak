// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Cluster;
using Idrak.Abstraction.Operations;
using Idrak.Cluster;
using Idrak.Gpu.Vulkan;

// Phase 3: the ranks of a cluster run rank 0's measured kernel choices (ClusterOptions.ShareTuning, IDRAK_CLUSTER_SHARE_TUNING),
// through the backends' own sharing (Backend.ExportChoices, ImportChoices, FollowChoices, LeaveChoices): in one process each
// rank's backend follows rank 0's before the ranks' threads start; between processes rank 0 sends what it knows as the
// ranks join. A rank on another device or driver keeps its own and says so. Every cluster here is an in-process one of
// devices carved from one device.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ClusterTuningGroup =
    [
        ("cluster tuning: sharing is on by default; CPU ranks measure no kernel choices, so with sharing on no rank takes anything (the CPU exports none, follows none and keeps its own on an import, saying why); IDRAK_CLUSTER_SHARE_TUNING=0 and ShareTuning off leave each rank its own, and the exchange between processes sends nothing either way; the choices round trip as bytes, in order", ClusterTuningContract),
        ("cluster tuning: on a CUDA, Vulkan or HIP device (its cache off): rank 0's choices exported, sent as bytes and imported make rank 1 run rank 0's product bit for bit without measuring again, and its export is rank 0's; choices of another device or driver, and rank 0 on another kind of device, are refused with rank 1's own kept; in a run with sharing on rank 1 follows rank 0 and has its own back after it, with sharing off it follows nothing, and the exchange between processes takes rank 0's", ClusterTuningDevice),
    ];

    internal static void ClusterTuningContract(Device device)
    {
        if (!FirstRun(nameof(ClusterTuningContract)))
        {
            return;
        }

        _ = device;
        var topology = DpTopology(["cpu", "cpu", "cpu"]);
        Check(new ClusterOptions().ShareTuning, "sharing is on by default");

        // On: CPU ranks measure nothing to share, so none follows rank 0 and none says it took anything.
        var on = DpRun(topology, DpOptions(), rank => rank.SharedChoices);
        Check(on.All(r => r is null), $"ShareTuning on, CPU ranks: nothing to share: {string.Join(" | ", on.Select(r => r?.ToString() ?? "null"))}");
        var cpu = Device.Cpu.Backend;
        var gpuChoices = new MeasuredChoices("vulkan", "vulkan/uuid/driver/v2", "a device", [new("width", "64")]);
        Check(cpu.ExportChoices() is null && cpu.FollowChoices(cpu) is null, "the CPU exports no choices and follows none");
        var kept = cpu.ImportChoices(gpuChoices);
        Check(!kept.Taken && kept.Choices == 0 && kept.Detail.Contains("measures none of its own", StringComparison.Ordinal), $"the CPU keeps its own on an import: {kept}");

        // Off: each rank its own, by the option and by its variable.
        var off = DpRun(topology, DpOptions() with { ShareTuning = false }, rank => rank.SharedChoices);
        Check(off.All(r => r is null), $"ShareTuning off: each rank runs its own: {string.Join(" | ", off.Select(r => r?.ToString() ?? "null"))}");
        ClusterOptions? fromVariable = null;
        WithEnvironment(new Dictionary<string, string?> { ["IDRAK_CLUSTER_SHARE_TUNING"] = "0" }, () => fromVariable = ClusterOptions.FromEnvironment(DpOptions()));
        Check(fromVariable is { ShareTuning: false }, "IDRAK_CLUSTER_SHARE_TUNING=0 turns it off");

        // Between processes: a CPU rank 0 sends nothing, sharing on or off, and no rank takes anything (no rank waits either).
        var sent = DpRun(topology, DpOptions() with { ShareTuning = false }, rank => ChoiceSharing.Exchange(rank.Transport, rank.Device, DpOptions()));
        Check(sent.All(r => r is null), "with sharing on a CPU rank 0 sends nothing and no rank takes anything");
        var silent = DpRun(topology, DpOptions() with { ShareTuning = false }, rank => ChoiceSharing.Exchange(rank.Transport, rank.Device, DpOptions() with { ShareTuning = false }));
        Check(silent.All(r => r is null), "with sharing off rank 0 sends nothing and no rank takes anything (no rank waits either)");

        // The bytes between processes: the entries in their order, the count, a key's value by walking them.
        var choices = new MeasuredChoices("vulkan", "vulkan/uuid/driver/v2", "a device", [new("width", "64"), new("Rows 1 2 3 0 0 0 0", "1")]);
        var back = MeasuredChoices.FromBytes(choices.ToBytes());
        Check(back.Kind == choices.Kind && back.Identity == choices.Identity && back.Device == choices.Device && back.Count == 2 && back.Entries.SequenceEqual(choices.Entries)
              && back.ValueOf("Rows 1 2 3 0 0 0 0") == "1" && back.ValueOf("missing") is null,
            "measured choices round trip as bytes");
        Throws<InvalidDataException>(() => MeasuredChoices.FromBytes("not choices"u8), "bytes that are not measured choices");
        Throws<ArgumentException>(() => new MeasuredChoices("vulkan", "a\tb", "d", []).ToBytes(), "a tab in a field");
        Throws<ArgumentException>(() => new MeasuredChoices("vulkan", "id", "d", [new("a\nb", "1")]).ToBytes(), "a line break in a key");
    }

    internal static void ClusterTuningDevice(Device device)
    {
        if (device.Backend.ExportChoices() is null)
        {
            Console.WriteLine($"    ({device} measures no kernel choices to share: the contract's test covers it)");
            return;
        }

        // A product of a shape no other test meets, so the choices measured here reach nothing else. HIP measures no float32
        // product's choice (its measured choices are the convolution's paths and attention's), so on HIP the work is a
        // convolution of a shape no other test meets: which choice is shared is incidental to the sharing.
        const int M = 88, K = 328, N = 200;
        var random = new Random(43);
        float[] a = RandomArray(random, M * K), b = RandomArray(random, K * N);
        bool hip = device.Backend is Idrak.Gpu.Hip.HipBackend, hipPersists = Idrak.Gpu.Hip.HipBackend.PersistTuning;
        var geometry = new ConvGeometry(2, 9, 17, 15, 3, 3, 1, 1, 1, 1);
        const int Filters = 36;
        float[] Product(Device on)
        {
            if (hip)
            {
                using var input = Tensor.From(a.AsSpan(0, geometry.N * geometry.C * geometry.H * geometry.W).ToArray(), [geometry.N, geometry.C, geometry.H, geometry.W], on);
                using var filter = Tensor.From(b.AsSpan(0, Filters * geometry.PatchSize).ToArray(), [Filters, geometry.PatchSize], on);
                using var convolved = input.Convolution(filter, null, geometry);
                return convolved.ToArray();
            }

            using var ta = Tensor.From(a, [M, K], on);
            using var tb = Tensor.From(b, [K, N], on);
            using var c = ta.MatMul(tb);
            return c.ToArray();
        }

        // The product and the tunings it measured (the process's count).
        (float[] Values, long Measured) Measured(Device on)
        {
            long before = Backend.TuningMeasurements;
            var values = Product(on);
            return (values, Backend.TuningMeasurements - before);
        }

        static string Sorted(MeasuredChoices c) => string.Join("\n", c.Entries.Select(e => $"{e.Key}={e.Value}").Order(StringComparer.Ordinal));

        // The ranks' carved devices, kept across the runs here and given back at the end; no cache file, so a rank knows a
        // choice only by measuring it, following rank 0 or taking rank 0's.
        var carved = Enumerable.Range(0, 2).Select(r => SimulatedDevices.Carve(device, null, r)).ToArray();
        var keep = DpOptions() with { Simulation = DpOptions().Simulation with { ReleaseDevices = false } };
        var topology = DpTopology(device, 2);
        bool cuda = device.Backend is Idrak.Gpu.Cuda.CudaBackend, cudaPersists = cuda && Idrak.Gpu.Cuda.CudaBackend.PersistTuning;
        if (cuda)
        {
            Idrak.Gpu.Cuda.CudaBackend.PersistTuning = false;
        }

        if (device.Backend is VulkanBackend)
        {
            VulkanBackend.TuningCacheFile = null;
        }

        if (hip)
        {
            Idrak.Gpu.Hip.HipBackend.PersistTuning = false;                     // the ranks' tables made from here keep no file
        }

        try
        {
            var (leader, follower) = (carved[0].Backend, carved[1].Backend);
            foreach (var rank in carved)
            {
                using var x = Tensor.From(a.AsSpan(0, 8 * 16).ToArray(), [8, 16], rank);   // each rank started, its one-time measurements made
                using var xt = x.Transpose(0, 1);
                using var y = x.MatMul(xt);
                _ = y.ToArray();
            }

            var first = Measured(carved[0]);
            Check(first.Measured > 0, $"rank 0 measured the product's kernel ({first.Measured} tunings)");

            // Exported, sent as bytes, imported: rank 1 runs rank 0's choice without measuring, bit for bit.
            var exported = leader.ExportChoices()!;
            var sent = MeasuredChoices.FromBytes(exported.ToBytes());
            var taken = follower.ImportChoices(sent);
            Check(taken is { Taken: true, Choices: > 0 }, $"rank 1 takes rank 0's choices: {taken} (rank 0 exported {exported.Count})");
            var again = Measured(carved[1]);
            Check(again.Measured == 0, $"an imported choice is not measured again: rank 1 measured {again.Measured} tunings");
            Check(SameBits(again.Values, first.Values), $"rank 1's product is rank 0's bit for bit: gap {Gap(again.Values, first.Values):E2}");
            var roundTrip = follower.ExportChoices()!;
            Check(roundTrip.Identity == exported.Identity && Sorted(roundTrip) == Sorted(exported),
                $"rank 1's export after the import is rank 0's: {roundTrip.Count} entries against {exported.Count}");

            // Another device or driver, and rank 0 on another kind of device: refused, rank 1's own kept.
            var foreign = follower.ImportChoices(exported with { Identity = "another-" + exported.Identity });
            Check(!foreign.Taken && foreign.Detail.Contains("kept its own", StringComparison.Ordinal) && Sorted(follower.ExportChoices()!) == Sorted(exported),
                $"choices of another device or driver are refused, the rank's own kept: {foreign}");
            var otherKind = follower.FollowChoices(Device.Cpu.Backend);
            Check(otherKind is { Taken: false } && otherKind.Detail.Contains("another kind of device", StringComparison.Ordinal), $"rank 0 on another kind of device: {otherKind}");
            follower.LeaveChoices();
            Check(follower.ExportChoices()!.Count < exported.Count, "after leaving, rank 1 has its own choices again (none of rank 0's)");

            // In one process, sharing on: rank 1 follows rank 0 for the run and runs its kernels; its own back after the run.
            var shared = DpRun(topology, keep, rank => (Values: Product(rank.Device), rank.SharedChoices));
            Check(shared[0].SharedChoices is null && shared[1].SharedChoices is { Taken: true } && SameBits(shared[1].Values, first.Values),
                $"sharing on: rank 1 follows rank 0 and runs its kernels: {shared[1].SharedChoices}");
            Check(follower.ExportChoices()!.Count < leader.ExportChoices()!.Count, "after the run rank 1 has its own choices back");

            // Sharing off: rank 1 follows nothing.
            var own = DpRun(topology, keep with { ShareTuning = false }, rank => rank.SharedChoices);
            Check(own.All(r => r is null), $"sharing off: each rank its own: {string.Join(" | ", own.Select(r => r?.ToString() ?? "null"))}");

            // As between processes: rank 0's choices sent over the transport as the ranks join, rank 1 takes them.
            var exchanged = DpRun(topology, keep with { ShareTuning = false }, rank => ChoiceSharing.Exchange(rank.Transport, rank.Device, DpOptions()));
            Check(exchanged[0] is null && exchanged[1] is { Taken: true, Choices: > 0 }, $"the exchange between processes: rank 1 takes rank 0's: {exchanged[1]}");
            follower.LeaveChoices();
        }
        finally
        {
            if (cuda)
            {
                Idrak.Gpu.Cuda.CudaBackend.PersistTuning = cudaPersists;
            }
            if (device.Backend is VulkanBackend)
            {
                VulkanBackend.UseDefaultTuningCacheFile();
            }

            if (hip)
            {
                Idrak.Gpu.Hip.HipBackend.PersistTuning = hipPersists;
            }

            foreach (var rank in carved)
            {
                SimulatedDevices.Release(rank);
            }
        }
    }
}
