// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Gpu.Vulkan;
using static Idrak.Gpu.Vulkan.StorageMemory;

// Vulkan's long-lived storages in their own memory (VulkanBackend.Placement.cs): the choice from the measured candidates and
// IDRAK_VULKAN_WEIGHT_STORAGE, and on the device the blocks, their pools and the same bits wherever the weights live.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanPlacementGroup =
    [
        ("vulkan placement: long-lived storages take the measured memory the device reads fastest (an integrated device's unmapped staging over its mapped host-cached memory), memories within 3 % of it a tie (a discrete card's device-local memory, mapped and not), which keeps the other storages' memory where it holds it and is otherwise re-timed head to head, none of their own where that is the other storages' memory or nothing was measured; IDRAK_VULKAN_WEIGHT_STORAGE names one where the device offers it (same: with the other storages), else the measured choice; the step storages' tie band the measurement's own spread past 3 %, staging out of a tie with a mapped memory", VulkanPlacementChoice),
        ("vulkan placement: on the device: storages made in a long-lived scope live in the long-lived memory (mapped or not as it is; those under its smallest, in the storages' own) and others in the storages' own, each kind's freed blocks reused only by its own kind; a storage's values and a stored product's outputs (a few rows and a prompt's) the same bits wherever the weight lives; a setting naming a memory the device does not offer is said; on Vulkan devices", VulkanPlacementOnDevice),
    ];

    internal static void VulkanPlacementChoice(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(VulkanPlacementChoice)))
        {
            return;
        }

        // An integrated device's second listing: staging over the host-cached type it maps otherwise, and write-combined memory.
        VulkanBackend.StorageCandidate[] apu = [new(Staging, 1), new(MappedCached, 1), new(MappedUncached, 2)];
        VulkanBackend.StorageTiming[] measured = [new(Staging, 37.76, 6.38, 5.31, 2911.6), new(MappedCached, 32.35, 14.6, 10.53, 50), new(MappedUncached, 31.59, 15.45, 4.87, 3230.1)];
        Check(VulkanBackend.DecidePlacement(apu, measured, MappedCached, null, out string how) is { Kind: Staging, Type: 1 } && how.StartsWith("measured", StringComparison.Ordinal),
            $"the fastest device reads (staging) for long-lived storages: {how}");
        Check(VulkanBackend.DecidePlacement(apu, measured, MappedCached, "same", out how) is null && how.Contains("same", StringComparison.Ordinal), $"same: with the other storages ({how})");
        Check(VulkanBackend.DecidePlacement(apu, measured, MappedCached, "Mapped-Uncached", out how) is { Kind: MappedUncached } && how == "override", $"a named memory the device offers ({how})");
        Check(VulkanBackend.DecidePlacement(apu, measured, MappedCached, "mapped-cached", out how) is null, "a named memory that is the other storages' own: none of their own");
        Check(VulkanBackend.DecidePlacement(apu, measured, MappedCached, "mapped-device", out how) is { Kind: Staging } && how.StartsWith("measured", StringComparison.Ordinal),
            $"a named memory the device does not offer: the measured choice ({how})");
        Check(VulkanBackend.DecidePlacement(apu, [], MappedCached, null, out how) is null, $"nothing measured: with the other storages ({how})");
        Span<int> tie = stackalloc int[3];
        Check(VulkanBackend.PlacementTies(measured, apu, tie) == 1 && tie[0] == 0, "the integrated device's staging alone, 14 % faster: no tie");
        Check(VulkanBackend.PlacementTies([new(Staging, 965.13, 13.83, 12.16, 170.4), new(MappedDevice, 953.25, 22.87, 11.99, 124.9)], [new(Staging, 0), new(MappedDevice, 2)], tie) == 2,
            "a discrete card's device-local memory, mapped and not, 1.2 % apart: a tie re-timed head to head");
        Check(VulkanBackend.PlacementTies(measured, [new(MappedCached, 1)], tie) == 1 && tie[0] == 1, "only what the device offers ties");
        Check(VulkanBackend.PlacementTies([], apu, tie) == 0, "nothing measured: no tie set");

        // The step storages' pick: the band the measurement's own spread where it passes 3 %; staging out of a tie a mapped
        // candidate is in (its copies wait for the whole queue: fills and loads pay for it).
        VulkanBackend.StorageTiming[] system = [new(Staging, 36.42, 6.61, 5.82, 2927), new(MappedCached, 33.64, 6.08, 5.16, 3231), new(MappedUncached, 28.62, 14.54, 4.82, 3554)];
        Check(VulkanBackend.StorageTies(system, 0.12f, tie) == 1 && system[tie[0]].Kind == MappedCached,
            "an integrated device's system memory, staging 10 % ahead in rounds scattered 12 %: a tie, mapped host-cached memory kept");
        Check(VulkanBackend.StorageTies(system, 0.01f, tie) == 1 && system[tie[0]].Kind == Staging, "rounds scattered under 3 %: staging 10 % ahead is the pick");
        Check(VulkanBackend.StorageTies([new(Staging, 37.76, 6.38, 5.31, 2911.6), new(MappedCached, 32.35, 14.6, 10.53, 50), new(MappedUncached, 31.59, 15.45, 4.87, 3230.1)], 0.2f, tie) == 1
              && tie[0] == 1, "mapped host-cached memory 58 times faster a step: the pick, whatever the spread");
        Check(VulkanBackend.StorageTies([new(Staging, 967.92, 13.84, 12.14, 167.6)], 0.5f, tie) == 1 && tie[0] == 0, "staging alone: the pick");
        Check(Math.Abs(VulkanBackend.StepSpread([[100.0, 110, 120, 130, 140]]) - 20f / 120f) < 1e-4f && VulkanBackend.StepSpread([[1.0, 2, 3]]) == 0,
            "the spread: the interquartile range over the median, none under 4 rounds");
        VulkanBackend.StorageTiming[] discrete = [new(Staging, 967.92, 13.84, 12.14, 167.6), new(MappedDevice, 946.97, 22.78, 11.66, 126.4)];
        Check(VulkanBackend.TieKeepsStorages(discrete, [new(Staging, 1), new(MappedDevice, 4)], MappedDevice),
            "a discrete card's mapped device memory in the tie with its staging (2 % apart): long-lived storages stay with the other storages");
        Check(!VulkanBackend.TieKeepsStorages(measured, apu, MappedCached), "the integrated device's mapped host-cached memory 14 % slower than staging: out of the tie, they move");
        Check(!VulkanBackend.TieKeepsStorages([new(Staging, 38.42, 6.4, 5.3, 2911), new(MappedCached, 31.01, 14.6, 10.5, 50)], apu, MappedCached),
            "staging 24 % faster than the storages' mapped host-cached memory: they move");
        VulkanBackend.StorageTiming[] scattered = [new(Staging, 37, 6.6, 5.8, 2927), new(MappedCached, 32.7, 6.1, 5.2, 3231)];
        Check(VulkanBackend.TieKeepsStorages(scattered, apu, MappedCached, 0.15f),
            "staging's reads 13 % ahead in rounds scattered 15 %: a tie, long-lived storages stay with the other storages");
        Check(!VulkanBackend.TieKeepsStorages(scattered, apu, MappedCached, 0.02f), "the same reads in rounds scattered 2 %: staging, they move");

        // A discrete card: its device-local memory is the storages' own and reads fastest; a mapped window of it a little slower.
        VulkanBackend.StorageCandidate[] card = [new(Staging, 0), new(MappedDevice, 2)];
        VulkanBackend.StorageTiming[] cardTimes = [new(Staging, 600, 20, 20, 900), new(MappedDevice, 590, 18, 3, 3000)];
        Check(VulkanBackend.DecidePlacement(card, cardTimes, Staging, null, out how) is null, $"a discrete card's storages already where its reads are fastest: none of their own ({how})");
        Check(VulkanBackend.DecidePlacement(card, [new(Staging, 590, 20, 20, 900), new(MappedDevice, 600, 18, 3, 300)], MappedDevice, null, out how) is null,
            "mapped device memory reading fastest and kept for the other storages: none of their own");
    }

    internal static void VulkanPlacementOnDevice(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var (before, storageKind, _) = backend.PlacementForTests;
        var random = new Random(53);
        var type = BuiltInTypes.All.Types.First(t => t.Name == "q4_k");
        const int K = 2048, N = 96;
        var values = new float[N * K];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)(random.NextDouble() * 2 - 1);
        }

        long bytes = type.ByteCount((long)N * K);
        var stored = new byte[(bytes + 3) / 4 * 4];
        type.Write(values, stored.AsSpan(0, (int)bytes));
        var floats = new float[32771];                                      // past the smallest placed (64 KiB by default)
        for (int i = 0; i < floats.Length; i++)
        {
            floats[i] = (float)(random.NextDouble() * 2 - 1) * 1e3f;
        }

        var made = new List<Storage>();
        Storage Weight(bool longLived)
        {
            using (longLived ? backend.LongLivedAllocations() : null)
            {
                var w = backend.Allocate(type, (long)N * K, zeroed: false);
                made.Add(w);
                backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), w);
                return w;
            }
        }

        float[] Product(Storage w, int m)
        {
            var xs = new float[m * K];
            var r = new Random(m);
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(r.NextDouble() * 2 - 1);
            }

            var x = backend.Allocate(xs.Length, zeroed: false);
            var y = backend.Allocate(m * N, zeroed: true);
            made.Add(x);
            made.Add(y);
            backend.Upload(xs, x);
            Check(backend.StoredProductWay(0, x, w, y, m, N, K) is not null, $"the stored product of {m} rows ran");
            var got = new float[m * N];
            backend.Download(y, got);
            return got;
        }

        int kinds = 0;
        try
        {
            Check(backend.LongLivedAllocations() is IDisposable scope && Release(scope), "the device takes long-lived scopes");
            var unplaced = Weight(longLived: false);
            float[] want1 = Product(unplaced, 1), want67 = Product(unplaced, 67);
            foreach (var kind in Enum.GetValues<StorageMemory>())
            {
                if (kind == storageKind || !backend.PlaceForTests(kind))
                {
                    continue;
                }

                kinds++;
                string where = VulkanBackend.StorageName(kind);
                var w = Weight(longLived: true);
                Check(backend.PlacementOfForTests(w) == (true, kind != Staging), $"{where}: a long-lived storage's block {backend.PlacementOfForTests(w)}");
                var other = backend.Allocate(floats.Length, zeroed: false);
                made.Add(other);
                Check(!backend.PlacementOfForTests(other).Placed && backend.PlacementOfForTests(other).Mapped == backend.UnifiedMemory, $"{where}: a storage made outside the scope in the storages' own memory");
                Storage placedFloats;
                using (backend.LongLivedAllocations())
                {
                    using (backend.LongLivedAllocations())
                    {
                        placedFloats = backend.Allocate(floats.Length, zeroed: true);       // scopes nest
                    }
                }

                made.Add(placedFloats);
                Check(backend.PlacementOfForTests(placedFloats).Placed, $"{where}: a storage made in nested scopes placed");
                using (backend.LongLivedAllocations())
                {
                    var small = backend.Allocate((int)(backend.PlacedMinBytes / sizeof(float) / 4), zeroed: false);
                    made.Add(small);
                    Check(!backend.PlacementOfForTests(small).Placed, $"{where}: a long-lived storage under {backend.PlacedMinBytes} bytes placed");
                }
                backend.Upload(floats, placedFloats);
                var back = new float[floats.Length];
                backend.Download(placedFloats, back);
                Check(back.AsSpan().SequenceEqual(floats), $"{where}: a placed storage's values back as uploaded");
                float[] got1 = Product(w, 1), got67 = Product(w, 67);
                Check(got1.Select(BitConverter.SingleToInt32Bits).SequenceEqual(want1.Select(BitConverter.SingleToInt32Bits)), $"{where}: a few rows' product differs where the weight lives");
                Check(got67.Select(BitConverter.SingleToInt32Bits).SequenceEqual(want67.Select(BitConverter.SingleToInt32Bits)), $"{where}: a prompt's product differs where the weight lives");

                // Freed blocks reused by their own kind only.
                placedFloats.Release();
                made.Remove(placedFloats);
                var again = backend.Allocate(floats.Length, zeroed: false);
                made.Add(again);
                Check(!backend.PlacementOfForTests(again).Placed, $"{where}: a freed long-lived block handed to another storage");
                using (backend.LongLivedAllocations())
                {
                    var reused = backend.Allocate(floats.Length, zeroed: false);
                    made.Add(reused);
                    Check(backend.PlacementOfForTests(reused).Placed, $"{where}: a long-lived storage after a freed one not placed");
                }
            }

            string? notice = backend.NoticeForTests("IDRAK_VULKAN_WEIGHT_STORAGE", "nowhere");
            Check(notice is not null && notice.Contains("names no storage memory", StringComparison.Ordinal) && notice.Contains("measured choice", StringComparison.Ordinal), $"a setting naming no memory said: {notice}");
            Check(backend.NoticeForTests("IDRAK_VULKAN_STORAGE", VulkanBackend.StorageName(storageKind)) is null, "a setting naming the device's own memory says nothing");
        }
        finally
        {
            foreach (var storage in made)
            {
                storage.Release();
            }

            backend.PlaceForTests(before);
        }

        Console.WriteLine($"    the storages in {VulkanBackend.StorageName(storageKind)}; long-lived ones placed in {kinds} other memories the device offers, the same bits in each");
    }

    // Ends a scope (true: for a check).
    private static bool Release(IDisposable scope)
    {
        scope.Dispose();
        return true;
    }
}
