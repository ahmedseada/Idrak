// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction;
using Idrak.Gpu;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;

// HIP's decoding split keys by the capacity's class (HipBackend.SplitKey, as CUDA's and Vulkan's): the keys a growing cache
// asks for, the nearest measured capacity class's count lent where nothing can be measured (a profile, a recording) until
// the class's own is measured, and a file's records of exact capacities read as their classes'. Pure: no device.
internal abstract partial class Tests
{
    internal static void HipDecodeSplitClasses(Device device)
    {
        if (!FirstRun(nameof(HipDecodeSplitClasses)))
        {
            return;
        }

        _ = device;

        // A cache growing from 513 to 2,048 positions asks 8 keys (the classes of a quarter octave), not 1,536; 640 is its own
        // class, 644 rounds up to 768.
        int[] classes = [.. Enumerable.Range(513, 1536).Select(c => HipBackend.SplitKey(2, 16, c, 128).B).Distinct()];
        Check(classes.SequenceEqual([640, 768, 896, 1024, 1280, 1536, 1792, 2048]), $"a cache growing from 513 to 2,048 positions asks the keys {string.Join(", ", classes)}");
        Check(HipBackend.SplitKey(2, 16, 640, 128).B == 640 && HipBackend.SplitKey(2, 16, 644, 128).B == 768 && HipBackend.SplitKey(2, 16, 32, 128).B == 32,
            "640 its own class, 644 in 768's, sizes up to 32 their own");

        double octaves = ComputeResources.TuningNeighbourOctaves;
        string folder = Directory.CreateTempSubdirectory("idrak-hip-splits-").FullName;
        int[] counts = [.. Enumerable.Range(1, 128)];
        try
        {
            ComputeResources.TuningNeighbourOctaves = 1;
            var identity = new TuningIdentity("test device", "test runtime", "test build");
            var table = new HipTuningTable(identity, null);
            TuneKey At(int capacity) => HipBackend.SplitKey(2 + 128, 16, capacity, 128);    // the float16 cache's, its deep form offered

            // Measured at 640: the deep form at one split (65).
            table.Record(At(640), 65);
            Check(!table.TryKnown(At(644), counts, out _), "644 (768's class): not lent by TryKnown itself (decoding measures its own class where it can)");

            // A profile (nothing measured): 644 takes 640's deep count, not the plain formula; lent, so a step that can measure
            // drops it and measures 768's own.
            Check(HipBackend.DecodeSplitKnown(table, At(644), canMeasure: false, null, out int profiled) && profiled == 65,
                $"a profile at 644 positions: 640's deep count (65), not the formula's ({profiled})");
            Check(table.TryKnown(At(644), counts, out int held, out bool lent) && held == 65 && lent, $"held lent ({held}, lent {lent})");
            Check(table.Count == 1 && table.Export().Count(e => e.Key.StartsWith("t ", StringComparison.Ordinal)) == 1, "the lent count neither counted nor exported");
            Check(!HipBackend.DecodeSplitKnown(table, At(644), canMeasure: true, null, out _) && !table.TryKnown(At(644), counts, out _),
                "a step that can measure: the lent count dropped, 768's own measured");

            // Its own, once measured, stands over any lend; past the reach (4,096 is 2.7 octaves from 640) nothing is lent.
            table.Record(At(700), 3);
            Check(HipBackend.DecodeSplitKnown(table, At(760), canMeasure: false, null, out int own) && own == 3, $"768's own count (3) over 640's ({own})");
            Check(!HipBackend.DecodeSplitKnown(table, At(4096), canMeasure: false, null, out _), "4,096 positions: past the reach, the formula's");
            Check(!HipBackend.DecodeSplitKnown(table, HipBackend.SplitKey(2 + 128, 16, 896, 64), canMeasure: false, null, out _),
                "another head size: another shape, nothing lent");
            ComputeResources.TuningNeighbourOctaves = 0;
            Check(!HipBackend.DecodeSplitKnown(table, At(1024), canMeasure: false, null, out _), "0 octaves: nothing lent");
            ComputeResources.TuningNeighbourOctaves = 1;

            // A file's records kept under exact capacities (before they were classed) read as their classes': 644's (66) and
            // 700's (67) both 768's, the larger capacity's taken; 640's is its class's key itself.
            var file = new HipTuningTable(identity, folder);
            var exact = new TuneKey(TuneOp.DecodeSplits, 2 + 128, TuneSizes.Class(16), 644, 128);
            file.Record(exact, 66);
            file.Record(exact with { B = 700 }, 67);
            file.Record(exact with { B = 640 }, 65);
            var reread = new HipTuningTable(identity, folder);
            Check(reread.TryKnown(At(760), counts, out int old, out bool oldLent) && old == 67 && !oldLent, $"768's class: the file's 700 record ({old}, lent {oldLent})");
            Check(reread.TryKnown(At(600), counts, out int same) && same == 65, $"640's class: the file's 640 record ({same})");
            Check(HipBackend.DecodeSplitKnown(new HipTuningTable(identity, folder), At(1000), canMeasure: false, null, out int fromOld) && fromOld == 67,
                $"a profile at 1,000 positions (1,024's class): lent the file's 768-class record ({fromOld})");
        }
        finally
        {
            ComputeResources.TuningNeighbourOctaves = octaves;
            Directory.Delete(folder, recursive: true);
        }
    }
}
