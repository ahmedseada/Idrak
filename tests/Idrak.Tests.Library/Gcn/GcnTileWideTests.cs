// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// The prompt's wide tiles (GcnKernels.TileWide.cs: described_tile_pw, 8 × 8 outputs a work-item over blocks of 128 × 128,
// and described_tile_pw4, 8 × 4 over 128 rows of x by 64 of W, and their late forms described_tile_pwl and described_tile_pwl4,
// W decoded after the step's products, for every type whose patterns are whole words) on the GCN interpreter: for every built-in type the
// pipelined tiles read, over x of 70 rows and 37 rows of W, within the described lanes' bounds of the float64 product and
// described_tile's bits under two wave orders, two of gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201 a type in turn; q4_k
// over x of 140 rows and 150 rows of W (blocks in both directions, tails in both) on all five; the counts against
// described_tile_p on gfx90c (FMA share, LDS reads a product); every type's both forms assembled on all five, the most VGPRs
// and bytes of code printed; the lanes offered and hidden. The
// interpreter reports no missing wait, race or access out of range (a report fails the run).
internal abstract partial class Tests
{
    internal static void GcnDescribedTileWide(Device device)
    {
        _ = device;
        var random = new Random(73);
        var done = new List<string>();
        var registers = new SortedDictionary<string, int>(StringComparer.Ordinal);
        var codeBytes = new SortedDictionary<string, int>(StringComparer.Ordinal);
        IElementType[] types = [.. BuiltInTypes.All.Types, Idrak.Abstraction.Types.I8.Type.ForRow(256)];
        int index = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            if (type.Native == NativeKind.Float32 || !GcnKernels.DescribedTileWides(plan))
            {
                continue;
            }

            // Three patterns a row and whole steps of the tile (at least three steps: the pipeline's first, middle and last).
            int k = plan.PatternValues * 3;
            while (k % GcnKernels.DescribedDepth != 0 || k < 3 * GcnKernels.DescribedDepth)
            {
                k += plan.PatternValues;
            }

            bool multi = type.Name == "q4_k";
            int m = multi ? 140 : 70, n = multi ? 150 : 37;
            var (stored, weights) = DescribedWeights(type, n, k, random);
            var xs = new float[m * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k);
            float[] Run((GcnKernelCode Code, GcnKernelImage Image, string Name) kernel, (int X, int Y) grid) => DescribedRun(kernel, plan, (memory, tables) =>
            {
                ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[m * n]);
                return ([x, w, y, tables, (ulong)m, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [m * n], grid);
            })[0];

            var seen = new List<string>();
            int[] targets = multi ? [0, 1, 2, 3, 4] : [index % DescribedTargets.Length, (index + 2) % DescribedTargets.Length];
            foreach (int target in targets)
            {
                var isa = GcnIsaVersion.Parse(DescribedTargets[target]);
                float[] plain = Run(DescribedImage(GcnKernels.DescribedTileKernel(plan), isa), ((n + 63) / 64, (m + 63) / 64));
                foreach (bool narrow in (bool[])[false, true])
                {
                    foreach (bool late in GcnKernels.DescribedTileWideLates(plan) ? (bool[])[false, true] : [false])
                    {
                        var source = GcnKernels.DescribedTileWideKernel(plan, narrow, late);
                        var image = DescribedImage(source, isa);
                        int across = GcnKernels.DescribedTileWideColumns(narrow), down = GcnKernels.DescribedTileWideRows;
                        var grid = ((n + across - 1) / across, (m + down - 1) / down);
                        float[] wide = Run(image, grid);
                        Check(MemoryMarshal.AsBytes(plain.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(wide.AsSpan())), $"{type.Name} ({isa}): {source.Name}'s outputs differ from described_tile's bits");
                        Check(image.Code.LdsBytes == GcnKernels.DescribedTileWideLdsBytes(narrow), $"{source.Name} ({isa}): {image.Code.LdsBytes} bytes of LDS");
                        if (target == targets[0])
                        {
                            DescribedCase(type.Name, plan, source, isa, stored, weights, random, m, n, k, grid);   // the float64 product's bounds
                        }

                        seen.Add(string.Create(CultureInfo.InvariantCulture, $"{(late ? "pwl" : "pw")}{(narrow ? "4" : "")} {isa} {image.Code.Vgprs}"));
                    }
                }
            }

            // Both forms assembled on every target (their branches within reach, their printed text their bytes): the most
            // VGPRs and bytes of code over the types.
            foreach (string name in DescribedTargets)
            {
                var on = GcnIsaVersion.Parse(name);
                foreach (bool narrow in (bool[])[false, true])
                {
                    foreach (bool late in GcnKernels.DescribedTileWideLates(plan) ? (bool[])[false, true] : [false])
                    {
                        var image = DescribedImage(GcnKernels.DescribedTileWideKernel(plan, narrow, late), on);
                        string form = string.Create(CultureInfo.InvariantCulture, $"described_tile_pw{(late ? "l" : "")}{(narrow ? "4" : "")} {on}");
                        registers[form] = Math.Max(registers.GetValueOrDefault(form), image.Code.Vgprs);
                        codeBytes[form] = Math.Max(codeBytes.GetValueOrDefault(form), image.Code.Code.Length);
                    }
                }
            }

            done.Add($"{type.Name} ({string.Join(", ", seen)})");
            index++;
        }

        Check(done.Count >= 10, $"the wide tiles ran only {done.Count} types: {string.Join(", ", done)}");
        Console.WriteLine($"    read: {string.Join("; ", done)}");
        foreach (var (form, vgprs) in registers)
        {
            Console.WriteLine($"    {form}: at most {vgprs} VGPRs and {codeBytes[form]} bytes of code over the types");
        }

        // The counts on gfx90c (q4_k, rows of 2048, one block of each): a wave's instructions a step, and per output per k the
        // FMAs' share of the instructions and the LDS reads (16 bytes each) a product.
        var q4k = BuiltInTypes.All.Types.Single(t => t.Name == "q4_k");
        var counted = HipTypePlan.Of(q4k.Description).For(2048)!;
        var (q4Stored, _) = DescribedWeights(q4k, 128, 2048, random);
        var q4x = new float[128 * 2048];
        for (int i = 0; i < q4x.Length; i++)
        {
            q4x[i] = (float)(random.NextDouble() * 2 - 1);
        }

        var gfx90c = GcnIsaVersion.Parse("gfx90c");
        foreach (var (source, rows, cols) in new[]
                 {
                     (GcnKernels.DescribedTilePipedKernel(counted), 64, 64), (GcnKernels.DescribedTilePipedKernel(counted, GcnKernels.TilePiped2Reads), 64, 64),
                     (GcnKernels.DescribedTileWideKernel(counted), 128, 128), (GcnKernels.DescribedTileWideKernel(counted, narrow: true), 128, 64),
                 })
        {
            var kernel = DescribedImage(source, gfx90c);
            var memory = new GcnMemory();
            ulong tables = memory.Map<float>("tables", counted.Tables.Length == 0 ? [0f] : counted.Tables);
            ulong x = memory.Map<float>("x", q4x), w = memory.Map<byte>("w", q4Stored), y = memory.Map<float>("y", new float[rows * cols]);
            var arguments = new byte[GcnCodeObject.KernargBytes(kernel.Code)];
            GcnKernels.PackArguments(kernel.Code.Arguments, arguments, x, w, y, tables, (ulong)rows, (ulong)cols, 2048UL, (ulong)(2048 / counted.PatternValues),
                (ulong)counted.RowBytes(2048));
            var run = GcnInterpreter.Run(kernel.Image, memory, new GcnDispatch { Workgroups = (1, 1, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1), Arguments = arguments });
            double steps = run.Waves * 2048.0 / GcnKernels.DescribedDepth, products = (double)rows * cols * 2048;
            int waves = Math.Min(256 / Math.Max(4, (kernel.Code.Vgprs + 3) / 4 * 4), 10);
            int blocksByLds = 65536 / kernel.Code.LdsBytes;
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    {source.Name} on gfx90c: {kernel.Code.Vgprs} VGPRs ({waves} waves a SIMD), {kernel.Code.LdsBytes} bytes of LDS ({blocksByLds} blocks a CU by LDS, {Math.Min(waves, blocksByLds)} by both); a wave a step {run.Instructions / steps:F0} instructions, {run.Counts.VectorMemory / steps:F2} vector memory, {run.Counts.Lds / steps:F1} LDS, {run.Counts.Waits / steps:F1} waits; FMAs {100 * products / run.Instructions / 64:F0} % of instructions, {run.Counts.Lds / (products / 64):F3} LDS instructions a wave's FMA"));
        }
    }

    internal static void GcnTileWideCounts(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(GcnTileWideCounts)))
        {
            return;
        }

        // A block of each tile over q8_0's and q4_k's rows of 2048 and 6144 values on gfx90c: the plan's pattern (its values
        // and bytes, whether a whole number of 16-byte runs), and a wave's instructions, vector memory instructions (W's
        // and x's), LDS and waits a step of 32 values.
        var random = new Random(79);
        var gfx90c = GcnIsaVersion.Parse("gfx90c");
        foreach (string name in (string[])["q8_0", "q4_k"])
        {
            var type = BuiltInTypes.All.Types.Single(t => t.Name == name);
            foreach (int k in (int[])[2048, 6144])
            {
                var plan = HipTypePlan.Of(type.Description).For(k)!;
                var (stored, _) = DescribedWeights(type, 128, k, random);
                var xs = new float[128 * k];
                for (int i = 0; i < xs.Length; i++)
                {
                    xs[i] = (float)(random.NextDouble() * 2 - 1);
                }

                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    {name}, rows of {k}: patterns of {plan.PatternValues} values in {plan.PatternBytes} bytes ({(plan.PatternBytes % 16 == 0 ? "whole 16-byte runs" : "not whole 16-byte runs")}), a row {plan.RowBytes(k)} bytes"));
                foreach (var (source, rows, cols) in new[]
                         {
                             (GcnKernels.DescribedTilePipedKernel(plan), 64, 64), (GcnKernels.DescribedTilePipedKernel(plan, GcnKernels.TilePiped2Reads), 64, 64),
                             (GcnKernels.DescribedTileWideKernel(plan), 128, 128), (GcnKernels.DescribedTileWideKernel(plan, narrow: true), 128, 64),
                             (GcnKernels.DescribedTileWideKernel(plan, late: true), 128, 128), (GcnKernels.DescribedTileWideKernel(plan, narrow: true, late: true), 128, 64),
                         })
                {
                    var kernel = DescribedImage(source, gfx90c);
                    var memory = new GcnMemory();
                    ulong tables = memory.Map<float>("tables", plan.Tables.Length == 0 ? [0f] : plan.Tables);
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[rows * cols]);
                    var arguments = new byte[GcnCodeObject.KernargBytes(kernel.Code)];
                    GcnKernels.PackArguments(kernel.Code.Arguments, arguments, x, w, y, tables, (ulong)rows, (ulong)cols, (ulong)k, (ulong)(k / plan.PatternValues),
                        (ulong)plan.RowBytes(k));
                    var run = GcnInterpreter.Run(kernel.Image, memory, new GcnDispatch { Workgroups = (1, 1, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1), Arguments = arguments });
                    double steps = run.Waves * (double)k / GcnKernels.DescribedDepth, products = (double)rows * cols * k;
                    int xLoads = rows / 64 * 2;                                   // (x: two 16-byte loads a row a step, a wave's rows 64 a set)
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"      {source.Name}: {kernel.Code.Vgprs} VGPRs; a wave a step {run.Instructions / steps:F0} instructions, {run.Counts.VectorMemory / steps:F2} vector memory ({run.Counts.VectorMemory / steps - xLoads * rows / 128.0:F2} of W's, about), {run.Counts.Lds / steps:F1} LDS, {run.Counts.Waits / steps:F1} waits; {run.Counts.MemoryRounds / steps:F2} memory rounds, each covered by {run.Counts.MemoryCover / (double)Math.Max(1, run.Counts.MemoryRounds):F0} instructions; FMAs {100 * products / run.Instructions / 64:F0} % of instructions"));
                }
            }
        }
    }

    internal static void HipTileWideOffered(Device device)
    {
        if (!FirstRun(nameof(HipTileWideOffered)))
        {
            return;
        }

        _ = device;
        string? setting = Environment.GetEnvironmentVariable(HipBackend.HideVariable);
        bool wideHidden = HipBackend.TileWideHidden, wide4Hidden = HipBackend.TileWide4Hidden;
        bool lateHidden = HipBackend.TileLateHidden;
        Check(wideHidden == HipBackend.HideNames(setting, "tile.wide") && wide4Hidden == HipBackend.HideNames(setting, "tile.wide4") && lateHidden == HipBackend.HideNames(setting, "tile.late"),
            $"tile.wide, tile.wide4 and tile.late follow IDRAK_HIP_HIDE ('{setting}'): {wideHidden}, {wide4Hidden}, {lateHidden}");
        Console.WriteLine($"    IDRAK_HIP_HIDE '{setting}': the wide tile {(wideHidden ? "hidden" : "offered")}, its 8 x 4 form {(wide4Hidden ? "hidden" : "offered")}, their late forms {(lateHidden ? "hidden" : "offered")}");
        Check(HipBackend.HideNames("tile.wide", "tile.wide") && !HipBackend.HideNames("tile.wide", "tile.wide4") && HipBackend.HideNames("tile.wide4", "tile.wide4")
              && !HipBackend.HideNames("tile.wide4", "tile.wide") && !HipBackend.HideNames("tile.piped", "tile.wide"), "IDRAK_HIP_HIDE names tile.wide and tile.wide4");
        var q4k = HipTypePlan.Of(BuiltInTypes.All.Types.Single(t => t.Name == "q4_k").Description).For(2048)!;
        var int8 = HipTypePlan.Of(Idrak.Abstraction.Types.I8.Type.ForRow(2048).Description).For(2048)!;
        Check(HipBackend.TileWideOffered(q4k, 512, 8, narrow: false) == !wideHidden && HipBackend.TileWideOffered(q4k, 512, 8, narrow: true) == !wide4Hidden,
            "q4_k at 512 rows, as the process is set");
        var q8 = HipTypePlan.Of(BuiltInTypes.All.Types.Single(t => t.Name == "q8_0").Description).For(6144)!;
        Check(HipBackend.HideNames("tile.late", "tile.late") && !HipBackend.HideNames("tile.late", "tile.wide") && !HipBackend.HideNames("tile.wide", "tile.late"), "IDRAK_HIP_HIDE names tile.late");
        try
        {
            (HipBackend.TileWideHidden, HipBackend.TileWide4Hidden, HipBackend.TileLateHidden) = (false, false, false);
            foreach (var plan in new[] { q4k, q8 })
            {
                int units = plan == q4k ? 8 : 96;
                Check(HipBackend.TileWideOffered(plan, 512, units, false, late: true) && HipBackend.TileWideOffered(plan, 512, units, true, late: true)
                      && !HipBackend.TileWideOffered(plan, 8, units, false, late: true) && !HipBackend.TileWideOffered(plan, 8, units, true, late: true),
                    $"{(plan == q4k ? "q4_k" : "q8_0")}: the late forms offered beside the wide tiles at a prompt's rows, never at few rows");
            }

            Check(!HipBackend.TileWideOffered(int8, 512, 64, false, late: true) && !HipBackend.TileWideOffered(int8, 512, 64, true, late: true), "no late form for a periodic plan");
            HipBackend.TileLateHidden = true;
            Check(HipBackend.TileWideOffered(q8, 512, 96, false) && HipBackend.TileWideOffered(q8, 512, 96, true) && !HipBackend.TileWideOffered(q8, 512, 96, false, late: true)
                  && !HipBackend.TileWideOffered(q8, 512, 96, true, late: true), "tile.late hidden: both late forms left out, the wide tiles kept");
            (HipBackend.TileLateHidden, HipBackend.TileWideHidden) = (false, true);
            Check(!HipBackend.TileWideOffered(q8, 512, 96, false, late: true) && HipBackend.TileWideOffered(q8, 512, 96, true, late: true), "tile.wide hidden: its late form left out with it");
            HipBackend.TileLateHidden = false;
            (HipBackend.TileWideHidden, HipBackend.TileWide4Hidden) = (false, false);
            Check(HipBackend.TileWideOffered(q4k, 512, 8, false) && HipBackend.TileWideOffered(q4k, 512, 8, true) && HipBackend.TileWideOffered(q4k, 9, 8, false)
                  && !HipBackend.TileWideOffered(q4k, 8, 8, false) && !HipBackend.TileWideOffered(q4k, 8, 8, true)
                  && !HipBackend.TileWideOffered(int8, 512, 64, false) && !HipBackend.TileWideOffered(int8, 512, 64, true),
                "offered at a prompt's rows (past 8) where the pipelined tiles are, never at few rows or for a periodic plan (int8's rows)");
            (HipBackend.TileWideHidden, HipBackend.TileWide4Hidden) = (true, false);
            Check(!HipBackend.TileWideOffered(q4k, 512, 8, false) && HipBackend.TileWideOffered(q4k, 512, 8, true), "tile.wide hidden: the 8 x 8 form alone left out");
            (HipBackend.TileWideHidden, HipBackend.TileWide4Hidden) = (false, true);
            Check(HipBackend.TileWideOffered(q4k, 512, 8, false) && !HipBackend.TileWideOffered(q4k, 512, 8, true), "tile.wide4 hidden: the 8 x 4 form alone left out");
        }
        finally
        {
            (HipBackend.TileWideHidden, HipBackend.TileWide4Hidden, HipBackend.TileLateHidden) = (wideHidden, wide4Hidden, lateHidden);
        }
    }
}
