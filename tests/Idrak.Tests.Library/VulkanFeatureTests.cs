// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using Idrak.Gpu.Vulkan;

// The optional features a Vulkan device reports and IDRAK_VULKAN_HIDE lowers (VulkanBackend.Features.cs, .Hide.cs), and
// the integer operations the described lanes are written with (SpirV\KernelBuilder.Integer.cs), checked against the
// CPU's numbers on the device where it has them.
internal abstract partial class Tests
{
    internal static void VulkanHideNames(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                          // pure: once, on the CPU
        }

        uint v11 = VulkanDriver.MakeVersion(1, 1), v13 = VulkanDriver.MakeVersion(1, 3);
        var every = VulkanFeatures.None;
        foreach (var (_, bits) in VulkanHide.Names)
        {
            every |= bits;
        }

        var listed = VulkanExtensions.Storage8 | VulkanExtensions.Cooperative | VulkanExtensions.Push | VulkanExtensions.BFloat16;
        var device13 = new VulkanFeatureSet { Features = every, ApiVersion = v13, DeviceApiVersion = v13, InstanceApiVersion = v13, Listed = listed, DotAccelerated = 7 };

        var full = device13.Lower(VulkanHide.None).Features;
        Check(full == VulkanFeatureSet.AvailableAt(every, v13, listed) && (full & VulkanFeatures.Dot) != 0 && (full & VulkanFeatures.Coop2) == 0,
            $"nothing hidden: every feature 1.3 or a listed extension brings kept ({VulkanFeatureSet.NamesOf(full)})");
        Check(VulkanHide.Parse(null) == VulkanHide.None && VulkanHide.Parse("  ") == VulkanHide.None, "unset or blank: nothing hidden");
        foreach (var (name, bits) in VulkanHide.Names)
        {
            var lowered = device13.Lower(VulkanHide.Parse(name));
            Check((lowered.Features & bits) == 0, $"{name}: its features hidden");
            Check(lowered.Lowered == "no " + name, $"{name}: said as '{lowered.Lowered}'");
            if (BitOperations.PopCount((ulong)bits) == 1)
            {
                Check((lowered.Features | (full & bits)) == (full & ~(name switch
                {
                    "float16" => VulkanFeatures.CoopF16 | VulkanFeatures.Float8 | VulkanFeatures.CoopFp8,
                    "int8" => VulkanFeatures.CoopS8,
                    "bf16" => VulkanFeatures.CoopBF16,
                    "float8" => VulkanFeatures.CoopFp8,
                    _ => VulkanFeatures.None,
                })), $"{name}: nothing else hidden but what needs it");
            }
        }

        Check(!device13.Lower(VulkanHide.Parse("dot")).Has(VulkanFeatures.Dot) && device13.Lower(VulkanHide.Parse("dot")).DotAccelerated == 0, "dot: no accelerated dot products said");
        Check((device13.Lower(VulkanHide.Parse("coop")).Features & VulkanFeatureSet.Cooperative) == 0 && device13.Lower(VulkanHide.Parse("coop")).Shapes.Length == 0,
            "coop: every cooperative kind hidden, no shape left");

        // A lower version keeps a feature core above it only where its extension is listed.
        var at11 = device13.Lower(VulkanHide.Parse("api=1.1"));
        Check(at11.ApiVersion == v11, "api=1.1: Vulkan 1.1");
        Check(at11.Has(VulkanFeatures.Storage8), "api=1.1: 8-bit storage through its listed extension");
        Check(!at11.Has(VulkanFeatures.Dot) && !at11.Has(VulkanFeatures.SizeControl) && !at11.Has(VulkanFeatures.Int8) && !at11.Has(VulkanFeatures.Float16)
              && !at11.Has(VulkanFeatures.InfNan), "api=1.1: integer dot, size control, int8 / float16 and float controls gone (core above 1.1, extensions not listed)");
        Check(at11.Has(VulkanFeatures.Storage16 | VulkanFeatures.Int64 | VulkanFeatures.Float64 | VulkanFeatures.Push | VulkanFeatures.Graphs | VulkanFeatures.BFloat16),
            "api=1.1: 1.1's own and the listed extensions' features kept");
        Check(!at11.Has(VulkanFeatures.CoopF16) && !at11.Has(VulkanFeatures.CoopS8) && at11.Has(VulkanFeatures.CoopBF16), "api=1.1: a cooperative kind goes with its element type");
        var at12 = device13.Lower(VulkanHide.Parse("api=1.2"));
        Check(at12.Has(VulkanFeatures.Int8 | VulkanFeatures.Float16 | VulkanFeatures.InfNan) && !at12.Has(VulkanFeatures.Dot), "api=1.2: 1.2's features, not 1.3's");

        // plain: Vulkan 1.1 and no optional feature (recorded graphs are core).
        var plain = device13.Lower(VulkanHide.Parse("plain"));
        Check(plain.Plain && plain.ApiVersion == v11 && plain.Features == VulkanFeatures.Graphs, $"plain: Vulkan 1.1, graphs only ({VulkanFeatureSet.NamesOf(plain.Features)})");
        Check(device13.Lower(VulkanHide.Parse("dot, push;graphs")).Lowered == "no dot, no push, no graphs", "names separated by commas, spaces or semicolons, said in order");

        // The tuner's ways with a fallback hide no feature: tune.parts runs every candidate of a measurement whole.
        var whole = VulkanHide.Parse("tune.parts");
        Check(whole.WholeRunsOnly && !VulkanHide.None.WholeRunsOnly && whole.Hidden == VulkanFeatures.None && whole.Said == "no tune.parts"
              && device13.Lower(whole).Features == full, "tune.parts: candidates run whole, no feature hidden");
        var screen = VulkanHide.Parse("tune.screen");
        Check(screen.ScreenOverBudgetOnly && !VulkanHide.None.ScreenOverBudgetOnly && !screen.WholeRunsOnly && screen.Hidden == VulkanFeatures.None
              && screen.Said == "no tune.screen" && device13.Lower(screen).Features == full, "tune.screen: the screen only past the budget, no feature hidden");
        var settle = VulkanHide.Parse("tune.settle");
        Check(settle.SettleAlways && !VulkanHide.None.SettleAlways && !settle.ScreenOverBudgetOnly && settle.Hidden == VulkanFeatures.None
              && settle.Said == "no tune.settle" && device13.Lower(settle).Features == full, "tune.settle: the full warm-up always, no feature hidden");
        var prebuild = VulkanHide.Parse("tune.prebuild");
        Check(prebuild.BuildsInFirstRuns && !VulkanHide.None.BuildsInFirstRuns && !prebuild.SettleAlways && prebuild.Hidden == VulkanFeatures.None
              && prebuild.Said == "no tune.prebuild" && device13.Lower(prebuild).Features == full, "tune.prebuild: the candidates' pipelines built in their first runs, no feature hidden");
        var each = VulkanHide.Parse("SETTLE.EACH");
        Check(each.SettleEach && !VulkanHide.None.SettleEach && !each.SettleAlways && each.Hidden == VulkanFeatures.None && each.Said == "no settle.each"
              && device13.Lower(each).Features == full, "settle.each: the warm-up as before, read in any case, no feature hidden");
        var familyFirst = VulkanHide.Parse("ROUTE.FIRST");
        Check(familyFirst.FamilyFirst && !VulkanHide.None.FamilyFirst && !familyFirst.LoadBuildsHidden && familyFirst.Hidden == VulkanFeatures.None
              && familyFirst.Said == "no route.first" && device13.Lower(familyFirst).Features == full, "route.first: a route's decoding kernel's own choice settled first, read in any case, no feature hidden");
        var load = VulkanHide.Parse("prebuild.load");
        Check(load.LoadBuildsHidden && !VulkanHide.None.LoadBuildsHidden && !load.BuildsInFirstRuns && load.Hidden == VulkanFeatures.None
              && load.Said == "no prebuild.load" && device13.Lower(load).Features == full, "prebuild.load: the stored types' prompt kernels built only inside their measurement, no feature hidden");
        var sizesAll = VulkanHide.Parse("subgroup.all");
        Check(sizesAll.SubgroupSizesAll && !VulkanHide.None.SubgroupSizesAll && !sizesAll.SettleEach && sizesAll.Hidden == VulkanFeatures.None
              && sizesAll.Said == "no subgroup.all" && device13.Lower(sizesAll).Features == full, "subgroup.all: a one-size device measures its kernels' size, no feature hidden");

        // A measurement's warm-up (VulkanBackend.SettleFor): once where the device's work ended within the busy window after
        // a stretch of at least TuneTiming.WarmMinMs; else settled over WarmMinMs; tune.settle always; settle.each as before.
        Check(VulkanBackend.SettleFor(10, 500, 5000, settleAlways: false, settleEach: false) is null, "the device at its clocks: no settling");
        Check(VulkanBackend.SettleFor(10, 5, 50, settleAlways: false, settleEach: false) == Idrak.Gpu.TuneTiming.WarmMinMs, "a device that only just woke settles");
        Check(VulkanBackend.SettleFor(500, 5000, 50, settleAlways: false, settleEach: false) == Idrak.Gpu.TuneTiming.WarmMinMs, "after a pause: settled");
        Check(VulkanBackend.SettleFor(10, 500, 50, settleAlways: true, settleEach: false) == Idrak.Gpu.TuneTiming.WarmMinMs, "tune.settle: always the least warm-up");
        Check(VulkanBackend.SettleFor(10, 500, 50, settleAlways: false, settleEach: true) is { } shortly && shortly < Idrak.Gpu.TuneTiming.WarmMinMs
              && VulkanBackend.SettleFor(10, 500, 5000, settleAlways: false, settleEach: true) == Idrak.Gpu.TuneTiming.WarmMinMs,
            "settle.each: right after the last measurement a short warm-up, else the least");

        // A device of one subgroup size (its least and most the same) runs a kernel's default (VulkanBackend.OneSubgroupSize).
        Check(VulkanBackend.OneSubgroupSize([32], 32, 32) && !VulkanBackend.OneSubgroupSize([32], 32, 64) && !VulkanBackend.OneSubgroupSize([32, 64], 32, 64)
              && !VulkanBackend.OneSubgroupSize([], 32, 32) && !VulkanBackend.OneSubgroupSize([16], 32, 32), "one subgroup size: the device's least and most the same, the kernel's one candidate it");
        var grouped = VulkanHide.Parse("blocks.grouped");
        Check(grouped.GroupedBlocksHidden && !VulkanHide.None.GroupedBlocksHidden && !grouped.BuildsInFirstRuns && grouped.Hidden == VulkanFeatures.None
              && grouped.Said == "no blocks.grouped" && device13.Lower(grouped).Features == full, "blocks.grouped: decoding attention's grouped block lane not offered, no feature hidden");
        var parts = VulkanHide.Parse("blocks.parts");
        Check(parts.PartsHidden && !VulkanHide.None.PartsHidden && !parts.GroupedBlocksHidden && parts.Hidden == VulkanFeatures.None
              && parts.Said == "no blocks.parts" && device13.Lower(parts).Features == full, "blocks.parts: the grouped block lane's two-dispatch form not offered, no feature hidden");

        // An unknown name or version throws naming what is known.
        foreach (string bad in (string[])["dp4a", "api=1.0", "api=2"])
        {
            try
            {
                VulkanHide.Parse(bad);
                Check(false, $"'{bad}' throws");
            }
            catch (VulkanException e)
            {
                Check(e.Message.Contains(VulkanHide.Variable, StringComparison.Ordinal) && e.Message.Contains(bad, StringComparison.Ordinal), $"'{bad}': {e.Message}");
            }
        }
    }

    internal static void VulkanIntegerOperations(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        const int Lanes = 64, Outputs = 14;
        bool dot = backend.Has(VulkanFeatures.Dot), wide = backend.Has(VulkanFeatures.Int64 | VulkanFeatures.Float64);
        bool subgroups = backend.Has(VulkanFeatures.Subgroups) && backend.Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupArithmetic) && backend.Facts.SubgroupSize >= 2;
        var random = new Random(31);
        var words = new uint[4 * Lanes];
        for (int i = 0; i < words.Length; i++)
        {
            words[i] = (uint)random.NextInt64(0, 1L << 32);
        }

        var k = new KernelBuilder("integer_operations_check", Lanes);
        var input = k.Buffer("input");
        var output = k.Buffer("output");
        var lane = k.LocalX;
        var at = lane * Outputs;
        var w = input.UInt(lane);
        var v = input.UInt(lane + Lanes);
        output[at] = k.BitFieldUExtract(w, 3, 5);
        output[at + 1] = k.BitFieldSExtract(w.AsInt(), 4, 6);
        output[at + 2] = k.BitCount(w);
        output[at + 3] = k.BitFieldInsert(w, v, k.Int(8), k.Int(4));
        var (x, y, z, q) = input.UInt4(lane);
        output[at + 4] = x ^ y ^ z ^ q;
        var (low, high) = k.UnpackHalf2x16(w & unchecked((int)0xBFFFBFFF));
        output[at + 5] = low;
        output[at + 6] = high;
        if (dot)
        {
            output[at + 7] = k.Dot4x8(w, v, signedA: true, signedB: true);
            output[at + 8] = k.Dot4x8(w, v, signedA: true, signedB: false);
            output[at + 9] = k.Dot4x8(w, v, signedA: false, signedB: false);
        }

        if (wide)
        {
            var whole = k.FromWords(w, v, ScalarKind.Long);
            output[at + 10] = k.Convert(whole >> 20, ScalarKind.UInt);
            var tripled = k.Convert(k.Convert(w, ScalarKind.Double) * 3.0f, ScalarKind.ULong);
            output[at + 11] = k.Convert(tripled >> 32, ScalarKind.UInt);
        }

        if (subgroups)
        {
            output[at + 12] = k.ShuffleXor(k.SubgroupLocalId, 1) ^ k.SubgroupLocalId;
            output[at + 13] = k.SubgroupAdd(k.Int(1)) - k.SubgroupSize;
        }

        var built = k.Build();
        var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes);
        var inputs = backend.Allocate(words.Length, zeroed: false);
        var outputs = backend.Allocate(Lanes * Outputs, zeroed: true);
        try
        {
            backend.Upload(MemoryMarshal(words), inputs);
            backend.Dispatch(kernel, 1, 1, 1, [inputs, outputs], []);
            var got = new float[Lanes * Outputs];
            backend.Download(outputs, got);
            uint Got(int i, int o) => BitConverter.SingleToUInt32Bits(got[i * Outputs + o]);
            for (int i = 0; i < Lanes; i++)
            {
                uint a = words[i], b = words[i + Lanes];
                Check(Got(i, 0) == ((a >> 3) & 31), $"lane {i}: unsigned bit field");
                Check((int)Got(i, 1) == ((int)(a << 22) >> 26), $"lane {i}: signed bit field");
                Check(Got(i, 2) == (uint)BitOperations.PopCount(a), $"lane {i}: bit count");
                Check(Got(i, 3) == ((a & ~(0xFu << 8)) | ((b & 0xF) << 8)), $"lane {i}: bit field insert");
                Check(Got(i, 4) == (words[4 * i] ^ words[4 * i + 1] ^ words[4 * i + 2] ^ words[4 * i + 3]), $"lane {i}: a 16-byte load");
                uint h = a & 0xBFFFBFFF;
                Check(got[i * Outputs + 5] == (float)BitConverter.UInt16BitsToHalf((ushort)h) && got[i * Outputs + 6] == (float)BitConverter.UInt16BitsToHalf((ushort)(h >> 16)),
                    $"lane {i}: float16 pair");
                if (dot)
                {
                    int signedSigned = 0, signedUnsigned = 0;
                    uint unsigned = 0;
                    for (int byteAt = 0; byteAt < 32; byteAt += 8)
                    {
                        signedSigned += (sbyte)(a >> byteAt) * (sbyte)(b >> byteAt);
                        signedUnsigned += (sbyte)(a >> byteAt) * (byte)(b >> byteAt);
                        unsigned += (uint)((byte)(a >> byteAt) * (byte)(b >> byteAt));
                    }

                    Check((int)Got(i, 7) == signedSigned && (int)Got(i, 8) == signedUnsigned && Got(i, 9) == unsigned, $"lane {i}: packed dot products");
                }

                if (wide)
                {
                    ulong whole = (ulong)b << 32 | a;
                    Check(Got(i, 10) == (uint)((long)whole >> 20), $"lane {i}: a 64-bit integer of two words");
                    Check(Got(i, 11) == (uint)((ulong)a * 3 >> 32), $"lane {i}: float64 arithmetic");
                }

                if (subgroups)
                {
                    Check(Got(i, 12) == 1 && Got(i, 13) == 0, $"lane {i}: subgroup shuffle and sum");
                }
            }

            Check(backend.KernelFailures.Count == 0, $"no pipeline refused: {string.Join("; ", backend.KernelFailures)}");
            Console.WriteLine($"    {device}: bit fields, 16-byte loads, float16 pairs{(dot ? ", packed dot products" : "")}{(wide ? ", 64-bit words" : "")}{(subgroups ? ", subgroup shuffle and sum" : "")}");
        }
        finally
        {
            inputs.Release();
            outputs.Release();
        }

        static ReadOnlySpan<float> MemoryMarshal(uint[] values) => System.Runtime.InteropServices.MemoryMarshal.Cast<uint, float>(values);
    }
}
