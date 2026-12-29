// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Gpu.Hip;

// --bench-hip stored: HIP's operations over weights and caches kept in a type's own blocks, on the kernels written at run
// time from the type's description (HipBackend.Stored.cs), each timed cold (its first call: the kernel written, assembled
// and loaded, the lanes timed) apart from warm (BenchOperation), beside the float32 product of the same size, ending with
// the host fallbacks the section took (none expected). GB/s count the stored bytes read, so a type that takes fewer bytes a
// value at the same GB/s is faster. Every registered type with a decoder, or those IDRAK_BENCH_HIP_TYPES names (a, b, …).
// Sizes follow the large buffer (from the memory the device reports), never a card's. The calls are written for any
// backend: the CPU runs each once in the tests, so they are known to be valid before a device times them.
internal abstract partial class DesktopTests
{
    private const string HipBenchTypesVariable = "IDRAK_BENCH_HIP_TYPES";

    // One call of the section: the values it reads, and the floating-point operations and bytes a value.
    private sealed record StoredCall(string Name, long Values, (double Flops, double Bytes) Cost, Action Run);

    // A layer of k inputs and n outputs, the row counts its product takes, experts, and a cache of heads.
    private sealed record StoredSizes(int Inputs, int Outputs, int[] Rows, int Experts, int Heads, int Capacity, int Steps, int Dim);

    private static IEnumerable<StoredCall> StoredCalls(Backend backend, BenchStorages on, ElementType type, StoredSizes size)
    {
        int k = type.RowValues(size.Inputs), n = size.Outputs, most = size.Rows.Max();
        double bytes = type.ByteCount(k) / (double)k;
        string Name(string what, string shape) => string.Create(CultureInfo.InvariantCulture, $"{type.Name}: {what}, {shape}");
        Storage weight = on.Rows(type, n, k);
        foreach (int m in size.Rows)
        {
            Storage x = on.Random(m * k), y = on.Random(m * n);
            yield return new(Name("product", $"{m} x {k} -> {n}"), (long)n * k, (2.0 * m, bytes), () => backend.StoredMatMul(x, weight, null, null, y, m, n, k, default));
        }

        Storage g = on.Random(most * n), dx = on.Random(most * k), wide = on.Random(n * k);
        yield return new(Name("the input's gradient", $"{most} x {n} -> {k}"), (long)n * k, (2.0 * most, bytes), () => backend.StoredMatMulTransposed(g, weight, null, null, dx, most, n, k, default));
        yield return new(Name("expanded to float32", $"{n} x {k}"), (long)n * k, (0, bytes + 4), () => backend.ExpandStored(weight, null, null, wide, n, k, default));

        int count = Math.Min(n, 512);
        Storage ids = on.Indices([.. Enumerable.Range(0, count).Select(i => (int)(i * 7919L % n))]), gathered = on.Random(count * k);
        yield return new(Name("rows gathered", $"{count} of {n} x {k}"), (long)count * k, (0, bytes + 4), () => backend.StoredGather(weight, null, null, ids, gathered, count, k, n, default));

        // Experts of eight rows each, every one the same weights: a mixture's step.
        const int Each = 8;
        int outputs = n / size.Experts, rows = Each * size.Experts;
        Storage offsets = on.Indices([.. Enumerable.Range(0, size.Experts + 1).Select(e => Each * e)]), xe = on.Random(rows * k), ye = on.Random(rows * outputs);
        var experts = Enumerable.Repeat((weight, (Storage?)null, (Storage?)null, (Storage?)null), size.Experts).ToArray();
        yield return new(Name("experts", $"{size.Experts} of {Each} rows, {k} -> {outputs}"), (long)size.Experts * outputs * k, (2.0 * Each, bytes),
            () => backend.ExpertStoredMatMul(xe, offsets, experts, ye, rows, k, outputs, default));
        if (type.Encoder is null)
        {
            yield break;                                                    // nothing is written in it
        }

        var (heads, capacity, steps, dim) = (size.Heads, size.Capacity, size.Steps, size.Dim);
        double cached = 4.0 * type.RowWords(dim) / dim;
        string cache = string.Create(CultureInfo.InvariantCulture, $"{heads} heads x {capacity} positions, head {dim}");
        Storage keys = on.Zeros(heads * capacity * type.RowWords(dim)), values = on.Zeros(heads * capacity * type.RowWords(dim)), source = on.Random(heads * steps * dim);
        Storage first = on.Of([(float)(capacity - steps)]), last = on.Of([(float)(capacity - 1)]);
        yield return new(Name("cache write", $"{steps} steps, {cache}"), (long)heads * steps * dim, (0, cached + 4),
            () => backend.KeyValueWriteStored(source, keys, first, heads, steps, capacity, dim, type));
        Storage floats = on.Random(heads * capacity * dim);
        yield return new(Name("cache expanded", cache), (long)heads * capacity * dim, (0, cached + 4), () => backend.KeyValueExpandStored(keys, floats, heads * capacity, dim, type));
        Storage q = on.Random(heads * steps * dim), attended = on.Random(heads * steps * dim);
        yield return new(Name("attention, a row a head", cache), (long)heads * capacity * dim, (4, 2 * cached),
            () => backend.AttentionStored(q, keys, values, last, attended, heads, 1, 1, capacity, dim, 0.088f, tiled: false, type));
        yield return new(Name($"attention, {steps} rows a head", cache), (long)heads * capacity * dim, (4.0 * steps, 2 * cached),
            () => backend.AttentionStored(q, keys, values, first, attended, heads, steps, steps, capacity, dim, 0.088f, tiled: true, type));
    }

    private static List<ElementType> HipBenchTypes(string? setting) =>
        setting is not { Length: > 0 } ? [.. ElementTypes.All.Where(t => t.Decoder is not null)]
            : [.. setting.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(name => ElementTypes.All.FirstOrDefault(t => t.Decoder is not null
                && t.Name.Equals(name, StringComparison.OrdinalIgnoreCase)) ?? throw new ArgumentException($"{HipBenchTypesVariable}: no registered type named '{name}' has a decoder."))];

    private static void BenchHipStored(HipBench b)
    {
        if (!BenchKernelSet(b))
        {
            return;
        }

        var hip = b.Hip;
        long before = Idrak.Abstraction.Operations.Kernels.HostCalls(hip);
        const int Inputs = 4096, Heads = 32, Dim = 128;
        int outputs = (int)Math.Clamp(b.LargeElements / (long)Inputs, 64, 4096) & -8;
        var size = new StoredSizes(Inputs, outputs, [1, 8, 64], 8, Heads, (int)Math.Clamp(b.LargeElements / (4L * Heads * Dim), 64, 4096), 16, Dim);
        using (var on = new BenchStorages(hip, new Random(10)))
        {
            Storage w = on.Random(Inputs * outputs);
            foreach (int m in size.Rows)
            {
                Storage x = on.Random(m * Inputs), y = on.Random(m * outputs);
                BenchOperation(b, string.Create(CultureInfo.InvariantCulture, $"float32 weights: product, {m} x {Inputs} -> {outputs}"), (long)Inputs * outputs, (2.0 * m, 4),
                    () => hip.MatMul(x, w, y, m, outputs, Inputs, false, false, 0f));
            }
        }

        foreach (var type in HipBenchTypes(Environment.GetEnvironmentVariable(HipBenchTypesVariable)))
        {
            using var on = new BenchStorages(hip, new Random(11));
            foreach (var call in StoredCalls(hip, on, type, size))
            {
                BenchOperation(b, call.Name, call.Values, call.Cost, call.Run);
            }
        }

        long host = Idrak.Abstraction.Operations.Kernels.HostCalls(hip) - before;
        b.Row("  (host fallbacks during the section)", host == 0 ? "none: every operation ran on its kernel" : $"{host} (SHOULD BE NONE)");
    }

    // The section's calls, each run once on the CPU at a small size: they are valid for every type before a device times them.
    private static void HipBenchStoredCalls(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HipBenchStoredCalls)))
        {
            return;
        }

        var size = new StoredSizes(Inputs: 256, Outputs: 16, Rows: [1, 3], Experts: 2, Heads: 2, Capacity: 8, Steps: 4, Dim: 32);
        var cpu = Device.Cpu.Backend;
        var types = HipBenchTypes(null);
        foreach (var type in types)
        {
            using var on = new BenchStorages(cpu, new Random(12));
            int calls = 0;
            foreach (var call in StoredCalls(cpu, on, type, size))
            {
                call.Run();
                Check(call.Values > 0 && call.Cost.Bytes > 0 && call.Name.StartsWith(type.Name, StringComparison.Ordinal), $"{call.Name}: {call.Values} values, {call.Cost}");
                calls++;
            }

            Check(calls == size.Rows.Length + 4 + (type.Encoder is null ? 0 : 4), $"{type.Name}: {calls} calls");
        }

        Check(types.Count > 1 && HipBenchTypes($"{types[1].Name}, {types[0].Name}").SequenceEqual([types[1], types[0]]), "IDRAK_BENCH_HIP_TYPES picks the types, in its order");
        string? refused = null;
        try
        {
            HipBenchTypes("no_such_type");
        }
        catch (ArgumentException e)
        {
            refused = e.Message;
        }

        Check(refused is not null && refused.Contains("'no_such_type'", StringComparison.Ordinal), $"an unknown type is refused by its name: {refused ?? "taken"}");
    }
}
