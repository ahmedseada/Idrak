// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Gpu.Cuda;

internal abstract partial class DesktopTests : Tests
{
    // dotnet run -c Release --project tests/Idrak.Tests -- --bench-stored [types]
    // One product [m, 4096] x [4096, 4096] a call over weights kept as stored, beside the float32 and the int4 / int8 packed
    // ones: microseconds a call on the device (calls queued back to back, then waited for), the weight's bytes on the device
    // and the most memory a call takes besides. Calls take turns over copies of the weights that pass twice the L2 cache, as
    // a model's layers do. "bits": whether the product equals the one over the same values as float32 weights, under the same
    // precision. A type is named as it is registered, or as the tests' made-up ones are. IDRAK_BENCH_ROWS: other row counts than 1 and 512; IDRAK_BENCH_SIZE: other sizes than 4096; IDRAK_BENCH_PRECISION: other precisions than float32,bfloat16 (float16, float8).
    internal static int BenchStored(string[] names)
    {
        if (!Device.IsCudaAvailable)
        {
            Console.WriteLine("needs a CUDA device");
            return 1;
        }

        var device = Device.Cuda();
        var backend = (CudaBackend)device.Backend;
        int size = int.TryParse(Environment.GetEnvironmentVariable("IDRAK_BENCH_SIZE"), out int asked) ? asked : 4096;
        int[] rows = Environment.GetEnvironmentVariable("IDRAK_BENCH_ROWS") is { Length: > 0 } list ? [.. list.Split(',').Select(int.Parse)] : [1, 512];
        string[] types = names.Length > 0 ? names : ["q4_0", "q4_k", "q8_0", "iq2_xxs", "made_up_17byte"];
        Console.WriteLine($"{device.Name}; [m, {size}] x [{size}, {size}]; the least of many runs, microseconds a call; weight MiB; peak MiB besides; first call (compiling) ms, and until its choice is measured");
        var random = new Random(5);
        var floats = new float[size * size];
        for (int i = 0; i < floats.Length; i++)
        {
            floats[i] = random.NextSingle() - 0.5f;
        }

        using var none = Autograd.NoGrad();
        void Row(string name, Func<(IDisposable Owner, long Bytes, Func<Tensor, Tensor> Product)> make, MatMulPrecision precision, float[]? values = null)
        {
            using var mode = MixedPrecision.Use(precision);
            var first = make();
            int copies = (int)Math.Clamp((2 * (long)backend.Limits.L2Bytes + first.Bytes - 1) / first.Bytes, 1, 16);
            var all = Enumerable.Range(0, copies).Select(i => i == 0 ? first : make()).ToArray();
            var line = new System.Text.StringBuilder($"{name,-22} {first.Bytes / 1048576.0,7:F1}");
            foreach (int m in rows)
            {
                using var x = Tensor.From([.. Enumerable.Range(0, m * size).Select(_ => random.NextSingle() - 0.5f)], [m, size], device);
                var watch = Stopwatch.StartNew();
                using (new TensorScope())
                {
                    first.Product(x);
                }

                device.Synchronize();
                double start = watch.Elapsed.TotalMilliseconds;
                // The calls after it, until the choice is measured: outside the memory and the times below.
                while (backend.StoredCandidatesCompiling)
                {
                    using var scope = new TensorScope();
                    first.Product(x);
                }

                using (new TensorScope())
                {
                    first.Product(x);
                }

                device.Synchronize();
                double settled = watch.Elapsed.TotalMilliseconds;
                backend.ResetPeakMemoryUsage();
                long before = backend.GetMemoryUsage().InUse, peakBesides;
                // The least of many short runs: another program on the GPU only ever makes one longer.
                double Best()
                {
                    int calls = m <= 16 ? 16 : 4;
                    double best = double.MaxValue;
                    for (int run = 0; run < (m <= 16 ? 200 : 25); run++)
                    {
                        device.Synchronize();
                        watch.Restart();
                        for (int i = 0; i < calls; i++)
                        {
                            using var scope = new TensorScope();
                            all[i % copies].Product(x);
                        }

                        device.Synchronize();
                        best = Math.Min(best, watch.Elapsed.TotalMilliseconds * 1000 / calls);
                    }

                    return best;
                }

                double best = Best();
                string bits = "";
                if (values is not null)
                {
                    // The float32 weights only for the comparison, after the memory was read.
                    long peak = backend.GetMemoryUsage().Peak;
                    using var plain = Tensor.Persistent(Transposed(values, size, size), [size, size], device);
                    using var scope = new TensorScope();
                    float[] a = x.MatMul(plain).ToArray(), b = first.Product(x).ToArray();
                    int differ = Enumerable.Range(0, a.Length).Count(i => BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]));
                    bits = differ == 0 ? " bits same" : $" bits differ in {differ} of {a.Length}, at most {Enumerable.Range(0, a.Length).Max(i => MathF.Abs(a[i] - b[i])) / a.Max(MathF.Abs):E1} of the largest";
                    peakBesides = peak - before;
                }
                else
                {
                    peakBesides = backend.GetMemoryUsage().Peak - before;
                }

                long inFloat32 = ElementTypes.Conversions;
                using (new TensorScope())
                {
                    first.Product(x);
                }

                if (ElementTypes.Conversions > inFloat32)
                {
                    bits += " (in float32)";
                }

                line.Append(CultureInfo.InvariantCulture, $" | m={m,-4} {best,9:F1} us {peakBesides / 1048576.0,6:F1} MiB {start,7:F0} ms, settled {settled,5:F0} ms{bits}");
                if (first.Owner is StoredWeight && Environment.GetEnvironmentVariable("IDRAK_BENCH_CHOICES") == "1")
                {
                    // Every way the product may be cut, for the choices that are measured.
                    if (m <= 16)
                    {
                        foreach (var (chains, stage) in new[] { (32, 0), (16, 0), (8, 0), (32, 512), (16, 512), (8, 512), (4, 512), (8, 256) }.Where(c => c.Item1 * Math.Min(8, m) <= 64))
                        {
                            CudaBackend.StoredFewCut = (chains, stage);
                            line.Append(CultureInfo.InvariantCulture, $" {chains}/{stage}:{Best():F1}");
                        }

                        CudaBackend.StoredFewCut = null;
                    }
                    else
                    {
                        foreach (var (r, c) in new[] { (32, 64), (32, 128), (64, 64), (64, 128), (128, 64), (128, 128) })
                        {
                            CudaBackend.StoredTileCut = (r, c);
                            line.Append(CultureInfo.InvariantCulture, $" {r}x{c}:{Best():F0}");
                        }

                        CudaBackend.StoredTileCut = null;
                        foreach (var (r, once) in new[] { (64, 0), (128, 0), (256, 0), (64, 1), (128, 1), (256, 1) })
                        {
                            CudaBackend.StoredTensorCut = (r, once);
                            line.Append(CultureInfo.InvariantCulture, $" t{r}/{once}:{Best():F0}");
                        }

                        CudaBackend.StoredTensorCut = null;
                    }
                }
            }

            Console.WriteLine(line);
            foreach (var (owner, _, _) in all)
            {
                owner.Dispose();
            }
        }

        foreach (var precision in MixedPrecision.TensorCoresUnavailable(device) is null ? new[] { MatMulPrecision.Float32, MatMulPrecision.BFloat16, MatMulPrecision.Float16, MatMulPrecision.Float8 } : [MatMulPrecision.Float32])
        {
            if (!(Environment.GetEnvironmentVariable("IDRAK_BENCH_PRECISION") is { Length: > 0 } only ? only : "float32,bfloat16").Split(',').Contains(precision.ToString(), StringComparer.OrdinalIgnoreCase))
            {
                continue;
            }

            Console.WriteLine($"products in {precision}");
            Row("float32", () =>
            {
                var w = Tensor.Persistent(floats, [size, size], device);
                return (w, (long)size * size * 4, x => x.MatMul(w));
            }, precision);
            Row("bfloat16", () =>
            {
                var w = BFloat16Weight.FromValues(floats, size, size, device);
                return (w, w.Bytes, w.MatMul);
            }, precision);
            Row("int4 packed", () =>
            {
                var w = Int4Weight.Quantize(floats, size, size, device);
                return (w, w.Bytes, w.MatMul);
            }, precision);
            Row("int8 packed", () =>
            {
                var w = Int8Weight.Quantize(floats, size, size, device);
                return (w, w.Bytes, w.MatMul);
            }, precision);
            foreach (string name in types)
            {
                var type = ElementTypes.All.Concat(MadeUpTypes()).Concat(OddBlocks()).First(t => t.Name == name);
                var (bytes, values) = RandomBlocks(type, size * size, random);
                var (count, compiled) = (backend.StoredKernelCount, backend.StoredCompileTime);
                Row(name, () =>
                {
                    var w = StoredWeight.FromStored(type, bytes, size, size, null, device);
                    return (w, w.Bytes, w.MatMul);
                }, precision, values);
                Console.WriteLine($"    {backend.StoredKernelCount - count} kernels compiled in {(backend.StoredCompileTime - compiled).TotalMilliseconds:F0} ms");
            }
        }

        return 0;
    }

    // dotnet run -c Release --project tests/Idrak.Tests -- --bench-stored-ops [types]
    // The operations beside the product, over what is kept as stored and over float32: attention over a key/value cache (one
    // step and a prompt), rows gathered, a matrix expanded, the input's gradient of a product, and experts' products.
    // Microseconds a call (the least of many runs of calls queued back to back), and the most memory a call takes besides
    // its operands and result. IDRAK_BENCH_OPS: only these parts (attention,gather,expand,gradient,experts,gated: experts' gated pairs, for a
    // stored type its two products and the activation);
    // IDRAK_BENCH_HEADS: other head sizes; IDRAK_BENCH_CAPACITY: other cache lengths than 2048.
    internal static int BenchStoredOperations(string[] names)
    {
        if (!Device.IsCudaAvailable)
        {
            Console.WriteLine("needs a CUDA device");
            return 1;
        }

        var device = Device.Cuda();
        var backend = (CudaBackend)device.Backend;
        string[] types = names.Length > 0 ? names : ["q4_0", "q4_k", "q8_0", "iq2_xxs", "made_up_17byte"];
        string[] parts = Environment.GetEnvironmentVariable("IDRAK_BENCH_OPS") is { Length: > 0 } some ? some.Split(',') : ["attention", "gather", "expand", "gradient", "experts", "gated"];
        int[] dims = Environment.GetEnvironmentVariable("IDRAK_BENCH_HEADS") is { Length: > 0 } heads ? [.. heads.Split(',').Select(int.Parse)] : [64, 128, 256, 512, 1024];
        var random = new Random(5);
        using var none = Autograd.NoGrad();
        ElementType Named(string name) => ElementTypes.All.Concat(MadeUpTypes()).Concat(OddBlocks()).First(t => t.Name == name);
        Console.WriteLine($"{device.Name}; the least of many runs, microseconds a call; peak MiB besides; first call ms");

        string Time(Action call)
        {
            device.Synchronize();
            var watch = Stopwatch.StartNew();
            call();
            device.Synchronize();
            double first = watch.Elapsed.TotalMilliseconds;
            while (backend.StoredCandidatesCompiling)
            {
                call();
            }

            call();
            device.Synchronize();
            backend.ResetPeakMemoryUsage();
            long before = backend.GetMemoryUsage().InUse;
            watch.Restart();
            call();
            device.Synchronize();
            double once = Math.Max(1, watch.Elapsed.TotalMilliseconds * 1000), best = double.MaxValue;
            int calls = (int)Math.Clamp(2000 / once, 2, 32), runs = (int)Math.Clamp(400_000 / (once * calls), 5, 200);
            for (int run = 0; run < runs; run++)
            {
                device.Synchronize();
                watch.Restart();
                for (int i = 0; i < calls; i++)
                {
                    call();
                }

                device.Synchronize();
                best = Math.Min(best, watch.Elapsed.TotalMilliseconds * 1000 / calls);
            }

            return string.Create(CultureInfo.InvariantCulture, $"{best,9:F1} us {(backend.GetMemoryUsage().Peak - before) / 1048576.0,6:F1} MiB {first,6:F0} ms");
        }

        if (parts.Contains("attention"))
        {
            const int Heads = 8;
            int Capacity = int.TryParse(Environment.GetEnvironmentVariable("IDRAK_BENCH_CAPACITY"), out int slots) ? slots : 2048;
            foreach (int dim in dims)
            {
                foreach (var (steps, Filled) in new[] { (1, Capacity / 2), (256, 256), (256, Capacity / 2) })
                {
                    Console.WriteLine($"attention: {Heads} heads of {dim}, {steps} step(s) at {Filled} of {Capacity} positions");
                    using var scope = new TensorScope();
                    Tensor q = Tensor.From(RandomFloats(random, Heads * steps * dim), [Heads, steps, dim], device), y = Tensor.Empty([Heads, steps, dim], device);
                    Tensor position = Tensor.From([(float)(Filled - steps)], [1], device), zero = Tensor.From([0f], [1], device);
                    Tensor k = Tensor.From(RandomFloats(random, Heads * Capacity * dim), [Heads, Capacity, dim], device), v = Tensor.From(RandomFloats(random, Heads * Capacity * dim), [Heads, Capacity, dim], device);
                    float scale = 1f / MathF.Sqrt(dim);
                    bool tiled = steps >= 8;
                    Console.WriteLine($"  {"float32",-16} {Time(() =>
                    {
                        if (tiled && dim <= backend.Capabilities.TiledAttentionHeadDim)
                        {
                            backend.AttentionTiled(q.Storage, k.Storage, v.Storage, position.Storage, y.Storage, null, Heads, steps, steps, Capacity, dim, scale, default);
                        }
                        else
                        {
                            backend.AttentionDecode(q.Storage, k.Storage, v.Storage, position.Storage, y.Storage, Heads, steps, steps, Capacity, dim, scale, default);
                        }
                    })}");
                    if (dim > 128)
                    {
                        // What heads past the kernels' sizes took: products over every slot, the unwritten ones masked out.
                        var mask = Tensor.From([.. Enumerable.Range(0, steps * Capacity).Select(i => i % Capacity <= Filled - steps + i / Capacity ? 0f : float.NegativeInfinity)], [steps, Capacity], device);
                        Console.WriteLine($"  {"float32 composed",-16} {Time(() =>
                        {
                            using var inner = new TensorScope();
                            q.MatMul(k, transposeB: true).ScaleMaskSoftmax(scale, mask).MatMul(v);
                        })}");
                    }

                    int half = (dim + 1) / 2, words = (dim + 3) / 4;
                    Tensor hk = Tensor.Empty([Heads, Capacity, half], device), hv = Tensor.Empty([Heads, Capacity, half], device);
                    backend.KeyValueWriteBFloat16(k.Storage, hk.Storage, zero.Storage, Heads, Capacity, Capacity, dim);
                    backend.KeyValueWriteBFloat16(v.Storage, hv.Storage, zero.Storage, Heads, Capacity, Capacity, dim);
                    Console.WriteLine($"  {"bfloat16",-16} {Time(() => backend.AttentionBFloat16(q.Storage, hk.Storage, hv.Storage, position.Storage, y.Storage, Heads, steps, steps, Capacity, dim, scale, tiled, default))}");
                    Tensor bk = Tensor.Empty([Heads, Capacity, words], device), bv = Tensor.Empty([Heads, Capacity, words], device), sk = Tensor.Empty([Heads, Capacity], device), sv = Tensor.Empty([Heads, Capacity], device);
                    backend.KeyValueWriteInt8(k.Storage, bk.Storage, sk.Storage, zero.Storage, Heads, Capacity, Capacity, dim);
                    backend.KeyValueWriteInt8(v.Storage, bv.Storage, sv.Storage, zero.Storage, Heads, Capacity, Capacity, dim);
                    Console.WriteLine($"  {"int8",-16} {Time(() => backend.AttentionInt8(q.Storage, bk.Storage, bv.Storage, sk.Storage, sv.Storage, position.Storage, y.Storage, Heads, steps, steps, Capacity, dim, scale, tiled, default))}");
                    foreach (var type in types.Select(Named))
                    {
                        Tensor tk = Tensor.From(CachedRows(type, Heads * Capacity, dim, random).Words, [Heads, Capacity, type.RowWords(dim)], device);
                        Tensor tv = Tensor.From(CachedRows(type, Heads * Capacity, dim, random).Words, [Heads, Capacity, type.RowWords(dim)], device);
                        Console.WriteLine($"  {type.Name,-16} {Time(() => backend.AttentionStored(q.Storage, tk.Storage, tv.Storage, position.Storage, y.Storage, Heads, steps, steps, Capacity, dim, scale, tiled, type, default))}");
                        if (Environment.GetEnvironmentVariable("IDRAK_BENCH_CHOICES") == "1" && tiled)
                        {
                            foreach (var cut in new[] { (4, 4, true), (8, 2, true), (8, 4, true), (16, 1, true), (16, 2, true), (8, 4, false), (16, 2, false), (16, 4, false), (32, 2, false) })
                            {
                                CudaBackend.WideAttentionCut = cut;
                                try
                                {
                                    Console.WriteLine($"    {cut,-14} {Time(() => backend.AttentionStored(q.Storage, tk.Storage, tv.Storage, position.Storage, y.Storage, Heads, steps, steps, Capacity, dim, scale, tiled, type, default))}");
                                }
                                catch (Exception e)
                                {
                                    Console.WriteLine($"    {cut,-14} {e.Message.Split('\n')[0]}");
                                }
                            }

                            CudaBackend.WideAttentionCut = null;
                        }
                    }
                }
            }
        }

        if (!parts.Any(p => p is "gather" or "expand" or "gradient" or "experts" or "gated"))
        {
            return 0;
        }

        const int Size = 4096, Few = 512, Experts = 8, ExpertInputs = 2048, ExpertOutputs = 1024;
        var floats = RandomFloats(random, Size * Size);
        Tensor plain = Tensor.Persistent(floats, [Size, Size], device), taken = Tensor.Persistent(new float[Few * Size], [Few, Size], device), whole = Tensor.Persistent(new float[Size * Size], [Size, Size], device);
        Tensor ids = Tensor.Indices([.. Enumerable.Range(0, Few).Select(_ => random.Next(Size))], device), g = Tensor.From(RandomFloats(random, Few * Size), [Few, Size], device);
        int expertBytes = ExpertInputs * ExpertOutputs;
        void Rows(string name, ElementType? type, BFloat16Weight? packed)
        {
            using var stored = type is null ? null : StoredWeight.FromStored(type, RandomBlocks(type, Size * Size, random).Bytes, Size, Size, null, device);
            var weight = stored?.StoredValues.Storage;
            var line = new System.Text.StringBuilder($"{name,-16}");
            if (parts.Contains("gather"))
            {
                line.Append(" | gather ").Append(Time(() =>
                {
                    if (weight is not null)
                    {
                        backend.StoredGather(weight, null, null, ids.Storage, taken.Storage, Few, Size, Size, default);
                    }
                    else if (packed is not null)
                    {
                        backend.GatherBFloat16(packed.Packed.Storage, ids.Storage, taken.Storage, Few, Size, Size);
                    }
                    else
                    {
                        backend.Gather(plain.Storage, ids.Storage, taken.Storage, Few, Size, Size);
                    }
                }));
            }

            if (parts.Contains("expand") && (weight is not null || packed is not null))
            {
                line.Append(" | expand ").Append(Time(() =>
                {
                    if (weight is not null)
                    {
                        backend.ExpandStored(weight, null, null, whole.Storage, Size, Size, default);
                    }
                    else
                    {
                        backend.BFloat16Dequantize(packed!.Packed.Storage, whole.Storage, Size, Size);
                    }
                }));
            }

            if (parts.Contains("gradient") && packed is null)
            {
                line.Append(" | gradient ").Append(Time(() =>
                {
                    if (weight is not null)
                    {
                        backend.StoredMatMulTransposed(g.Storage, weight, null, null, taken.Storage, Few, Size, Size, default);
                    }
                    else
                    {
                        backend.BatchedMatMul(g.Storage, plain.Storage, taken.Storage, 1, Few, Size, Size, false, true, 1f);
                    }
                }));
            }

            if ((parts.Contains("experts") || parts.Contains("gated")) && packed is null)
            {
                // The experts' weights, and for gated pairs as many up weights after them.
                int matrices = parts.Contains("gated") ? 2 * Experts : Experts;
                var held = Enumerable.Range(0, matrices).Select(_ => type is null ? null
                    : StoredWeight.FromStored(type, RandomBlocks(type, expertBytes, random).Bytes, ExpertInputs, ExpertOutputs, null, device)).ToArray();
                var dense = Enumerable.Range(0, matrices).Select(_ => type is null ? Tensor.Persistent(floats.AsSpan(0, expertBytes).ToArray(), [ExpertInputs, ExpertOutputs], device) : null).ToArray();
                foreach (int rows in new[] { 8, 512 })
                {
                    using var scope = new TensorScope();
                    Tensor x = Tensor.From(RandomFloats(random, rows * ExpertInputs), [rows, ExpertInputs], device), y = Tensor.Zeros([rows, ExpertOutputs], device);
                    var offsets = Tensor.Indices([.. Enumerable.Range(0, Experts + 1).Select(e => e * rows / Experts)], device);
                    void Call()
                    {
                        if (type is null)
                        {
                            backend.ExpertMatMul(x.Storage, offsets.Storage, [.. dense.Take(Experts).Select(d => (d!.Storage, (Storage?)null))], y.Storage, rows, ExpertInputs, ExpertOutputs);
                        }
                        else
                        {
                            backend.ExpertStoredMatMul(x.Storage, offsets.Storage, [.. held.Take(Experts).Select(h => (h!.StoredValues.Storage, (Storage?)null, (Storage?)null, (Storage?)null))], y.Storage,
                                rows, ExpertInputs, ExpertOutputs, default);
                        }
                    }

                    if (parts.Contains("gated"))
                    {
                        Tensor gate = Tensor.Zeros([rows, ExpertOutputs], device), up = Tensor.Zeros([rows, ExpertOutputs], device);
                        void Gated()
                        {
                            if (type is null)
                            {
                                backend.ExpertGatedPair(x.Storage, offsets.Storage, [.. dense.Take(Experts).Select((d, e) => (d!.Storage, (Storage?)null, dense[Experts + e]!.Storage, (Storage?)null))], y.Storage,
                                    rows, ExpertInputs, ExpertOutputs, 0);
                                return;
                            }

                            foreach (var (to, from) in new[] { (gate, 0), (up, Experts) })
                            {
                                backend.ExpertStoredMatMul(x.Storage, offsets.Storage, [.. held.Skip(from).Take(Experts).Select(h => (h!.StoredValues.Storage, (Storage?)null, (Storage?)null, (Storage?)null))],
                                    to.Storage, rows, ExpertInputs, ExpertOutputs, default);
                            }

                            backend.GatedActivation(gate.Storage, up.Storage, y.Storage, rows * ExpertOutputs, 0);
                        }

                        line.Append(CultureInfo.InvariantCulture, $" | gated, {rows} rows ").Append(Time(Gated));
                    }

                    if (!parts.Contains("experts"))
                    {
                        continue;
                    }

                    line.Append(CultureInfo.InvariantCulture, $" | experts, {rows} rows ").Append(Time(Call));
                    if (type is not null && rows > Experts && Environment.GetEnvironmentVariable("IDRAK_BENCH_CHOICES") == "1")
                    {
                        int usual = CudaBackend.StoredExpertRows;
                        foreach (int together in new[] { 2, 4, 8, 16 })
                        {
                            CudaBackend.StoredExpertRows = together;
                            line.Append(CultureInfo.InvariantCulture, $" [{together}: {Time(Call)}]");
                        }

                        CudaBackend.StoredExpertRows = usual;
                    }
                }

                foreach (var owner in held.Cast<IDisposable?>().Concat(dense))
                {
                    owner?.Dispose();
                }
            }

            Console.WriteLine(line);
        }

        Console.WriteLine($"gather: {Few} rows of [{Size}, {Size}]; expand: [{Size}, {Size}]; gradient: [{Few}, {Size}] through [{Size}, {Size}]; experts: {Experts} of [{ExpertInputs}, {ExpertOutputs}]");
        Rows("float32", null, null);
        using (var bfloat16 = BFloat16Weight.FromValues(floats, Size, Size, device))
        {
            Rows("bfloat16", null, bfloat16);
        }

        foreach (string name in types)
        {
            Rows(name, Named(name), null);
        }

        return 0;
    }
}
