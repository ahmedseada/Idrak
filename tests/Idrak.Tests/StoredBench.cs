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
    // precision. A type is named as it is registered, or as the tests' made-up ones are. IDRAK_BENCH_ROWS: other row counts than 1 and 512; IDRAK_BENCH_SIZE: other sizes than 4096.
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
        Console.WriteLine($"{device.Name}; [m, {size}] x [{size}, {size}]; the least of many runs, microseconds a call; weight MiB; peak MiB besides; first call (compiling, measuring) ms");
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

                line.Append(CultureInfo.InvariantCulture, $" | m={m,-4} {best,9:F1} us {peakBesides / 1048576.0,6:F1} MiB {start,7:F0} ms{bits}");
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
                    }
                }
            }

            Console.WriteLine(line);
            foreach (var (owner, _, _) in all)
            {
                owner.Dispose();
            }
        }

        foreach (var precision in MixedPrecision.TensorCoresUnavailable(device) is null ? new[] { MatMulPrecision.Float32, MatMulPrecision.BFloat16 } : [MatMulPrecision.Float32])
        {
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
}
