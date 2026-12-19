// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Data;
using Idrak.Datasets;
using Idrak.Layers;
using Idrak.Training;

// The basic group (gradients, optimizers, loaders, the trainer) and the helpers every group uses: Check, AssertClose,
// GradCheck, RandomArray and Skip.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] Basic =
    [
        ("matmul and Conv2d with more rows than one CUDA grid holds (row blocks, transposed A)", MatMulManyRows),
        ("gradient: sigmoid, sum", d => GradCheck(d, [3, 4], x => x.Sigmoid().Sum())),
        ("gradient: tanh, mean", d => GradCheck(d, [5, 3], x => x.Tanh().Mean())),
        ("gradient: relu, square", d => GradCheck(d, [4, 4], x => (x.Relu() + x.Square()).Sum(), avoidZero: true)),
        ("gradient: mul, sub, scalar ops", d => GradCheck(d, [2, 6], x => ((x * x) - (2f * x) + 1f - (x / 4f)).Mean() * 3f)),
        ("gradient: matmul left and right", GradMatMul),
        ("gradient: bias broadcast, reshape", GradBias),
        ("gradient: mean squared error", GradMse),
        ("backward accumulates and ZeroGrad resets", Accumulation),
        ("optimizers minimise a quadratic", Optimizers),
        ("save and load round-trip", SaveLoad),
        ("module files: old .ikw files load (int8 layers with a scale an output, 4-bit layers with a scale per 32 inputs and a partial last group, bfloat16 layers and tables, float16 values) into stored types holding the old decode's values bit for bit, a forward pass as float64's; IKW6 keeps each tensor in its own type (float16, int8 rows, bfloat16, float32) through a save and load", ModuleFilesOldAndTyped),
        ("tensor scope releases intermediates", Scope),
        ("gradient: abs", d => GradCheck(d, [3, 5], x => x.Abs().Mean(), avoidZero: true)),
        ("gradient: dropout (fixed mask)", d => GradCheck(d, [4, 8], x => x.Dropout(0.3f, 1234).Tanh().Sum())),
        ("dropout drops the right fraction and matches the CPU mask", DropoutBehaviour),
        ("csv parsing, split and scalers", CsvAndScalers),
        ("data loader covers every sample (with prefetch)", LoaderCoverage),
        ("trainer fits a noisy linear function", TrainerLearns),
        ("telemetry hooks receive events only when subscribed", TelemetryHooks),
        ("memory limit is enforced", MemoryLimit),
        ("single-threaded CPU matches multi-threaded", ThreadBudget),
        ("prediction does not leak memory", PredictionMemory),
    ];

    internal static void DropoutBehaviour(Device device)
    {
        const int N = 100_000;
        using var ones = Tensor.Ones([N], device);
        var y = ones.Dropout(0.25f, 99).ToArray();
        int kept = y.Count(v => v != 0f);
        Check(Math.Abs(kept / (double)N - 0.75) < 0.01, $"kept fraction {kept / (double)N:F4}, expected 0.75");
        Check(y.Where(v => v != 0f).All(v => MathF.Abs(v - 1f / 0.75f) < 1e-5f), "survivors must be scaled by 1/(1-p)");
        using var cpuOnes = Tensor.Ones([N], Device.Cpu);
        var cpu = cpuOnes.Dropout(0.25f, 99).ToArray();
        Check(cpu.SequenceEqual(y), "the dropout mask must be identical on every device");
        for (int i = 0; i < N; i++)
        {
            // The vectorized kernels must reproduce the scalar reference hash exactly.
            Check((y[i] != 0f) == Idrak.Abstraction.Devices.DropoutMask.Keep(99, (uint)i, 0.25f), $"dropout mask differs from the reference at {i}");
        }

        var layer = new Dropout(0.5f);
        layer.Eval();
        using var x = Tensor.From([1f, 2f, 3f], device);
        Check(ReferenceEquals(layer.Forward(x), x), "dropout must be the identity in evaluation mode");
    }

    internal static void CsvAndScalers(Device device)
    {
        const string csv = """
            id,size,rooms,price
            1,100,2,200.5
            2,150,3,"310"

            3,80,1,150
            4,120,2,260
            """;
        var data = Dataset.ParseCsv(csv, new CsvOptions { TargetColumns = ["price"], IgnoreColumns = ["id"] });
        Check(data.Count == 4 && data.FeatureCount == 2 && data.TargetCount == 1, $"parsed {data}");
        Check(data.FeatureNames.SequenceEqual(["size", "rooms"]), "feature names");
        AssertClose([150f, 3f], data.GetFeatures(1).ToArray(), 0, "row 2 features");
        AssertClose([310f], data.GetTargets(1).ToArray(), 0, "quoted target");

        var (train, test) = data.Split(0.5, seed: 3);
        Check(train.Count == 2 && test.Count == 2, "split sizes");

        var scaler = StandardScaler.FitFeatures(data);
        var scaled = data.Scale(scaler);
        var column0 = Enumerable.Range(0, 4).Select(i => scaled.GetFeatures(i)[0]).ToArray();
        AssertClose([0f], [column0.Average()], 1e-5f, "scaled mean");
        var restored = scaled.Features.ToArray();
        scaler.InverseTransform(restored, 2);
        AssertClose(data.Features.ToArray(), restored, 1e-5f, "inverse transform");

        try
        {
            Dataset.ParseCsv("a,b\n1,x\n", new CsvOptions { TargetColumns = ["b"] });
            throw new Exception("bad number accepted");
        }
        catch (FormatException ex) when (ex.Message.Contains("line 2"))
        {
        }

        // Lines end at \r\n or \n, and in files also at a lone \r (as File.ReadAllLines); errors count lines so.
        try
        {
            Dataset.ParseCsv("a,b\r\n1,2\n\r\n3,x\r\n", new CsvOptions { TargetColumns = ["b"] });
            throw new Exception("bad number accepted");
        }
        catch (FormatException ex) when (ex.Message.Contains("line 4"))
        {
        }

        string file = Path.Combine(Path.GetTempPath(), $"idrak-csv-{Guid.NewGuid():N}.csv");
        try
        {
            File.WriteAllText(file, "﻿a,b\r1,2\r\n\r\n 3 ,\"4\"\r");
            var loaded = Dataset.LoadCsv(file, new CsvOptions { TargetColumns = ["b"] });
            Check(loaded.Count == 2 && loaded.FeatureNames.SequenceEqual(["a"]), $"csv file with lone \\r line breaks: {loaded}");
            AssertClose([1f, 3f], [loaded.GetFeatures(0)[0], loaded.GetFeatures(1)[0]], 0, "csv file features");
            AssertClose([2f, 4f], [loaded.GetTargets(0)[0], loaded.GetTargets(1)[0]], 0, "csv file targets");
            File.WriteAllText(file, "a,b\r1,2\r\r3,x");
            Dataset.LoadCsv(file, new CsvOptions { TargetColumns = ["b"] });
            throw new Exception("bad number accepted");
        }
        catch (FormatException ex) when (ex.Message.Contains("line 4"))
        {
        }
        finally
        {
            File.Delete(file);
        }
    }

    internal static void LoaderCoverage(Device device)
    {
        // 3,000 rows x 20 columns at batch 1,000 is large enough to use the background prefetch path.
        const int Rows = 3_001, Cols = 20;
        var features = new float[Rows, Cols];
        var targets = new float[Rows, 1];
        for (int i = 0; i < Rows; i++)
        {
            features[i, 0] = i;
            targets[i, 0] = i;
        }

        var loader = new DataLoader(Dataset.FromArrays(features, targets), batchSize: 1_000, shuffle: true, device: device, seed: 5);
        Check(loader.BatchCount == 4, "batch count");
        for (int epoch = 0; epoch < 2; epoch++)
        {
            var seen = new List<float>();
            foreach (var batch in loader)
            {
                using (batch)
                {
                    var x = batch.Features.ToArray();
                    var y = batch.Targets.ToArray();
                    for (int r = 0; r < batch.Size; r++)
                    {
                        Check(x[r * Cols] == y[r], "features and targets must stay aligned");
                        seen.Add(y[r]);
                    }
                }
            }

            seen.Sort();
            Check(seen.SequenceEqual(Enumerable.Range(0, Rows).Select(i => (float)i)), "every sample exactly once per epoch");
        }
    }

    internal static void TrainerLearns(Device device)
    {
        var random = new Random(8);
        const int N = 512;
        var x = new float[N, 3];
        var y = new float[N, 1];
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                x[i, j] = random.NextSingle() * 2 - 1;
            }

            y[i, 0] = 2 * x[i, 0] - 3 * x[i, 1] + 0.5f * x[i, 2] + 1 + (random.NextSingle() - 0.5f) * 0.01f;
        }

        var (train, test) = Dataset.FromArrays(x, y).Split(0.8, seed: 1);
        using var model = new Sequential { new Linear(3, 1, device: device, random: random) };
        using var optimizer = new Adam(model.Parameters(), 0.05f);
        var trainer = new Trainer(model, optimizer, Losses.MeanSquaredError) { Metrics = { Metric.RootMeanSquaredError } };
        var history = trainer.Fit(new DataLoader(train, 32, shuffle: true, device: device, seed: 2), epochs: 60,
            validation: new DataLoader(test, 128, device: device));
        var result = trainer.Evaluate(new DataLoader(test, 128, device: device));
        Check(result.Metrics["rmse"] < 0.02, $"test rmse {result.Metrics["rmse"]:F4}");
        Check(history.Epochs.Count == 60 && history.BestEpoch > 0, "history");
        var predictions = trainer.Predict(test);
        var report = RegressionReport.Compute(predictions.Cast<float>().ToArray(), test.Targets);
        Check(report.RSquared > 0.999, $"R² {report.RSquared:F5}");
    }

    internal sealed class CountingHook(TelemetryLevel levels) : ITelemetryHook
    {
        public TelemetryLevel Levels => levels;
        public int Started, Batches, Epochs, Completed, Layers, Operations, Inferences;
        public double LastEpochLoss;

        public void OnTrainingStarted(in TrainingStarted e) => Started++;
        public void OnBatchCompleted(in BatchCompleted e) => Batches++;
        public void OnEpochCompleted(in EpochCompleted e)
        {
            Epochs++;
            LastEpochLoss = e.Loss;
        }

        public void OnTrainingCompleted(in TrainingCompleted e) => Completed++;
        public void OnLayerForward(in LayerForward e) => Layers++;
        public void OnOperation(in OperationCompleted e) => Operations++;
        public void OnInference(in InferenceCompleted e) => Inferences++;
    }

    internal static void TelemetryHooks(Device device)
    {
        var data = Dataset.FromArrays(new float[,] { { 0 }, { 1 }, { 2 }, { 3 } }, new float[,] { { 0 }, { 2 }, { 4 }, { 6 } });
        using var model = new Sequential { new Linear(1, 4, device: device), new Tanh(), new Linear(4, 1, device: device) };
        using var optimizer = new Sgd(model.Parameters(), 0.01f);
        var trainer = new Trainer(model, optimizer, Losses.MeanSquaredError);
        var loader = new DataLoader(data, 2, device: device);

        var hook = new CountingHook(TelemetryLevel.All);
        using (Telemetry.Subscribe(hook))
        {
            Check(Telemetry.IsEnabled(TelemetryLevel.Operations), "levels should be active while subscribed");
            trainer.Fit(loader, epochs: 3);
            using var input = Tensor.From(new float[,] { { 1 } }, device);
            using var output = model.Predict(input);
        }

        Check(hook.Started == 1 && hook.Completed == 1, "start/complete events");
        Check(hook.Epochs == 3 && hook.Batches == 6, $"epochs {hook.Epochs}, batches {hook.Batches}");
        Check(hook.Layers >= 3 * 2 * 4, $"layer events {hook.Layers}");
        Check(hook.Operations > 0 && hook.Inferences == 1, "operation and inference events");
        Check(double.IsFinite(hook.LastEpochLoss), "epoch loss");

        int before = hook.Epochs;
        Check(Telemetry.ActiveLevels == TelemetryLevel.None, "no levels after unsubscribing");
        trainer.Fit(loader, epochs: 1);
        Check(hook.Epochs == before, "no events after unsubscribing");
    }

    internal static void MemoryLimit(Device device)
    {
        bool gpu = device.IsGpu;
        long? old = gpu ? ComputeResources.GpuMemoryLimit : ComputeResources.CpuMemoryLimit;
        long inUse = ComputeResources.GetMemoryUsage(device).InUse;
        try
        {
            long limit = inUse + 1_000_000;
            if (gpu) ComputeResources.GpuMemoryLimit = limit; else ComputeResources.CpuMemoryLimit = limit;
            using (var small = Tensor.Zeros([1000], device))
            {
            }

            try
            {
                using var big = Tensor.Zeros([1_000_000], device);
                throw new Exception("allocation over the limit succeeded");
            }
            catch (ResourceLimitExceededException)
            {
            }
        }
        finally
        {
            if (gpu) ComputeResources.GpuMemoryLimit = old; else ComputeResources.CpuMemoryLimit = old;
        }
    }

    internal static void ThreadBudget(Device device)
    {
        var random = new Random(9);
        using var a = Tensor.From(RandomArray(random, 300 * 200), [300, 200], device);
        using var b = Tensor.From(RandomArray(random, 200 * 100), [200, 100], device);
        using var big = Tensor.From(RandomArray(random, 200_000), device);
        var parallelProduct = a.MatMul(b).ToArray();
        var parallelTanh = big.Tanh().ToArray();
        int old = ComputeResources.MaxCpuThreads;
        try
        {
            ComputeResources.MaxCpuThreads = 1;
            AssertClose(parallelProduct, a.MatMul(b).ToArray(), 1e-6f, "matmul with 1 thread");
            AssertClose(parallelTanh, big.Tanh().ToArray(), 0, "tanh with 1 thread");
        }
        finally
        {
            ComputeResources.MaxCpuThreads = old;
        }
    }

    internal static void PredictionMemory(Device device)
    {
        using var model = new Sequential { new Linear(8, 64, device: device), new ReLU(), new Linear(64, 1, device: device) };
        using var x = Tensor.Ones([128, 8], device);
        long before = ComputeResources.GetMemoryUsage(device).InUse;
        for (int i = 0; i < 5; i++)
        {
            model.Predict(x).Dispose();
        }

        long after = ComputeResources.GetMemoryUsage(device).InUse;
        Check(after == before, $"in-use memory grew from {before} to {after} bytes");
    }

    // 1.1 million rows: more than 65,535 blocks of the 16-row tile, the grid's y limit on CUDA devices. A Conv2d's im2col
    // product over 10,000 MNIST images has 7.8 million (it failed with CUDA_ERROR_INVALID_VALUE).
    internal static void MatMulManyRows(Device device)
    {
        var random = new Random(4);
        const int m = 1_100_000;
        foreach (var (n, k) in new[] { (32, 9), (64, 9) })
        {
            var a = RandomArray(random, m * k);
            var b = RandomArray(random, k * n);
            var c = RandomArray(random, m * n);
            int[] rows = [0, 1, 1_048_559, 1_048_560, 1_048_561, m - 1, .. Enumerable.Range(0, 40).Select(i => i * 27_449 + 3)];
            foreach (bool ta in new[] { false, true })
            {
                foreach (bool tb in new[] { false, true })
                {
                    foreach (float beta in new[] { 0f, 1f })
                    {
                        using var ta_ = Tensor.From(a, device);
                        using var tb_ = Tensor.From(b, device);
                        using var tc = Tensor.From(c, device);
                        device.Backend.MatMul(ta_.Storage, tb_.Storage, tc.Storage, m, n, k, ta, tb, beta);
                        var actual = tc.ToArray();
                        foreach (int i in rows)
                        {
                            var expected = new float[n];
                            for (int j = 0; j < n; j++)
                            {
                                double acc = 0;
                                for (int p = 0; p < k; p++)
                                {
                                    acc += (double)a[ta ? p * m + i : i * k + p] * b[tb ? j * k + p : p * n + j];
                                }

                                expected[j] = (float)(acc + beta * c[i * n + j]);
                            }

                            AssertClose(expected, actual.AsSpan(i * n, n).ToArray(), 1e-4f, $"matmul row {i} of m={m} n={n} k={k} transA={ta} transB={tb} beta={beta}");
                        }
                    }
                }
            }
        }

        // The same through a convolution: 1,400 images of 28 x 28 are 1.1 million im2col rows; they must match the
        // images predicted 100 at a time.
        using var conv = Network.Image(1, 28, 28).OnDevice(device).Seed(5).Conv2d(32, 3, padding: 1).Build();
        var pixels = RandomArray(random, 1400 * 28 * 28);
        using var all = Tensor.From(pixels, [1400, 1, 28, 28], device);
        using var whole = conv.Predict(all);
        var wholeValues = whole.ToArray();
        int per = 32 * 28 * 28;
        foreach (int start in new[] { 0, 600, 1300 })
        {
            using var part = Tensor.From(pixels.AsSpan(start * 28 * 28, 100 * 28 * 28).ToArray(), [100, 1, 28, 28], device);
            using var partOut = conv.Predict(part);
            AssertClose(partOut.ToArray(), wholeValues.AsSpan(start * per, 100 * per).ToArray(), 1e-4f, $"Conv2d images {start}-{start + 99}");
        }
    }

    internal static void GradMatMul(Device device)
    {
        var random = new Random(4);
        using var w = Tensor.From(RandomArray(random, 4 * 3), [4, 3], device);
        using var v = Tensor.From(RandomArray(random, 5 * 4), [5, 4], device);
        GradCheck(device, [5, 4], x => x.MatMul(w).Tanh().Sum());
        GradCheck(device, [4, 3], x => v.MatMul(x).Sigmoid().Mean());
    }

    internal static void GradBias(Device device)
    {
        var random = new Random(5);
        using var input = Tensor.From(RandomArray(random, 6 * 3), [6, 3], device);
        GradCheck(device, [3], b => (input + b).Tanh().Sum());
        GradCheck(device, [6, 3], x => x.Reshape(2, 9).Square().Sum());
    }

    internal static void GradMse(Device device)
    {
        var random = new Random(6);
        using var target = Tensor.From(RandomArray(random, 8), [4, 2], device);
        GradCheck(device, [4, 2], x => Losses.MeanSquaredError(x.Sigmoid(), target));
    }

    internal static void Accumulation(Device device)
    {
        using var x = Tensor.From([1f, 2f, 3f], device, requiresGrad: true);
        (x * x).Sum().Backward();
        (x * x).Sum().Backward();
        AssertClose([4f, 8f, 12f], x.Grad!.ToArray(), 1e-6f, "accumulated gradient");
        x.ZeroGrad();
        AssertClose([0f, 0f, 0f], x.Grad!.ToArray(), 0, "zeroed gradient");
        using (Autograd.NoGrad())
        {
            Check(!(x * x).RequiresGrad, "NoGrad should stop recording");
        }
    }

    internal static void Optimizers(Device device)
    {
        foreach (var make in new Func<IEnumerable<Tensor>, Optimizer>[]
        {
            p => new Sgd(p, 0.1f),
            p => new Sgd(p, 0.05f, momentum: 0.9f),
            p => new Adam(p, 0.1f),
        })
        {
            using var x = Tensor.From([5f, -3f, 2f, 7f, -1f, 4f, 0.5f, -6f, 9f], device, requiresGrad: true);
            using var optimizer = make([x]);
            for (int i = 0; i < 300; i++)
            {
                using var scope = new TensorScope();
                optimizer.ZeroGrad();
                (x - 1f).Square().Sum().Backward();
                optimizer.Step();
            }

            AssertClose(Enumerable.Repeat(1f, 9).ToArray(), x.ToArray(), 1e-2f, optimizer.GetType().Name);
        }
    }

    internal static void SaveLoad(Device device)
    {
        string path = Path.GetTempFileName();
        try
        {
            using var a = new Sequential { new Linear(3, 5, device: device), new Tanh(), new Linear(5, 2, device: device) };
            using var b = new Sequential { new Linear(3, 5, device: device), new Tanh(), new Linear(5, 2, device: device) };
            a.Save(path);
            b.Load(path);
            foreach (var (pa, pb) in a.Parameters().Zip(b.Parameters()))
            {
                AssertClose(pa.ToArray(), pb.ToArray(), 0, "loaded parameter");
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    // A weights file as Idrak once wrote it: the magic, the packed layers' lists, then each tensor's shape, old format byte
    // and bytes.
    private static byte[] OldWeightsFile(uint magic, int[][] lists, IEnumerable<(int[] Shape, byte Format, byte[] Bytes)> tensors)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write(magic);
        foreach (var list in lists)
        {
            writer.Write(list.Length);
            foreach (int index in list)
            {
                writer.Write(index);
            }
        }

        var all = tensors.ToList();
        writer.Write(all.Count);
        foreach (var (shape, format, bytes) in all)
        {
            writer.Write(shape.Length);
            foreach (int d in shape)
            {
                writer.Write(d);
            }

            if (magic != 0x3257_4B49)
            {
                writer.Write(format);
            }

            writer.Write(bytes);
        }

        writer.Flush();
        return stream.ToArray();
    }

    internal static void ModuleFilesOldAndTyped(Device device)
    {
        string folder = TempFolder("module-files");
        try
        {
            var random = new Random(31);
            float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
            static byte[] Bytes(ReadOnlySpan<float> values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values).ToArray();
            static bool Same(float a, float b) => BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b);

            // A forward pass against float64's x · W + b, W [k, n] given by w(kk, j) (the old decode's float32 values).
            void Forward(Linear layer, Func<int, int, float> w, float[] bias, string what)
            {
                int k = layer.InFeatures, n = layer.OutFeatures, rows = 3;
                float[] x = Values(rows * k);
                float[] y;
                using (Autograd.NoGrad())
                using (var input = Tensor.From(x, [rows, k], device))
                {
                    y = layer.Forward(input).ToArray();
                }

                double worst = 0;
                for (int r = 0; r < rows; r++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        double sum = bias[j];
                        for (int kk = 0; kk < k; kk++)
                        {
                            sum += (double)x[r * k + kk] * w(kk, j);
                        }

                        worst = Math.Max(worst, Math.Abs(y[r * n + j] - sum) / Math.Max(1, Math.Abs(sum)));
                    }
                }

                Check(worst < 1e-5, $"{what}: a forward pass within 1e-5 of float64's ({worst:G3})");
            }

            // An int8 layer (IKW3): W [k, n] as signed bytes, each input's row padded to 4, a scale for each output.
            {
                const int k = 8, n = 6, stride = (n + 3) / 4 * 4;
                var codes = new sbyte[k * stride];
                for (int kk = 0; kk < k; kk++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        codes[kk * stride + j] = (sbyte)random.Next(-127, 128);
                    }
                }

                float[] scales = [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 0.05f + 0.01f)], bias = Values(n);
                float Old(int kk, int j) => codes[kk * stride + j] * scales[j];
                string path = Path.Combine(folder, "int8.ikw");
                File.WriteAllBytes(path, OldWeightsFile(0x3357_4B49, [[0]], [([n], 0, Bytes(bias)), ([k * stride / 4], 0, [.. codes.Select(c => (byte)c)]), ([n], 0, Bytes(scales))]));
                using var model = new Sequential { new Linear(k, n, device: device) };
                model.Load(path);
                var linear = (Linear)model[0];
                float[] kept = linear.Stored!.ToArray();
                bool exact = Enumerable.Range(0, n).All(j => Enumerable.Range(0, k).All(kk => Same(kept[j * k + kk], Old(kk, j))));
                Check(linear.Stored.Type.Name == Idrak.Abstraction.Types.I8.Type.ForRow(k).Name && exact && linear.Bias!.ToArray().SequenceEqual(bias),
                    $"int8: {linear.Stored.Type.Name}, the old decode's values bit for bit: {exact}");
                Forward(linear, Old, bias, "int8");
            }

            // A 4-bit layer (IKW5): signed nibbles, eight outputs a word, each input's row ⌈n / 8⌉ words; a scale for each 32
            // inputs of an output (40 inputs: a partial last group, so a scale for each 8 here, each old one repeated).
            {
                const int k = 40, n = 10, perRow = (n + 7) / 8, groups = (k + 31) / 32;
                var words = new uint[k * perRow];
                var nibbles = new int[k, n];
                for (int kk = 0; kk < k; kk++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        nibbles[kk, j] = random.Next(-8, 8);
                        words[kk * perRow + (j >> 3)] |= (uint)(nibbles[kk, j] & 0xF) << (4 * (j & 7));
                    }
                }

                float[] scales = [.. Enumerable.Range(0, groups * perRow * 8).Select(_ => random.NextSingle() * 0.2f + 0.05f)], bias = Values(n);
                float Old(int kk, int j) => nibbles[kk, j] * scales[kk / 32 * perRow * 8 + j];
                string path = Path.Combine(folder, "int4.ikw");
                File.WriteAllBytes(path, OldWeightsFile(0x3557_4B49, [[], [], [0], []],
                    [([n], 0, Bytes(bias)), ([k * perRow], 0, [.. words.SelectMany(BitConverter.GetBytes)]), ([scales.Length], 0, Bytes(scales))]));
                using var model = new Sequential { new Linear(k, n, device: device) };
                model.Load(path);
                var linear = (Linear)model[0];
                float[] kept = linear.Stored!.ToArray();
                bool exact = Enumerable.Range(0, n).All(j => Enumerable.Range(0, k).All(kk => Same(kept[j * k + kk], Old(kk, j))));
                Check(linear.Stored.Type.Name == Idrak.Abstraction.Types.GroupScale.Of(Idrak.Abstraction.Types.I4.Type, k, 8).Name && exact,
                    $"int4: {linear.Stored.Type.Name}, the old decode's values bit for bit: {exact}");
                Forward(linear, Old, bias, "int4");
            }

            // A bfloat16 layer (IKW4): W [k, n] as bfloat16 bits, each input's row padded to an even count.
            {
                const int k = 6, n = 5, stride = (n + 1) / 2 * 2;
                var halves = new ushort[k * stride];
                for (int i = 0; i < halves.Length; i++)
                {
                    halves[i] = (ushort)(BitConverter.SingleToInt32Bits(random.NextSingle() * 2 - 1) >> 16);
                }

                float[] bias = Values(n);
                float Old(int kk, int j) => BitConverter.Int32BitsToSingle(halves[kk * stride + j] << 16);
                string path = Path.Combine(folder, "bf16.ikw");
                File.WriteAllBytes(path, OldWeightsFile(0x3457_4B49, [[], [0]], [([n], 0, Bytes(bias)), ([k * stride / 2], 0, [.. halves.SelectMany(BitConverter.GetBytes)])]));
                using var model = new Sequential { new Linear(k, n, device: device) };
                model.Load(path);
                var linear = (Linear)model[0];
                float[] kept = linear.Stored!.ToArray();
                bool exact = Enumerable.Range(0, n).All(j => Enumerable.Range(0, k).All(kk => Same(kept[j * k + kk], Old(kk, j))));
                Check(linear.Stored.Type.Name == Idrak.Abstraction.Types.BF16.Type.Name && exact, $"bfloat16: {linear.Stored.Type.Name}, the old values bit for bit: {exact}");
                Forward(linear, Old, bias, "bfloat16");
            }

            // A bfloat16 table (IKW5): its rows as bfloat16 bits, each padded to an even count; lookups give them.
            {
                const int vocabulary = 7, dim = 5, stride = (dim + 1) / 2 * 2;
                var halves = new ushort[vocabulary * stride];
                for (int i = 0; i < halves.Length; i++)
                {
                    halves[i] = (ushort)(BitConverter.SingleToInt32Bits(random.NextSingle() * 2 - 1) >> 16);
                }

                string path = Path.Combine(folder, "table.ikw");
                File.WriteAllBytes(path, OldWeightsFile(0x3557_4B49, [[], [], [], [0]], [([vocabulary * stride / 2], 0, [.. halves.SelectMany(BitConverter.GetBytes)])]));
                using var model = new Sequential { new Embedding(vocabulary, dim, device) };
                model.Load(path);
                var table = (Embedding)model[0];
                float[] looked;
                using (Autograd.NoGrad())
                using (var ids = Tensor.From([3f, 0f, 6f], [1, 3], device))
                {
                    looked = table.Forward(ids).ToArray();
                }

                int[] picked = [3, 0, 6];
                bool exact = Enumerable.Range(0, 3).All(i => Enumerable.Range(0, dim).All(c => Same(looked[i * dim + c], BitConverter.Int32BitsToSingle(halves[picked[i] * stride + c] << 16))));
                Check(table.Weight.Type.Name == Idrak.Abstraction.Types.BF16.Type.Name && exact, $"a bfloat16 table: {table.Weight.Type.Name}, its lookups the old rows bit for bit: {exact}");
            }

            // Float16 values of a float32 layer (IKW3, the old format byte 1): read as float16.
            {
                const int k = 4, n = 3;
                float[] weight = Values(k * n), bias = Values(n);
                var f16 = Idrak.Abstraction.Types.F16.Type;
                byte[] Half(float[] v)
                {
                    var bytes = new byte[f16.ByteCount(v.Length)];
                    f16.Write(v, bytes);
                    return bytes;
                }

                var w16 = new float[weight.Length];
                f16.Read(Half(weight), w16);
                string path = Path.Combine(folder, "float16.ikw");
                File.WriteAllBytes(path, OldWeightsFile(0x3357_4B49, [[]], [([k, n], 1, Half(weight)), ([n], 1, Half(bias))]));
                using var model = new Sequential { new Linear(k, n, device: device) };
                model.Load(path);
                Check(((Linear)model[0]).Weight.ToArray().SequenceEqual(w16), "float16 values of an old file, read as float16");
            }

            // IKW6: each tensor in its own type, through a save and a load into a module made alike.
            {
                const int k = 64, n = 8, vocabulary = 9;
                Sequential Made(Func<int, float[]> values)
                {
                    Tensor Typed(Idrak.Abstraction.IElementType type, int[] shape)
                    {
                        float[] v = values(shape[0] * shape[1]);
                        var bytes = new byte[type.ByteCount(v.Length)];
                        type.Write(v, bytes);
                        return Tensor.Stored(type, bytes, shape, device);
                    }

                    return new Sequential
                    {
                        Embedding.FromWeights(Typed(Idrak.Abstraction.Types.BF16.Type, [vocabulary, k])),
                        Linear.FromStored(Typed(Idrak.Abstraction.Types.F16.Type, [n, k])),
                        Linear.FromStored(Typed(Idrak.Abstraction.Types.I8.Type.ForRow(n), [k, n])),
                        new Linear(k, n, device: device),
                    };
                }

                using var saved = Made(Values);
                using var loaded = Made(count => new float[count]);
                string path = Path.Combine(folder, "typed.ikw");
                saved.Save(path);
                loaded.Load(path);
                var pairs = saved.Parameters().Concat(saved.Buffers()).Zip(loaded.Parameters().Concat(loaded.Buffers())).ToList();
                Check(pairs.Count == 5 && pairs.All(p => p.First.Type.Name == p.Second.Type.Name && p.First.ToBytes().AsSpan().SequenceEqual(p.Second.ToBytes())),
                    $"IKW6: every tensor in its own type, its bytes as saved ({string.Join(", ", pairs.Select(p => p.First.Type.Name))})");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void Scope(Device device)
    {
        Tensor inner;
        using (var scope = new TensorScope())
        {
            inner = Tensor.Ones([4], device) * 2f;
            var kept = scope.Keep(Tensor.Ones([4], device));
            kept.Dispose();
        }

        try
        {
            inner.ToArray();
            throw new Exception("tensor created in a disposed scope is still usable");
        }
        catch (ObjectDisposedException)
        {
        }
    }

    /// <summary>Compares autograd's gradient of f at a random point with central finite differences.</summary>
    internal static void GradCheck(Device device, int[] shape, Func<Tensor, Tensor> f, bool avoidZero = false, float tolerance = 2e-2f, float scale = 1f)
    {
        var random = new Random(shape.Sum() * 31 + shape.Length);
        var x0 = RandomArray(random, shape.Aggregate(1, (a, b) => a * b), scale);
        if (avoidZero)
        {
            for (int i = 0; i < x0.Length; i++)
            {
                if (MathF.Abs(x0[i]) < 0.1f)
                {
                    x0[i] += 0.3f;
                }
            }
        }

        using var x = Tensor.From(x0, shape, device, requiresGrad: true);
        f(x).Backward();
        var analytic = x.Grad!.ToArray();

        const float h = 1e-2f;
        var numeric = new float[x0.Length];
        using (Autograd.NoGrad())
        {
            for (int i = 0; i < x0.Length; i++)
            {
                var plus = (float[])x0.Clone();
                var minus = (float[])x0.Clone();
                plus[i] += h;
                minus[i] -= h;
                using var tp = Tensor.From(plus, shape, device);
                using var tm = Tensor.From(minus, shape, device);
                numeric[i] = (f(tp).Item() - f(tm).Item()) / (2 * h);
            }
        }

        AssertClose(numeric, analytic, tolerance, "gradient");
    }

    internal static float[] RandomArray(Random random, int n, float scale = 1f)
    {
        var values = new float[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = (random.NextSingle() * 2f - 1f) * scale;
        }

        return values;
    }

    internal static void AssertClose(float[] expected, float[] actual, float tolerance, string what)
    {
        Check(expected.Length == actual.Length, $"{what}: length {actual.Length}, expected {expected.Length}");
        for (int i = 0; i < expected.Length; i++)
        {
            float allowed = tolerance * Math.Max(1f, MathF.Abs(expected[i]));
            if (!(MathF.Abs(expected[i] - actual[i]) <= allowed))
            {
                // How far it is off as a whole (one ulp everywhere, a tail, a block) says more than the first element.
                int differ = 0;
                float largest = 0f;
                for (int j = 0; j < expected.Length; j++)
                {
                    float gap = MathF.Abs(expected[j] - actual[j]);
                    if (!(gap <= tolerance * Math.Max(1f, MathF.Abs(expected[j]))))
                    {
                        differ++;
                        largest = float.IsNaN(gap) ? float.NaN : MathF.Max(largest, gap);
                    }
                }

                throw new Exception($"{what}: element {i} is {actual[i]:R}, expected {expected[i]:R}; {differ} of {expected.Length} differ, by up to {largest:G3}");
            }
        }
    }

    internal static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new Exception(message);
        }
    }

    /// <summary>Ends the test as skipped: its data is not here (the owner's references), and <paramref name="reason"/> names the run that writes it.</summary>
    internal static void Skip(string reason) => throw new SkippedException(reason);

    /// <summary>
    /// For a test of something no device changes (files, parsing, the command line), run once on the CPU: on any other
    /// device it is a SKIP, never a PASS that did no work.
    /// </summary>
    internal static void CpuOnly(Device device)
    {
        if (device != Device.Cpu)
        {
            Skip($"device-independent: checked once, on the CPU (not on {device})");
        }
    }

    internal sealed class SkippedException(string reason) : Exception(reason);
}
