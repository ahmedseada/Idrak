// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using Idrak;
using Idrak.Abstraction;
using Idrak.Abstraction.Cluster;
using Idrak.Abstraction.Devices;
using Idrak.Cluster;
using Idrak.Gpu.Vulkan;

// A separate backend is disposable (plan 36, G-1b, item G6): its memory, kernels and streams go back to the device, a
// call after that fails naming it, and the device's own backend lives for the process. On a CUDA, Vulkan or HIP device, creating and disposing a
// separate backend again and again leaves the device's free memory where it started (rule 77).
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] BackendDisposeGroup =
    [
        ("backend dispose: a separate CPU backend gives its pool back; Allocate, Upload, Download and an operation after it throw ObjectDisposedException naming the backend; Return is a no-op and a second Dispose does nothing; the device's own backend ignores Dispose", d => { CpuOnly(d); SeparateCpuBackendDisposes(); }),
        ("backend dispose: a miss in the CPU pool while it caches more than is in use frees only as much as it needs, the least recently used sizes first (rule 77: in use plus cached does not grow past twice what is in use), so the sizes still in use stay cached and hit; while it caches no more than is in use, a miss frees nothing and every cached size hits again (a cycle of sizes, such as a prompt pass's layers between decoding steps, keeps its blocks)", d => { CpuOnly(d); CpuPoolFreesOnlyWhatAMissNeeds(); }),
        ("backend dispose: the CPU pool frees the sizes nobody holds when a model is released (ReleaseUnheld), a size still held keeping its block; a size untouched for the idle time goes (TrimIdle) while one taken or given back within it stays, and the pool's timer trims on its own (ComputeResources.CpuPoolIdle); a storage given back holds no array; the give-back's threshold (a sixty-fourth of the CPU's memory, 0 every free, negative never)", d => { CpuOnly(d); CpuPoolTrims(); }),
        ("backend dispose: the CPU kernels' scratch buffers (the crew's caller's and members' workers, a pooled worker's) go back on the pool's idle time: a typed operation's rows read in parallel hold some, kept within the idle time and freed after it (TrimIdle on the CPU's own backend, counted in ScratchTrimmed), and the pool's timer frees them on its own (ComputeResources.CpuPoolIdle); the operation's results the same bits after", d => { CpuOnly(d); CpuScratchGivesBack(); }),
        ("backend dispose: a model released on the CPU frees the pool's sizes its tensors held (PretrainedModel.Dispose), and a load again gives the same logits", d => { CpuOnly(d); CpuPoolReleasedModel(); }),
        ("backend dispose: creating, using and disposing a separate backend of the GPU again and again leaves the driver's free memory where it started (within its granularity; not measured where the driver reports a CPU device, whose free memory is the host's), and each disposed one refuses calls", SeparateGpuBackendReturnsMemory),
        ("backend dispose: a CUDA, Vulkan or HIP pool's idle give-back decides as the CPU pool's (PoolIdle): a class holding blocks untouched for the idle time is due, one touched within it or holding none is not, the next tick is when the earliest of the rest turns idle; IDRAK_GPU_POOL_IDLE_MS's default is 30 s, 0 none", d => { CpuOnly(d); GpuPoolIdleDecides(); }),
        ("backend dispose: on a CUDA, Vulkan or HIP device the pool gives back on its own the sizes untouched for the idle time, once the device has finished with them and never waiting for it: cached falls to the size taken and given back meanwhile, in use stays, MemoryUsage.IdleFreed and IdleTrims count it", GpuPoolGivesBackIdleSizes),
    ];

    private static void SeparateCpuBackendDisposes()
    {
        var backend = Device.Cpu.CreateSeparateBackend(new SeparateBackendOptions("backend dispose test", 16L << 20));
        Check(!backend.IsDisposed, "a new separate backend is not disposed");
        var kept = backend.Allocate(256, zeroed: true);
        var pooled = backend.Allocate(512, zeroed: false);
        backend.Fill(kept, 256, 2f);
        float[] read = new float[256];
        backend.Download(kept, read);
        Check(read.All(v => v == 2f), "the separate backend computes before it is disposed");
        backend.Return(pooled);
        Check(backend.GetMemoryUsage().Cached > 0, $"a returned block is cached in the backend's pool: {backend.GetMemoryUsage()}");

        backend.Dispose();
        Check(backend.IsDisposed, "Dispose marks the backend disposed");
        Check(backend.GetMemoryUsage().Cached == 0, $"Dispose gives the pool's cached blocks back: {backend.GetMemoryUsage()}");
        ThrowsNaming<ObjectDisposedException>(() => backend.Allocate(16, zeroed: false), "Allocate after Dispose", backend.Name, "disposed");
        ThrowsNaming<ObjectDisposedException>(() => backend.Upload([1f, 2f], kept), "Upload after Dispose", backend.Name, "disposed");
        ThrowsNaming<ObjectDisposedException>(() => backend.Download(kept, read), "Download after Dispose", backend.Name, "disposed");
        ThrowsNaming<ObjectDisposedException>(() => backend.DownloadRange(kept, 0, read.AsSpan(0, 4)), "DownloadRange after Dispose", backend.Name, "disposed");
        ThrowsNaming<ObjectDisposedException>(() => backend.Fill(kept, 256, 1f), "an operation (Fill) after Dispose", backend.Name, "disposed");
        backend.Return(kept);                                              // a storage outliving its backend: nothing kept
        Check(backend.GetMemoryUsage().Cached == 0, $"a Return after Dispose caches nothing: {backend.GetMemoryUsage()}");
        backend.Dispose();                                                 // twice: a no-op
        Check(backend.IsDisposed, "a second Dispose leaves it disposed, without throwing");

        // The device's own backend lives for the process: Dispose does nothing and it keeps working.
        var own = Device.Cpu.Backend;
        own.Dispose();
        Check(!own.IsDisposed, "the CPU device's own backend ignores Dispose");
        using var x = Tensor.From([1f, 2f, 3f], [3], Device.Cpu);
        Check((x + x).ToArray().SequenceEqual([2f, 4f, 6f]), "the CPU device's own backend still computes after a Dispose call");
    }

    // Sizes 200 (given back first) and 100 (given back last) cached; a miss of 150 frees the 200 block only: the cache keeps
    // the 100 block, the process holds no more than before (in use + cached), and the next 100 is a hit. Then with 1000
    // floats in use and the two sizes cached, a miss of 150 frees nothing and both hit.
    private static void CpuPoolFreesOnlyWhatAMissNeeds()
    {
        var backend = Device.Cpu.CreateSeparateBackend(new SeparateBackendOptions("pool test", 16L << 20));
        try
        {
            // (Each block its size class's: 200 floats take 208, 100 take 104, 150 take 160.)
            static long Floats(int length) => Idrak.Abstraction.Devices.SizeClasses.Rounded(length);
            var old = backend.Allocate(200, zeroed: false);
            var recent = backend.Allocate(100, zeroed: false);
            backend.Return(old);
            backend.Return(recent);
            var before = backend.GetMemoryUsage();
            Check(before.Cached == (Floats(200) + Floats(100)) * sizeof(float), $"both blocks cached: {before}");
            var missed = backend.Allocate(150, zeroed: false);
            var after = backend.GetMemoryUsage();
            Check(after.Cached == Floats(100) * sizeof(float), $"the miss freed the least recently used size only (the 100-float block stays cached): {after}");
            Check(after.InUse + after.Cached <= before.InUse + before.Cached, $"in use plus cached did not grow: before {before}, after {after}");
            var again = backend.Allocate(100, zeroed: false);
            Check(backend.GetMemoryUsage().Cached == 0, $"the size still in use is a hit: {backend.GetMemoryUsage()}");
            backend.Return(missed);
            backend.Return(again);

            // With more in use than cached (a model's weights, the live activations), a miss frees nothing: the cycle's
            // sizes, given back, all hit on the next round.
            backend.ReleaseCachedMemory();
            var held = backend.Allocate(1000, zeroed: false);
            var a = backend.Allocate(200, zeroed: false);
            var b = backend.Allocate(100, zeroed: false);
            backend.Return(a);
            backend.Return(b);
            var cycled = backend.GetMemoryUsage();
            var fresh = backend.Allocate(150, zeroed: false);
            Check(backend.GetMemoryUsage().Cached == cycled.Cached, $"a miss while the pool caches less than is in use frees nothing: before {cycled}, after {backend.GetMemoryUsage()}");
            var a2 = backend.Allocate(200, zeroed: false);
            var b2 = backend.Allocate(100, zeroed: false);
            Check(backend.GetMemoryUsage().Cached == 0, $"both cached sizes hit after the miss: {backend.GetMemoryUsage()}");
            backend.Return(held);
            backend.Return(fresh);
            backend.Return(a2);
            backend.Return(b2);
        }
        finally
        {
            backend.Dispose();
        }
    }

    private static void CpuPoolTrims()
    {
        var backend = Device.Cpu.CreateSeparateBackend(new SeparateBackendOptions("pool trims test", 16L << 20));
        var cpu = (Idrak.Abstraction.Devices.Cpu.CpuBackend)backend;
        var idleBefore = ComputeResources.CpuPoolIdle;
        static long Bytes(int length) => Idrak.Abstraction.Devices.SizeClasses.Rounded(length) * sizeof(float);
        try
        {
            // A released model: its sizes nobody holds go; a size another tensor still holds keeps its cached block, a hit.
            var weight = backend.Allocate(2000, zeroed: false);
            var activation = backend.Allocate(300, zeroed: false);
            var live = backend.Allocate(300, zeroed: false);
            backend.Return(weight);
            backend.Return(activation);
            Check(((Idrak.Abstraction.Devices.Cpu.CpuStorage)weight).Data is null && ((Idrak.Abstraction.Devices.Cpu.CpuStorage)activation).Data is null,
                "a storage given back holds no array (a released tensor still reachable keeps none alive)");
            long freed = backend.ReleaseUnheld();
            var usage = backend.GetMemoryUsage();
            Check(freed == Bytes(2000) && usage.Cached == Bytes(300), $"the size nobody holds freed ({freed} bytes), the size still held keeps its cached block: {usage}");
            var hit = backend.Allocate(300, zeroed: false);
            Check(backend.GetMemoryUsage().Cached == 0, $"the held size's block is a hit: {backend.GetMemoryUsage()}");
            backend.Return(hit);
            backend.Return(live);
            freed = backend.ReleaseUnheld();
            Check(freed == 2 * Bytes(300) && backend.GetMemoryUsage() is { Cached: 0, InUse: 0 }, $"once nobody holds it, its blocks go too ({freed} bytes): {backend.GetMemoryUsage()}");

            // The idle time: a size untouched for it goes; one taken or given back within it stays.
            const long Idle = 60_000;
            var stale = backend.Allocate(500, zeroed: false);
            var cycled = backend.Allocate(700, zeroed: false);
            backend.Return(stale);
            long staleAt = Environment.TickCount64;
            backend.Return(cycled);
            Check(cpu.TrimIdle(staleAt + Idle - 1_000, Idle) == 0 && backend.GetMemoryUsage().Cached == Bytes(500) + Bytes(700),
                $"nothing freed before the idle time: {backend.GetMemoryUsage()}");
            Thread.Sleep(200);
            backend.Return(backend.Allocate(700, zeroed: false));                // the size taken and given back within the idle time
            freed = cpu.TrimIdle(staleAt + Idle + 100, Idle);
            Check(freed == Bytes(500) && backend.GetMemoryUsage().Cached == Bytes(700),
                $"the size untouched for the idle time freed ({freed} bytes), the one taken and given back since stays: {backend.GetMemoryUsage()}");

            // The pool's timer, on its own: the idle time set short, a block given back is freed once it passes (the 700-float
            // block goes with the miss that makes this one: the pool caches more than is in use, ReleaseCachedFor).
            ComputeResources.CpuPoolIdle = TimeSpan.FromMilliseconds(100);
            var trimmedBefore = cpu.Trims;
            backend.Return(backend.Allocate(900, zeroed: false));
            var waited = System.Diagnostics.Stopwatch.StartNew();
            while (backend.GetMemoryUsage().Cached > 0 && waited.Elapsed < TimeSpan.FromSeconds(20))
            {
                Thread.Sleep(20);
            }

            var trimmed = cpu.Trims;
            Check(backend.GetMemoryUsage().Cached == 0 && trimmed.Idle - trimmedBefore.Idle == Bytes(900),
                $"the timer freed every size idle for 100 ms ({trimmed.Idle - trimmedBefore.Idle} bytes) within {waited.ElapsedMilliseconds} ms: {backend.GetMemoryUsage()}");
            Check(trimmed.GivenBack == 0, $"frees this small never compact the runtime's heap: {trimmed.GivenBack} compactions");

            // The give-back's threshold: a sixty-fourth of the CPU's memory by default; 0 every free; negative never.
            const long Total = 64L << 30;
            Check(!Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack(0, null, Total) && !Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack((1L << 30) - 1, null, Total)
                  && Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack(1L << 30, null, Total) && Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack(1, 0, Total)
                  && !Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack(1L << 40, -1, Total) && Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack(5L << 20, 4L << 20, Total)
                  && !Idrak.Abstraction.Devices.Cpu.CpuBackend.GivesBack(3L << 20, 4L << 20, Total),
                "the frees that compact the heap: from a sixty-fourth of the CPU's memory by default, any with 0, none when negative, from the bytes set");
        }
        finally
        {
            ComputeResources.CpuPoolIdle = idleBefore;
            backend.Dispose();
        }
    }

    // The kernels' scratch (each CpuWorker's pinned buffers): a bfloat16 x summed over an axis row by row in parallel (each
    // row's values read through its type into its worker's buffers, the sums in its working row) holds some; the CPU's own
    // backend's idle trim frees every worker's once they are idle that long, and its timer does so on its own.
    private static void CpuScratchGivesBack()
    {
        var cpu = Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance;
        var idleBefore = ComputeResources.CpuPoolIdle;
        const int Outer = 256, Dim = 8, Inner = 256;
        var values = new float[Outer * Dim * Inner];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = MathF.Sin(i * 0.001f);
        }

        float[] SumRows()
        {
            using var x = Tensor.Stored(Idrak.Abstraction.Types.BF16.Type, values, [Outer, Dim, Inner], Device.Cpu);
            using var y = Tensor.Zeros([Outer, Inner], Device.Cpu);
            Device.Cpu.Backend.SumAxis(x.Storage, y.Storage, Outer, Dim, Inner, 1f, false);
            return y.ToArray();
        }

        try
        {
            ComputeResources.CpuPoolIdle = TimeSpan.FromMinutes(10);           // the timer stays out of the explicit trims
            var first = SumRows();
            long held = Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes;
            Check(held > 0, $"a typed operation's rows read in parallel hold scratch: {held:N0} B");

            const long Idle = 60_000;
            long now = Environment.TickCount64;
            cpu.TrimIdle(now, Idle);
            Check(Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes == held, $"within the idle time the workers keep theirs: {Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes:N0} of {held:N0} B");
            long trimmedBefore = cpu.ScratchTrimmed;
            cpu.TrimIdle(now + Idle + 1, Idle);
            long trimmed = cpu.ScratchTrimmed - trimmedBefore;
            Check(Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes == 0 && trimmed == held,
                $"idle that long, every worker's buffers freed: {Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes:N0} B left, {trimmed:N0} of {held:N0} B counted freed");

            // The timer, on its own: the idle time set short, the buffers grown again by the same operation (the same bits)
            // are freed once it passes.
            ComputeResources.CpuPoolIdle = TimeSpan.FromMilliseconds(100);
            var again = SumRows();
            Check(again.AsSpan().SequenceEqual(first), "the operation gives the same bits on buffers grown again");
            Check(Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes > 0, "the operation grew them again");
            var waited = Stopwatch.StartNew();
            while (Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes > 0 && waited.Elapsed < TimeSpan.FromSeconds(20))
            {
                Thread.Sleep(20);
            }

            Check(Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes == 0,
                $"the timer freed every worker's buffers idle for 100 ms within {waited.ElapsedMilliseconds} ms: {Idrak.Abstraction.Devices.Cpu.CpuBackend.ScratchBytes:N0} B left");
        }
        finally
        {
            ComputeResources.CpuPoolIdle = idleBefore;
        }
    }

    // tiny-llama loaded and run on the CPU, released, loaded again: the release frees the pool's sizes nobody holds (its
    // weights' and activations'), the bytes its matrices held among them; the second load's logits are the first's.
    private static void CpuPoolReleasedModel()
    {
        string cache = Path.Combine(Path.GetTempPath(), "idrak-pool-release-" + Guid.NewGuid().ToString("N"));
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string folder = Idrak.Models.GgufModel.Prepare(Path.Combine(DataFolder(), "gguf", "tiny-llama.gguf"), cache, families);
            var cpu = (Idrak.Abstraction.Devices.Cpu.CpuBackend)Device.Cpu.Backend;
            float[] LoadRunRelease(out long held, out long freed)
            {
                var model = Idrak.Models.PretrainedModel.Load(folder, new Idrak.Models.PretrainedOptions { Device = Device.Cpu, Families = families });
                float[] logits;
                using (Autograd.NoGrad())
                {
                    model.Network.Eval();
                    using var input = Tensor.From([1f, 17f, 42f, 5f, 200f], [1, 5], Device.Cpu);
                    using var output = model.Network.Forward(input);
                    logits = output.ToArray();
                }

                // Its matrices' storages, each once (a tied head shares the table's): sizes no other live tensor of the process
                // is likely to hold (a small vector's may be).
                held = model.Network.Parameters().Concat(model.Network.Buffers()).Where(t => t.Rank == 2).Select(t => t.Storage).Distinct().Sum(s => s.ByteLength);
                long before = cpu.Trims.OnRelease;
                model.Dispose();
                freed = cpu.Trims.OnRelease - before;
                return logits;
            }

            var first = LoadRunRelease(out long held, out long freed);
            Check(held > 0 && freed >= held, $"the release freed the pool's sizes nobody holds: {freed} bytes, the model's matrices held {held}");
            var second = LoadRunRelease(out _, out long freedAgain);
            Check(second.AsSpan().SequenceEqual(first) && freedAgain >= held, $"a load again gives the same logits, and its release frees as much ({freedAgain} bytes)");
            Console.WriteLine($"    tiny-llama released twice on the CPU: {freed} and {freedAgain} bytes of sizes nobody held freed (its matrices held {held})");
        }
        finally
        {
            if (Directory.Exists(cache))
            {
                Directory.Delete(cache, recursive: true);
            }
        }
    }

    private static void GpuPoolIdleDecides()
    {
        long[] touched = [0, 1_000, 5_000, 9_000];
        int[] counts = [2, 0, 1, 3];
        var due = new bool[4];
        long next = Idrak.Gpu.PoolIdle.IdleClasses(touched, counts, 10_000, 5_000, due);
        Check(due is [true, false, true, false], $"untouched for the idle time and holding blocks: due ([{string.Join(", ", due)}])");
        Check(next == 14_000, $"the next tick: when the class touched last turns idle (14000), not {next}");
        next = Idrak.Gpu.PoolIdle.IdleClasses(touched, counts, 10_000, 0, due);
        Check(next == long.MaxValue && !due.Contains(true), "no idle time: nothing due, no tick");
        next = Idrak.Gpu.PoolIdle.IdleClasses(touched, [0, 0, 0, 0], 10_000, 5_000, due);
        Check(next == long.MaxValue && !due.Contains(true), "nothing cached: nothing due, no tick");

        var before = ComputeResources.GpuPoolIdle;
        try
        {
            ComputeResources.GpuPoolIdle = null;
            Check(Idrak.Gpu.PoolIdle.IdleMilliseconds == 30_000, $"the default: 30 s, not {Idrak.Gpu.PoolIdle.IdleMilliseconds} ms");
            ComputeResources.GpuPoolIdle = TimeSpan.Zero;
            Check(Idrak.Gpu.PoolIdle.IdleMilliseconds == 0, "0: kept until a release or a miss");
            ComputeResources.GpuPoolIdle = TimeSpan.FromMilliseconds(250);
            Check(Idrak.Gpu.PoolIdle.IdleMilliseconds == 250, "a set time as it is");
        }
        finally
        {
            ComputeResources.GpuPoolIdle = before;
        }
    }

    private static void GpuPoolGivesBackIdleSizes(Device device)
    {
        if (device.Type == DeviceType.Cpu || device.Kind is not ("cuda" or "hip" or "vulkan"))
        {
            Skip($"a CUDA, Vulkan or HIP device's pool (the CPU pool's own idle time: its test above; not on {device})");
        }

        var backend = device.Backend;
        var before = ComputeResources.GpuPoolIdle;
        static long Bytes(int length) => SizeClasses.Rounded(length) * sizeof(float);
        const int Idle = 400, Stale1 = 1 << 16, Stale2 = 3 << 16, Cycled = 5 << 16;   // three sizes of their own classes
        try
        {
            ComputeResources.GpuPoolIdle = TimeSpan.FromMilliseconds(Idle);
            backend.ReleaseCachedMemory();                                     // cached from earlier tests gone first
            var start = backend.GetMemoryUsage();
            var held = new[] { backend.Allocate(Stale1, zeroed: true), backend.Allocate(Stale2, zeroed: true), backend.Allocate(Cycled, zeroed: true) };
            foreach (var storage in held)
            {
                storage.Release();                                             // queued work (their fills) may still use them
            }

            long stale = Bytes(Stale1) + Bytes(Stale2), cycled = Bytes(Cycled);
            var released = backend.GetMemoryUsage();
            Check(released.Cached - start.Cached == stale + cycled && released.InUse == start.InUse, $"the three sizes cached once released: {released}");

            // The cycled size taken and given back every few milliseconds, as a running model's are; the other two left.
            var waited = System.Diagnostics.Stopwatch.StartNew();
            MemoryUsage now;
            do
            {
                backend.Allocate(Cycled, zeroed: false).Release();
                Thread.Sleep(20);
                now = backend.GetMemoryUsage();
            }
            while (now.IdleFreed - start.IdleFreed < stale && waited.Elapsed < TimeSpan.FromSeconds(20));

            Check(now.IdleFreed - start.IdleFreed == stale && now.IdleTrims > start.IdleTrims,
                $"the two sizes untouched for {Idle} ms given back on their own, counted ({now.IdleFreed - start.IdleFreed} of {stale} bytes in {now.IdleTrims - start.IdleTrims} trims, {waited.ElapsedMilliseconds} ms)");
            Check(now.Cached - start.Cached == cycled && now.InUse == start.InUse,
                $"cached fell to the size taken and given back meanwhile ({cycled} bytes), in use as it was: {now}");
            Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"  {device}: cached {released.Cached:N0} after the release, {now.Cached:N0} after {waited.ElapsedMilliseconds} ms (idle time {Idle} ms); given back {now.IdleFreed - start.IdleFreed:N0} bytes in {now.IdleTrims - start.IdleTrims} trims"));
        }
        finally
        {
            ComputeResources.GpuPoolIdle = before;
        }
    }

    private static void SeparateGpuBackendReturnsMemory(Device device)
    {
        if (device.Type == DeviceType.Cpu || device.Kind is not ("cuda" or "hip" or "vulkan"))
        {
            Skip($"a GPU's driver memory: checked on cuda, hip and vulkan (not on {device})");
        }

        const int Cycles = 6;
        const int Floats = 16 << 20;                                       // 64 MiB a cycle: a leak shows past any granularity

        // A device the driver reports as a CPU (a software Vulkan driver) has no memory of its own: its "free memory" is
        // the host's free memory, which every process on the machine moves, so it measures nothing about this backend.
        // The cycles and the refusals after each dispose still run.
        string? unmeasured = device.Kind == "vulkan" && VulkanBackend.DeviceKind(device.Ordinal).Type == VulkanDriver.DeviceTypeCpu
            ? "the Vulkan driver reports a CPU device, whose free memory is the host's (moved by every process)"
            : (device.Backend as IMemoryReport)?.ReportFreeMemory() is null ? $"{device.Backend.Name} reports no free memory from its driver" : null;
        if (unmeasured is not null)
        {
            for (int i = 0; i <= Cycles; i++)
            {
                Cycle(device, Floats, i);
            }

            Console.WriteLine($"    {Cycles + 1} separate backends of {device} created, used and disposed, each refusing calls after; free memory not measured: {unmeasured}");
            return;
        }

        var report = (IMemoryReport)device.Backend;
        // One cycle first, so what the driver keeps for the process (its context, the first module loads) is in the start.
        Cycle(device, Floats, 0);
        long start = report.ReportFreeMemory()!.Value;
        long lowest = start;
        for (int i = 1; i <= Cycles; i++)
        {
            Cycle(device, Floats, i);
            lowest = Math.Min(lowest, report.ReportFreeMemory()!.Value);
        }

        long end = report.ReportFreeMemory()!.Value;
        long lost = start - end;
        const long Granularity = 8L << 20;                                 // the driver's pages and allocation rounding
        Check(lost <= Granularity, $"{Cycles} separate backends of {device} created, used ({Floats * 4L >> 20} MiB each) and disposed lose {lost >> 20} MiB of free memory "
                                   + $"(start {start >> 20} MiB, end {end >> 20} MiB, lowest {lowest >> 20} MiB); at most {Granularity >> 20} MiB is the driver's rounding");
    }

    // One separate backend: allocate, compute, read back, dispose, then a call fails naming it.
    private static void Cycle(Device device, int floats, int index)
    {
        Backend backend;
        try
        {
            backend = device.CreateSeparateBackend(new SeparateBackendOptions($"backend dispose test {index}", null));
        }
        catch (NotSupportedException e)
        {
            Skip($"{device} makes no separate backend: {e.Message}");
            return;
        }

        var storage = backend.Allocate(floats, zeroed: false);
        backend.Fill(storage, floats, 3f);
        float[] tail = new float[4];
        backend.DownloadRange(storage, floats - 4, tail);
        Check(tail.All(v => v == 3f), $"{backend.Name} computes before it is disposed: [{string.Join(", ", tail)}]");
        backend.Synchronize();
        backend.Dispose();
        Check(backend.IsDisposed, $"{backend.Name} is disposed");
        ThrowsNaming<ObjectDisposedException>(() => backend.Allocate(16, zeroed: false), $"{backend.Name}: Allocate after Dispose", backend.Name, "disposed");
        ThrowsNaming<ObjectDisposedException>(() => backend.Fill(storage, 16, 1f), $"{backend.Name}: an operation after Dispose", backend.Name, "disposed");
        backend.Return(storage);                                           // outlived its backend: a no-op, never a throw
        backend.Dispose();                                                 // twice: a no-op
    }
}
