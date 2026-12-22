// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak;
using Idrak.Generation;
using Idrak.Gpu.Hip;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// HIP's graph recording (HipBackend.Graphs.cs): a step of kernels recorded and replayed gives the bits the step gives run
// launch by launch; a decoding step's replays give its tokens (and its logits within float32 arithmetic: a direct step frees
// each layer's tensors as it goes, so a residual addition and the next norm are not kept fused); a step that reads device
// memory on the host is not recorded (the reason named, its memory given back); IDRAK_HIP_GRAPHS=0 records none. On HIP
// devices; the launch arguments' block is checked everywhere.
internal abstract partial class Tests
{
    // The block a recorded launch keeps its arguments in, as hipModuleLaunchKernel's `extra` reads it (no device needed).
    internal static void HipGraphArgumentsBlock(Device device)
    {
        _ = device;
        byte[] arguments = [.. Enumerable.Range(0, 37).Select(i => (byte)(3 * i + 1))];
        var block = HipBackend.ArgumentsBlock(arguments);
        Check(block.Length == HipBackend.ArgumentsHeaderBytes + arguments.Length, $"the block holds the extra array, the size and the arguments ({block.Length} bytes)");
        var words = MemoryMarshal.Cast<byte, ulong>(block.AsSpan(0, HipBackend.ArgumentsHeaderBytes));
        ulong at = (ulong)Marshal.UnsafeAddrOfPinnedArrayElement(block, 0);         // pinned: its address stays put
        Check(words[0] == 1 && words[2] == 2 && words[4] == 3, "the extra array's markers: the buffer's pointer (1), its size (2), the end (3)");
        Check(words[1] == at + (ulong)HipBackend.ArgumentsHeaderBytes && words[3] == at + 40 && words[5] == (ulong)arguments.Length,
            "the extra array names the block's own arguments and their size");
        Check(block.AsSpan(HipBackend.ArgumentsHeaderBytes).SequenceEqual(arguments), "the arguments copied as given");

        Check(HipBackend.GraphsVariable == "IDRAK_HIP_GRAPHS" && Idrak.Abstraction.Devices.TuningFiles.IsOff("0") && Idrak.Abstraction.Devices.TuningFiles.IsOff("off")
              && !Idrak.Abstraction.Devices.TuningFiles.IsOff(null) && !Idrak.Abstraction.Devices.TuningFiles.IsOff("1"), "IDRAK_HIP_GRAPHS: 0, false, off or no turn recording off");
    }

    internal static void HipGraphRecording(Device device)
    {
        if (device.Backend is not HipBackend hip)
        {
            Skip($"{device} is not a HIP device");
            return;
        }

        if (hip.GraphsRefusal() is { } refused)
        {
            Skip($"{device} records no graphs: {refused}");
        }

        var random = new Random(71);
        using var noGrad = Autograd.NoGrad();

        // A step of kernels: a product, a bias, an activation and a softmax; a decoding attention over a float32 cache at a
        // position on the device.
        const int Rows = 4, K = 64, N = 96, Heads = 2, Capacity = 64, Dim = 64, Filled = 41;
        using var x = Tensor.From(Spread(random, Rows * K, 1f), [Rows, K], device);
        using var w = Tensor.From(Spread(random, K * N, 0.2f), [K, N], device);
        using var b = Tensor.From(Spread(random, N, 0.5f), [N], device);
        using var q = Tensor.From(Spread(random, Heads * Dim, 1f), [Heads, 1, Dim], device);
        using var keys = Tensor.From(Spread(random, Heads * Filled * Dim, 1f), [Heads, Filled, Dim], device);
        using var values = Tensor.From(Spread(random, Heads * Filled * Dim, 1f), [Heads, Filled, Dim], device);
        using var zero = Tensor.From([0f], [1], device);
        using var position = Tensor.From([Filled - 1f], [1], device);
        using var cache = new KeyValueCache(Heads, Capacity, Dim, device, KeyValueLayouts.For(KeyValueFormat.Float32));
        cache.Layout.Write(keys, values, cache, zero);
        Tensor? product = null, attended = null;
        void Step()
        {
            product = (x.MatMul(w) + b).Relu().Softmax();
            attended = Tensor.AttentionDecode(q, cache, position, 1, 1f / MathF.Sqrt(Dim));
        }

        float[] directProduct, directAttention;
        using (new TensorScope())
        {
            Step();
            (directProduct, directAttention) = (product!.ToArray(), attended!.ToArray());
        }

        hip.Synchronize();
        long inUse = hip.GetMemoryUsage().InUse;
        int graphs = hip.LiveGraphs;
        using (var graph = ComputeGraph.Capture(device, Step, "a step of kernels"))
        {
            Check(graph.IsRecorded, $"a step of kernels recorded: {graph.FailureReason}");
            Check(hip.LiveGraphs == graphs + 1, $"{hip.LiveGraphs} graphs live, {graphs + 1} expected");
            for (int replay = 0; replay < 2; replay++)
            {
                graph.Replay();
                Check(MemoryMarshal.AsBytes(product!.ToArray().AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(directProduct.AsSpan()))
                      && MemoryMarshal.AsBytes(attended!.ToArray().AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(directAttention.AsSpan())),
                    $"replay {replay + 1}: the recorded step's product and attention are the direct step's bits");
            }
        }

        hip.Synchronize();
        Check(hip.LiveGraphs == graphs && hip.GetMemoryUsage().InUse == inUse, $"a destroyed graph gives its memory back: {hip.GetMemoryUsage().InUse:N0} bytes in use, {inUse:N0} before");

        // A step that reads device memory on the host is not recorded: the reason named, its memory back.
        using (var failed = ComputeGraph.Capture(device, () =>
        {
            Step();
            _ = product!.ToArray();
        }, "a step that reads back"))
        {
            Check(!failed.IsRecorded && failed.FailureReason is { } reason && reason.Contains("recording a graph", StringComparison.Ordinal),
                $"a read on the host while recording: not recorded ({failed.FailureReason})");
        }

        hip.Synchronize();
        Check(hip.LiveGraphs == graphs && hip.GetMemoryUsage().InUse == inUse, $"a failed recording gives its memory back: {hip.GetMemoryUsage().InUse:N0} bytes in use, {inUse:N0} before");

        // IDRAK_HIP_GRAPHS=0: none recorded.
        HipBackend.GraphsOff = true;
        try
        {
            Check(!device.Backend.SupportsGraphs && hip.GraphsRefusal() is { } off && off.Contains(HipBackend.GraphsVariable, StringComparison.Ordinal),
                $"IDRAK_HIP_GRAPHS=0: no graphs ({hip.GraphsRefusal()})");
        }
        finally
        {
            HipBackend.GraphsOff = false;
        }

        // Decoding steps: the replays' tokens are the direct steps', their logits within float32 arithmetic.
        using var model = TinyGpt(device);
        var direct = HipDecodeRun(device, model, useGraph: false);
        var replayed = HipDecodeRun(device, model, useGraph: true);
        Check(direct.Tokens.SequenceEqual(replayed.Tokens), $"decoding: direct tokens [{string.Join(",", direct.Tokens)}], replayed [{string.Join(",", replayed.Tokens)}]");
        for (int s = 0; s < direct.Logits.Count; s++)
        {
            AssertClose(direct.Logits[s], replayed.Logits[s], 1e-5f, $"decoding step {s}: the replayed logits");
        }
    }

    // Decoding with `model` on `device` (no gradients, on the calling thread): a prompt, then 8 greedy steps, recorded once
    // and replayed (useGraph) or run as they are; the tokens and each step's logits.
    private static (int[] Tokens, List<float[]> Logits) HipDecodeRun(Device device, Sequential model, bool useGraph)
    {
        const int B = 2, V = 11, Steps = 8;
        using var noGrad = Autograd.NoGrad();
        using var context = new DecodingContext(device, B, 12);
        using var sampler = new TokenSampler(device, B, V, Steps + 1) { Temperature = 0f, Seed = 7 };
        var logits = new List<float[]>();
        using (new TensorScope())
        {
            sampler.Sample(model.ForwardCached(Tensor.From([1f, 2f, 3f, 4f], [B, 2], device), context));
        }

        Tensor? last = null;
        void DecodeStep()
        {
            last = model.ForwardCached(sampler.Ids.Reshape(B, 1), context);
            sampler.Sample(last);
        }

        using var graph = useGraph ? context.CaptureStep(DecodeStep) : null;
        if (graph is not null)
        {
            Check(graph.IsRecorded, $"a decoding step recorded: {graph.FailureReason}");
        }

        for (int s = 0; s < Steps; s++)
        {
            if (graph is not null)
            {
                context.ReplayStep(graph);
                logits.Add(last!.ToArray());
            }
            else
            {
                using var scope = new TensorScope();
                DecodeStep();
                logits.Add(last!.ToArray());
            }
        }

        return ([.. sampler.Read(0, Steps + 1).SelectMany(step => step.Select(t => t.Id))], logits);
    }

    // The stream gate's logic (HipStreamGate), without a device: while one thread records, another's work and a second
    // recording wait; the recording thread's own work passes; the recording's end lets them go on; one gate a device ordinal.
    internal static void HipStreamGateLogic(Device device)
    {
        _ = device;
        Check(ReferenceEquals(HipStreamGate.Of(5), HipStreamGate.Of(5)) && !ReferenceEquals(HipStreamGate.Of(5), HipStreamGate.Of(6)),
            "one gate a device ordinal, shared by its backends");
        var gate = new HipStreamGate();
        using var recording = new ManualResetEventSlim(false);
        using var finish = new ManualResetEventSlim(false);
        using var entered = new ManualResetEventSlim(false);
        using var second = new ManualResetEventSlim(false);
        bool ownWorkPassed = false;
        var recorder = Task.Run(() =>
        {
            gate.BeginRecording();
            try
            {
                using (gate.Use())
                {
                    ownWorkPassed = gate.RecordingHere;
                }

                recording.Set();
                finish.Wait();
            }
            finally
            {
                gate.EndRecording();
            }
        });
        Check(recording.Wait(10000), "the recording began");
        var worker = Task.Run(() =>
        {
            using (gate.Use())
            {
                entered.Set();
            }
        });
        var recorder2 = Task.Run(() =>
        {
            gate.BeginRecording();
            second.Set();
            gate.EndRecording();
        });
        Check(!entered.Wait(300) && !second.Wait(50), "while one thread records, another thread's work and a second recording wait");
        finish.Set();
        Check(entered.Wait(10000) && second.Wait(10000), "the recording's end lets the waiting work and the second recording go on");
        Check(Task.WaitAll([recorder, worker, recorder2], 10000), "every thread done");
        Check(ownWorkPassed, "the recording thread's own work passes the gate");
    }

    // The holds HIP needs beyond CUDA's (HipStreamGate), without a device: the host copy lock lets one copy at a time
    // through (three threads' copies never overlap); a replay's exclusive hold waits for another thread's work on the stream
    // and holds that thread's next work off while it lasts; a thread that holds the gate for reading already replays under
    // a read hold (a read hold is never raised: no deadlock).
    internal static void HipStreamGateHolds(Device device)
    {
        _ = device;
        var gate = new HipStreamGate();
        int inside = 0, most = 0, copies = 0;
        void Copies()
        {
            for (int i = 0; i < 300; i++)
            {
                using (gate.Use())
                using (gate.HostCopy())
                {
                    int now = Interlocked.Increment(ref inside);
                    int seen;
                    while ((seen = Volatile.Read(ref most)) < now && Interlocked.CompareExchange(ref most, now, seen) != seen)
                    {
                    }

                    Check(gate.HostCopyHere, "the copying thread holds the host copy lock");
                    Thread.SpinWait(500);
                    Interlocked.Increment(ref copies);
                    Interlocked.Decrement(ref inside);
                }
            }
        }

        Check(Task.WaitAll([Task.Run(Copies), Task.Run(Copies), Task.Run(Copies)], 60000), "three threads' copies done");
        Check(most == 1 && copies == 900, $"one copy through at a time: at most {most} at once over {copies} copies");

        using var reading = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        using var replayed = new ManualResetEventSlim(false);
        var reader = Task.Run(() =>
        {
            using (gate.Use())
            {
                reading.Set();
                release.Wait();
            }
        });
        Check(reading.Wait(10000), "another thread works on the stream");
        var replay = Task.Run(() =>
        {
            using (gate.Exclusive())
            {
                replayed.Set();
            }
        });
        Check(!replayed.Wait(300), "a replay waits for another thread's work on the stream");
        release.Set();
        Check(replayed.Wait(10000), "and replays once it is done");

        using var holding = new ManualResetEventSlim(false);
        using var end = new ManualResetEventSlim(false);
        using var worked = new ManualResetEventSlim(false);
        var replayer = Task.Run(() =>
        {
            using (gate.Exclusive())
            {
                holding.Set();
                end.Wait();
            }
        });
        Check(holding.Wait(10000), "a replay holds the stream");
        var worker = Task.Run(() =>
        {
            using (gate.Use())
            {
                worked.Set();
            }
        });
        Check(!worked.Wait(300), "while a replay holds the stream, another thread's work waits");
        end.Set();
        Check(worked.Wait(10000), "and goes on once the replay's launch is queued");

        bool read = false;
        using (gate.Use())
        {
            using var nested = gate.Exclusive();
            read = !nested.Write;
        }

        Check(read && Task.WaitAll([reader, replay, replayer, worker], 10000), "a thread reading already replays under a read hold (never raised), and every thread is done");
    }

    // A second thread decodes on the same HIP device while the first records and replays its decoding steps: the stream
    // gate keeps the second thread's work out of the recording, so both give their direct tokens (three rounds).
    internal static void HipGraphTwoThreads(Device device)
    {
        if (device.Backend is not HipBackend hip)
        {
            Skip($"{device} is not a HIP device");
            return;
        }

        if (hip.GraphsRefusal() is { } refused)
        {
            Skip($"{device} records no graphs: {refused}");
        }

        using var recorded = TinyGpt(device);
        using var direct = TinyGpt(device);                                    // the same seed: the same weights
        int[] expected = HipDecodeRun(device, recorded, useGraph: false).Tokens;
        Check(HipDecodeRun(device, direct, useGraph: false).Tokens.SequenceEqual(expected), "two models of one seed decode alike");
        for (int round = 0; round < 3; round++)
        {
            using var start = new Barrier(2);
            var recording = Task.Run(() =>
            {
                start.SignalAndWait();
                return HipDecodeRun(device, recorded, useGraph: true).Tokens;
            });
            var decoding = Task.Run(() =>
            {
                start.SignalAndWait();
                var runs = new List<int[]>();
                for (int i = 0; i < 4; i++)
                {
                    runs.Add(HipDecodeRun(device, direct, useGraph: false).Tokens);
                }

                return runs;
            });
            Check(Task.WaitAll([recording, decoding], TimeSpan.FromMinutes(5)), $"round {round}: both threads done");
            Check(recording.Result.SequenceEqual(expected), $"round {round}: the recording thread's tokens [{string.Join(",", recording.Result)}], direct [{string.Join(",", expected)}]");
            foreach (var run in decoding.Result)
            {
                Check(run.SequenceEqual(expected), $"round {round}: the other thread's tokens [{string.Join(",", run)}], direct [{string.Join(",", expected)}]");
            }
        }
    }
}
