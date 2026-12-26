// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Gpu.Cuda;

// CUDA's uploads through its pinned staging (CudaBackend.Staging.cs): a copy into the staging split over host threads
// (ComputeResources.UploadCopyThreads, a stretch of UploadCopyStretchBytes each) holds the same bytes as one thread's.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CudaStagingGroup =
    [
        ("cuda staging: uploads through the pinned staging (a word, under two stretches, several stretches with a tail, the largest the staging takes; whole and at an offset) hold their values bit for bit with the copy on one thread, split over every thread and over three (ComputeResources.UploadCopyThreads, IDRAK_UPLOAD_COPY_THREADS), each taking the staging", CudaStagingCopies),
    ];

    internal static void CudaStagingCopies(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Skip($"CUDA's staging (not on {device})");
            return;
        }

        int? threads = ComputeResources.UploadCopyThreads;
        long stretch = ComputeResources.UploadCopyStretchBytes;
        var random = new Random(29);
        var lines = new List<string>();
        try
        {
            ComputeResources.UploadCopyStretchBytes = 4096;                        // stretches small enough for these sizes to split
            foreach (int? split in new int?[] { 1, null, 3 })
            {
                ComputeResources.UploadCopyThreads = split;
                foreach (int count in (int[])[1, 1023, 3 * 1024 + 7, 64 * 1024 + 5, CudaBackend.AsyncUploadBytes / sizeof(float)])
                {
                    var values = new float[count];
                    for (int i = 0; i < count; i++)
                    {
                        values[i] = (float)(random.NextDouble() * 2 - 1);
                    }

                    long before = cuda.AsyncUploads;
                    using var whole = Tensor.From(values, [count], device);
                    long staged = cuda.AsyncUploads - before;
                    bool same = MemoryMarshal.AsBytes(whole.ToArray().AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(values.AsSpan()));

                    // At an offset: the values' second half written over the first part of a tensor of zeros.
                    int half = count / 2, rest = count - half;
                    bool atOffset = true;
                    if (half > 0)
                    {
                        using var target = Tensor.Zeros([count], device);
                        before = cuda.AsyncUploads;
                        device.Backend.UploadRange(values.AsSpan(half, rest), target.Storage, 0);
                        staged = Math.Min(staged, cuda.AsyncUploads - before);
                        var expected = new float[count];
                        values.AsSpan(half, rest).CopyTo(expected);
                        atOffset = MemoryMarshal.AsBytes(target.ToArray().AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan()));
                    }

                    string what = $"{count} values, {(split is { } t ? $"{t} threads" : "every thread")}";
                    if (!same || !atOffset || staged < 1)
                    {
                        lines.Add($"{what}: {(same ? "" : "the whole upload's bytes differ; ")}{(atOffset ? "" : "the upload at an offset differs; ")}{(staged < 1 ? "the staging not taken" : "")}");
                    }
                }
            }
        }
        finally
        {
            ComputeResources.UploadCopyThreads = threads;
            ComputeResources.UploadCopyStretchBytes = stretch;
        }

        Check(lines.Count == 0, $"uploads through the staging: {string.Join("; ", lines)}");
    }
}
