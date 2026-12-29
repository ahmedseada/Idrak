// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Hip;

namespace Idrak.Gpu.Abstractions;

/// <summary>What runs the stored types' kernels: the HIP backend, or a test's interpreter.</summary>
internal interface IGcnStoredHost
{
    /// <summary>The most blocks a launch takes in x and y.</summary>
    (int X, int Y) MostBlocks { get; }

    /// <summary>The local memory a block may declare, in bytes.</summary>
    int LocalMemory { get; }

    /// <summary>Whether launches are named (a profile is running): a name is written only then.</summary>
    bool Named { get; }

    /// <summary>The device address of <paramref name="words"/>, copied to it and kept while the host lives.</summary>
    ulong Keep(int[] words);

    /// <summary>What <see cref="Remember"/> was given under <paramref name="key"/>, here or in an earlier process of the same library build on the same device and driver; null: nothing.</summary>
    string? Recall(string key);

    /// <summary>Keeps <paramref name="answer"/>, one line that follows from <paramref name="key"/>, the library's build and the device, for <see cref="Recall"/>.</summary>
    void Remember(string key, string answer);

    /// <summary>
    /// <paramref name="kernel"/> made ready, or null when it does not fit the device: <paramref name="exhausted"/> 'v' (vector registers), 's' (scalar ones) or 'c'
    /// (its code, longer than a branch reaches). <paramref name="kept"/>: what <see cref="LoadKept"/> finds it by without its text (null: it is not kept).
    /// </summary>
    object? Load(GcnKernelSource kernel, out char exhausted, out string? kept);

    /// <summary>The kernel <see cref="Load"/> kept as <paramref name="kept"/>, made ready; null when it is no longer there or no longer loads.</summary>
    object? LoadKept(string kept);

    /// <summary>Whether <paramref name="kernel"/> fits the device, as <see cref="Load"/> says it (nothing is loaded; called from several threads at once).</summary>
    bool Fits(GcnKernelSource kernel);

    /// <summary>Queues a kernel <see cref="Load"/> gave over <paramref name="blocksX"/> x <paramref name="blocksY"/> blocks; <paramref name="what"/> names it (empty unless <see cref="Named"/>).</summary>
    void Launch(object kernel, int blocksX, int blocksY, ReadOnlySpan<ulong> values, string what, double flops);
}
