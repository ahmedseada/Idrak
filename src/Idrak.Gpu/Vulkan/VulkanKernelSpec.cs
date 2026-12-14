// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// One of the library's generated Vulkan kernels as its generator declares it (a field or an array slot of the generator
/// files, by its operation: never found by name): its name and its build, and each width's and butterfly's built kernel,
/// made the first time it is asked (shared by every device of that width), at the width's and the butterfly's places.
/// </summary>
internal sealed class VulkanKernelSpec(string name, Func<SpirvKernel> build)
{
    // Widths from MinWidth to MaxWidth (powers of two) and butterflies 0 and powers of two to 128: their places.
    private const int Widths = 5, Butterflies = 9;

    private readonly SpirvKernel?[] _built = new SpirvKernel?[Widths * Butterflies];
    private readonly VulkanKernel?[] _kernels = new VulkanKernel?[Widths * Butterflies];

    /// <summary>The kernel's name (its entry's, the dump's file).</summary>
    public string Name { get; } = name;

    /// <summary>A number for its name, the same in every process (FNV-1a: the stored choices' key), made with it.</summary>
    public int StableId { get; } = StableIdOf(name);

    /// <summary>A number for <paramref name="name"/> that is the same in every process (FNV-1a).</summary>
    public static int StableIdOf(string name)
    {
        uint hash = 2166136261;
        foreach (char c in name)
        {
            hash = (hash ^ c) * 16777619;
        }

        return (int)(hash & 0x7FFFFFFF);
    }

    /// <summary>Builds it for the generating thread's width and butterfly (VulkanKernels.Building sets them).</summary>
    internal Func<SpirvKernel> Build { get; } = build;

    // A width's and a butterfly's place: log2 of the width past MinWidth's, and 0 for none, else log2 of it plus one.
    private static int Place(int width, int butterfly) =>
        (System.Numerics.BitOperations.Log2((uint)width) - System.Numerics.BitOperations.Log2(VulkanKernels.MinWidth)) * Butterflies
        + (butterfly == 0 ? 0 : System.Numerics.BitOperations.Log2((uint)butterfly) + 1);

    /// <summary>The kernel built for workgroups of <paramref name="width"/> and a butterfly of <paramref name="butterfly"/> (VulkanKernels.Get's rules).</summary>
    public SpirvKernel Built(int width, int butterfly)
    {
        int at = Place(width, butterfly);
        if (Volatile.Read(ref _built[at]) is { } built)
        {
            return built;
        }

        var made = VulkanKernels.Building(width, butterfly, Build);
        return Interlocked.CompareExchange(ref _built[at], made, null) ?? made;
    }

    /// <summary>Its VulkanKernel for the width and butterfly (one for the process: devices of one width share it).</summary>
    public VulkanKernel KernelAt(int width, int butterfly)
    {
        int at = Place(width, butterfly);
        if (Volatile.Read(ref _kernels[at]) is { } kernel)
        {
            return kernel;
        }

        var made = new VulkanKernel(Built(width, butterfly));
        return Interlocked.CompareExchange(ref _kernels[at], made, null) ?? made;
    }
}
