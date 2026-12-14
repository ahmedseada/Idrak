// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

// The CUDA, Vulkan and HIP devices' own plans of a description, held by the description itself beside the CPU's (TypeDescription.Cpu.cs):
// one slot a device kind, each made the first time that kind's backend needs it, by the backend (Idrak.Gpu, which sees these
// internals), and kept by this object, never by the description's value (a description made apart, equal or not, makes
// its own). A copy (`with`) makes its own again: the copy constructor copies none of them. What a plan holds is the
// backend's own type; the slot holds it as an object. No table keyed by the description: the description is the key.
public sealed partial record TypeDescription
{
    private Once<object> cudaPlan;
    private Once<object> vulkanPlan;
    private Once<object> hipPlan;

    /// <summary>CUDA's plan of the description (its own type), made by <paramref name="make"/> the first time, then held.</summary>
    internal T? CudaPlan<T>(Func<TypeDescription, T?> make) where T : class => (T?)cudaPlan.Get(this, make);

    /// <summary>Vulkan's plan of the description (its own type), made by <paramref name="make"/> the first time, then held.</summary>
    internal T? VulkanPlan<T>(Func<TypeDescription, T?> make) where T : class => (T?)vulkanPlan.Get(this, make);

    /// <summary>HIP's plan of the description (its own type), made by <paramref name="make"/> the first time, then held.</summary>
    internal T? HipPlan<T>(Func<TypeDescription, T?> make) where T : class => (T?)hipPlan.Get(this, make);

    /// <summary>
    /// A number for the description's measured choices' keys on a device, the same in every process for the same fields:
    /// FNV-1a over its fingerprint (<see cref="CpuFingerprint"/>, its fields alone), never the order a process first sees
    /// descriptions in (a key saved to disk then names the same type in the next run). 31 bits.
    /// </summary>
    internal int KeyNumber
    {
        get
        {
            uint hash = 2166136261;
            foreach (char c in CpuFingerprint)
            {
                hash = (hash ^ c) * 16777619;
            }

            return (int)(hash & 0x7FFFFFFF);
        }
    }
}
