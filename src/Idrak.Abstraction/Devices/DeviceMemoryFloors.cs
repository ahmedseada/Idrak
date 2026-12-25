// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The device memory a CUDA, Vulkan or HIP device keeps free (<see cref="ComputeResources.GpuMemoryReserve"/>) and keeps free
/// when offloaded tensors come back (<see cref="ComputeResources.OffloadReturnHeadroom"/>): the setting where given, else the
/// larger of the device's share and the floor, the floor's own setting where given, else what the device measured. No
/// figure of a card or a size: the share is of what the device reports, the floor is measured on it.
/// <list type="bullet">
/// <item>The reserve's floor protects the driver's own memory for this process, which grows as kernels load and run (their
/// code, the driver's scratch and its own pools): what the driver took for the backend beyond Idrak's own allocations
/// while it opened the device and loaded or ran its first kernels (<see cref="DriverGrowth"/>), so the same growth again
/// still finds room rather than paging device memory out.</item>
/// <item>The return headroom's floor protects the next step after offloaded tensors come back: the most a step has
/// needed above what was in use when it began (its activations, the staged copies of weights still offloaded, its
/// scratch; <see cref="MemoryAccountant.TakeTransient"/>), so the tensors that came back are not pushed straight out
/// again.</item>
/// </list>
/// Nothing measured yet (a device that reports nothing, a step not run yet): the floor is 0, the share alone.
/// </summary>
internal static class DeviceMemoryFloors
{
    /// <summary>The reserve's share of the device: a sixteenth.</summary>
    internal const int ReserveShare = 16;

    /// <summary>The return headroom's share of the device: an eighth.</summary>
    internal const int HeadroomShare = 8;

    /// <summary>The memory kept free on a device of <paramref name="total"/> bytes: <paramref name="setting"/>, else the larger of its share and the floor (<paramref name="floor"/>, else <paramref name="measured"/>).</summary>
    internal static long Reserve(long? setting, long? floor, long measured, long total) => setting ?? Math.Max(Math.Max(0, floor ?? measured), Math.Max(0, total) / ReserveShare);

    /// <summary>The memory kept free when offloaded tensors come back: as <see cref="Reserve"/>, with the headroom's share.</summary>
    internal static long Headroom(long? setting, long? floor, long measured, long total) => setting ?? Math.Max(Math.Max(0, floor ?? measured), Math.Max(0, total) / HeadroomShare);

    /// <summary>What the driver took between two readings of its free memory beyond <paramref name="allocated"/> bytes Idrak allocated between them (never below 0).</summary>
    internal static long DriverGrowth(long freeBefore, long freeAfter, long allocated) => Math.Max(0, freeBefore - freeAfter - Math.Max(0, allocated));

    /// <summary>
    /// A window toward a device's reserve floor closed (CUDA's and HIP's DriverTook): <paramref name="floor"/> raised by what
    /// the driver took in it (its free memory <paramref name="freeBefore"/> then <paramref name="freeAfter"/>) less what the
    /// process's backends took from it meanwhile (the bytes they held, <paramref name="heldBefore"/> then
    /// <paramref name="heldAfter"/>: another thread's allocations are Idrak's, not the driver's), then kept at most what the
    /// device of <paramref name="total"/> bytes holds outside the library now (its total less its free memory less what they
    /// hold). Atomic against other windows closing at once.
    /// </summary>
    internal static void AddDriverGrowth(ref long floor, long freeBefore, long freeAfter, long heldBefore, long heldAfter, long total)
    {
        long growth = DriverGrowth(freeBefore, freeAfter, heldAfter - heldBefore);
        long outside = Math.Max(0, total - freeAfter - heldAfter);
        for (long seen = Interlocked.Read(ref floor); ;)
        {
            long next = Math.Min(seen + growth, outside);
            long found = Interlocked.CompareExchange(ref floor, next, seen);
            if (found == seen)
            {
                return;
            }

            seen = found;
        }
    }
}
