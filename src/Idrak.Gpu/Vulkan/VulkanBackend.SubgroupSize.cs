// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Subgroup size control (VK_EXT_subgroup_size_control, core in Vulkan 1.3). Where the device reports it (the
// subgroupSizeControl feature, and compute among requiredSubgroupSizeStages), the feature is enabled when the device is
// created, and a kernel that uses subgroup operations may have its pipeline require one of the sizes the device runs
// (minSubgroupSize to maxSubgroupSize; whole subgroups too where computeFullSubgroups is reported). Which size, or the
// device's default, is measured per kernel and width the first time the kernel runs (the existing tuning pattern: every
// candidate on the real inputs writing scratch copies of the outputs, the default kept unless another is clearly
// faster) and stored with the other kernel choices. The kernels' reductions read the subgroup size at run time, so a
// pipeline of any size computes the same thing (summed in a different order when the size differs). Devices without
// the feature, and IDRAK_VULKAN_HIDE=sizecontrol, keep every pipeline as it was.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>What a device reports of subgroup size control.</summary>
    /// <param name="Enabled">The feature is reported and compute is among requiredSubgroupSizeStages: enabled at device creation.</param>
    /// <param name="Extension">Enabled through VK_EXT_subgroup_size_control (else as core Vulkan 1.3).</param>
    /// <param name="FullSubgroups">computeFullSubgroups: sized pipelines also require whole subgroups.</param>
    internal readonly record struct SubgroupSizeSupport(bool Enabled, bool Extension, bool FullSubgroups);

    /// <summary>Tests: false makes backends created afterwards leave subgroup size control off (as IDRAK_VULKAN_HIDE=sizecontrol).</summary>
    internal static bool? SubgroupSizeControlOverride { get; set; }

    private readonly SubgroupSizeSupport _sizeControl;

    // The kernels this device chose a size for, in the order chosen (each kernel holds its choice here at this device's
    // ordinal: VulkanKernel.Sized); for the device listing and tests. Guarded by itself.
    private readonly List<VulkanKernel> _sized = [];

    // The sizes a kernel of each workgroup width may require, at log2 of the width (SizeCandidatesAt): made up front from
    // the device's fixed facts.
    private int[][]? _sizeCandidates;

    /// <summary>Whether subgroup size control is enabled on this device.</summary>
    internal bool SubgroupSizeControl => _sizeControl.Enabled;

    /// <summary>Whether sized pipelines also require whole subgroups (computeFullSubgroups).</summary>
    internal bool FullSubgroups => _sizeControl.FullSubgroups;

    /// <summary>
    /// The subgroup sizes a kernel of workgroup width <paramref name="width"/> may require here: the powers of two from
    /// minSubgroupSize to maxSubgroupSize that divide the width and of which maxComputeWorkgroupSubgroups cover it (none
    /// without subgroup size control).
    /// </summary>
    internal int[] SubgroupSizeCandidates(int width)
    {
        if (!_sizeControl.Enabled || width <= 0)
        {
            return [];
        }

        var sizes = new List<int>();
        for (long s = Math.Max(Facts.MinSubgroupSize, 1); s <= Facts.MaxSubgroupSize; s *= 2)
        {
            if ((s & (s - 1)) == 0 && s <= width && width % s == 0
                && (Facts.MaxComputeWorkgroupSubgroups == 0 || width <= s * Facts.MaxComputeWorkgroupSubgroups))
            {
                sizes.Add((int)s);
            }
        }

        return [.. sizes];
    }

    // SubgroupSizeCandidates(width) at log2 of a power-of-two width, made for every width up front (they follow from the
    // device's fixed facts): a dispatch whose size is not measured (IDRAK_AUTOTUNE=0, or inside another measurement) reads
    // them on every call. A width that is no power of two takes none.
    private int[] SizeCandidatesAt(int width)
    {
        var all = Volatile.Read(ref _sizeCandidates);
        if (all is null)
        {
            all = new int[31][];
            for (int bits = 0; bits < all.Length; bits++)
            {
                all[bits] = SubgroupSizeCandidates(1 << bits);
            }

            Volatile.Write(ref _sizeCandidates, all);
        }

        return width > 0 && (width & (width - 1)) == 0 ? all[System.Numerics.BitOperations.Log2((uint)width)] : [];
    }

    // Whether a kernel of workgroup width `width` may require subgroups of `size` here (SubgroupSizeCandidates' test).
    private bool SizeCandidate(int width, int size)
    {
        if (!_sizeControl.Enabled || width <= 0 || size <= 0)
        {
            return false;
        }

        long s = size;
        return (s & (s - 1)) == 0 && s >= Math.Max(Facts.MinSubgroupSize, 1) && s <= Facts.MaxSubgroupSize && s <= width && width % s == 0
            && (Facts.MaxComputeWorkgroupSubgroups == 0 || width <= s * Facts.MaxComputeWorkgroupSubgroups);
    }

    /// <summary>The subgroup size chosen for kernel <paramref name="name"/> (0: the device's default), or null when none
    /// was chosen for it (for tests and diagnostics).</summary>
    internal int? ChosenSubgroupSize(string name)
    {
        lock (_sized)
        {
            foreach (var kernel in _sized)
            {
                if (kernel.Name == name && SizedHere(kernel) is { } chosen)
                {
                    return chosen.RequiredSubgroupSize;                    // (tests: by its name)
                }
            }
        }

        return null;
    }

    /// <summary>
    /// The subgroup sizes measured so far, for device listings: "3 kernels: 2 at 32, 1 at the default" (none measured: "none
    /// measured yet").
    /// </summary>
    internal string DescribeSubgroupChoices()
    {
        var counts = new int[32];                                           // by log2 of the size, the default (0) at 0's place apart
        int defaults = 0, total = 0;
        lock (_sized)
        {
            foreach (var kernel in _sized)
            {
                if (SizedHere(kernel) is { } chosen)
                {
                    total++;
                    _ = chosen.RequiredSubgroupSize == 0 ? defaults++ : counts[System.Numerics.BitOperations.Log2((uint)chosen.RequiredSubgroupSize)]++;
                }
            }
        }

        var parts = new List<string>();
        if (defaults > 0)
        {
            parts.Add($"{defaults} at the default");
        }

        for (int bits = 0; bits < counts.Length; bits++)
        {
            if (counts[bits] > 0)
            {
                parts.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{counts[bits]} at {1 << bits}"));
            }
        }

        return total == 0 ? "none measured yet"
            : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{total} kernel{(total == 1 ? "" : "s")}: {string.Join(", ", parts)}");
    }

    // Dispatches a generated kernel: its sized variant where subgroup size control is on and it uses subgroup
    // operations (the size measured on its first run here) unless it keeps the default size, else the kernel itself.
    private void DispatchKernel(VulkanKernel kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        if (_sizeControl.Enabled && kernel.UsesSubgroups && !kernel.DefaultSubgroupSize)
        {
            kernel = Sized(kernel, groupsX, groupsY, groupsZ, storages, push);
        }

        Dispatch(kernel, groupsX, groupsY, groupsZ, storages, push);
    }

    // The variant of `kernel` to run: known, stored, or measured now (the default while measuring is impossible).
    private VulkanKernel Sized(VulkanKernel kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        if (kernel.LastSized is SizedChoice last && ReferenceEquals(last.Owner, this))
        {
            return last.Kernel;                                                // looked up without a lock
        }

        if (SizedHere(kernel) is { } known)
        {
            return known;
        }

        int width = kernel.LocalSizeX;
        int[] sizes = SizeCandidatesAt(width);
        if (sizes.Length == 0)
        {
            return Remember(kernel, 0);
        }

        if (OneSubgroupSize(sizes) && !VulkanHide.Process.SubgroupSizesAll)
        {
            // A device of one subgroup size runs the kernel at it whatever it asks: its default (IDRAK_VULKAN_HIDE's
            // subgroup.all measures the size required, with whole subgroups, against it, as before).
            if (VulkanBackend.LogTuning)
            {
                Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"idrak tune SubgroupSize {kernel.Name} at width {width}: the device's one subgroup size ({sizes[0]}): its default, not measured"));
            }

            return Remember(kernel, 0);
        }

        var key = new VulkanTuneKey(VulkanTuneOp.SubgroupSize, StableId(kernel.Name), width, (int)Facts.MinSubgroupSize, (int)Facts.MaxSubgroupSize);
        if (TryTuned(key, out int choice) && (choice == 0 || SizeCandidate(width, choice)))
        {
            return Remember(kernel, choice);
        }

        if (!CanTune)
        {
            // Measured on a later run: inside a measurement, or while a graph is recorded (nothing recorded runs, so the
            // default is not kept for the process unmeasured: a later process reaching the kernel outside a recording would
            // measure it, a choice this one never stored).
            return kernel;
        }

        return Remember(kernel, MeasureSized(key, kernel, sizes, groupsX, groupsY, groupsZ, storages, push));
    }

    /// <summary>
    /// Whether a kernel's subgroup sizes (<paramref name="sizes"/>: those it may require here) are the device's one size
    /// (its least and most the same): the default runs at it, and where such a device was measured the size required with
    /// whole subgroups built the same code as the default (its pipelines' statistics: registers, binary and shared memory
    /// alike, kernel by kernel), so the measurement built one kernel twice and timed it against itself.
    /// </summary>
    internal bool OneSubgroupSize(int[] sizes) => OneSubgroupSize(sizes, Facts.MinSubgroupSize, Facts.MaxSubgroupSize);

    /// <summary>OneSubgroupSize at a device's least and most subgroup sizes (tests: any device).</summary>
    internal static bool OneSubgroupSize(int[] sizes, long least, long most) => sizes.Length == 1 && least == most && sizes[0] == least;

    // Measures the candidates: the device's default (0), then each size it may require. Kept apart from Sized so a
    // dispatch that finds its choice makes no closure.
    private int MeasureSized(VulkanTuneKey key, VulkanKernel kernel, int[] sizes, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages,
        ReadOnlySpan<byte> push)
    {
        var pushed = push.ToArray();
        return TuneWithScratch(key, [0, .. sizes], 0, storages.ToArray(), kernel.Writes,
            (size, bound) => Dispatch(Variant(kernel, size), groupsX, groupsY, groupsZ, bound, pushed));
    }

    private VulkanKernel Remember(VulkanKernel kernel, int size)
    {
        var chosen = Variant(kernel, size);
        var slots = Volatile.Read(ref kernel.Sized) ?? Interlocked.CompareExchange(ref kernel.Sized, new object?[DeviceCount], null) ?? kernel.Sized!;
        lock (_sized)
        {
            if (SizedHere(kernel) is null)
            {
                _sized.Add(kernel);
            }

            Volatile.Write(ref slots[_ordinal], new SizedChoice(this, chosen));
        }

        kernel.LastSized = slots[_ordinal];
        return chosen;
    }

    // The variant this device chose for `kernel` (held by the kernel at this device's ordinal), or null.
    private VulkanKernel? SizedHere(VulkanKernel kernel) =>
        Volatile.Read(ref kernel.Sized) is { } slots && Volatile.Read(ref slots[_ordinal]) is SizedChoice { } mine && ReferenceEquals(mine.Owner, this) ? mine.Kernel : null;

    // The variant a backend chose for a kernel (kept on the kernel for the backend that chose last).
    private sealed record SizedChoice(VulkanBackend Owner, VulkanKernel Kernel);

    // `kernel` with its pipeline requiring subgroups of `size` (the kernel itself for 0), made once.
    private VulkanKernel Variant(VulkanKernel kernel, int size)
    {
        if (size == 0)
        {
            return kernel;
        }

        // The kernel's variants at log2 of the size (the same on every device), each made the first time a size is run.
        var variants = Volatile.Read(ref kernel.SizeVariants) ?? Interlocked.CompareExchange(ref kernel.SizeVariants, new VulkanKernel?[32], null) ?? kernel.SizeVariants!;
        int at = System.Numerics.BitOperations.Log2((uint)size);
        lock (variants)
        {
            return variants[at] ??= new VulkanKernel(kernel, size);
        }
    }
}
