// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A recorded command's name with the diagnostics it takes, made once for each kernel (VulkanKernel.Command) and for the
/// copies and fills: <c>IDRAK_VULKAN_BARRIER_KERNELS=a,b</c> (a barrier before every command of these names, "copy" and
/// "fill" for copies and fills: the names read once, as the command is made) and <c>IDRAK_VULKAN_KERNEL_LOG=FILE</c> (its
/// name written once, the first time it is recorded).
/// </summary>
internal sealed class VulkanRecordedCommand
{
    private static readonly string[] BarrierNames = Environment.GetEnvironmentVariable("IDRAK_VULKAN_BARRIER_KERNELS") is { Length: > 0 } names
        ? names.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) : [];

    private int _logged;

    public VulkanRecordedCommand(string name)
    {
        Name = name;
        foreach (string barrier in BarrierNames)
        {
            Barrier |= string.Equals(barrier, name, StringComparison.Ordinal);    // the setting's names, read as the command is made
        }
    }

    /// <summary>The copies' own.</summary>
    public static VulkanRecordedCommand Copy { get; } = new("copy");

    /// <summary>The fills' own.</summary>
    public static VulkanRecordedCommand Fill { get; } = new("fill");

    /// <summary>The command's name (a kernel's, or "copy" and "fill").</summary>
    public string Name { get; }

    /// <summary>Whether a barrier goes before every command of it (IDRAK_VULKAN_BARRIER_KERNELS names it).</summary>
    public bool Barrier { get; }

    /// <summary>True the first time it is asked, false after (IDRAK_VULKAN_KERNEL_LOG writes its name once).</summary>
    public bool FirstLogged() => Interlocked.Exchange(ref _logged, 1) == 0;
}
