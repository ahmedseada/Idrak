// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// What HIP's kernels run as and which of the library's did not load, recorded with the device's proof (DeviceProof), as
// CUDA's and Vulkan's: KernelPaths names the GCN target the code object was written for, its format, where it came from
// and how many kernels it holds, each format the runtime refused before it, each kernel left out with its reason (its
// operation through the host fallback: a launch the device's limits or IDRAK_HIP_ARGUMENT_BYTES cannot take) and what
// IDRAK_HIP_HIDE took away; with no kernels, why. KernelFailures lists the loads the library's own code should have made on
// this device and did not (a generator's fault, never a setting's or the device's limits): kernels that do not assemble
// for a target a family handles, a code object whose metadata does not declare its kernels as written, and a code object
// the runtime refused in every format for the target it reports. The proof fails on each.
internal sealed unsafe partial class HipBackend
{
    // The library's loads that should have been made and were not (KernelFailures), each once.
    private readonly List<string> _kernelFailures = [];

    // Keeps a load's failure (KernelFailures).
    private void KeepKernelFailure(string line)
    {
        lock (_kernelFailures)
        {
            _kernelFailures.Add(line);
        }
    }

    /// <summary>
    /// What this device's kernels run as (the proof records it): the GCN target, the code object's format and origin and
    /// its kernels, each format refused first, each kernel left out with its reason, and IDRAK_HIP_HIDE's settings; with no
    /// kernels, why.
    /// </summary>
    public override IReadOnlyList<string> KernelPaths
    {
        get
        {
            var set = KernelSet;
            return PathLines(set is null ? null : (set.Target.ToString(), set.Format, set.FromCache, set.Functions.Count, set.Refused, set.Withheld),
                KernelsUnavailableReason, Environment.GetEnvironmentVariable(HideVariable));
        }
    }

    /// <summary>The library's loads that did not succeed for a reason neither a setting nor the device's limits give (the proof fails on each).</summary>
    public override IReadOnlyList<string> KernelFailures
    {
        get
        {
            _ = KernelSet;                                                     // loaded (or tried) first
            lock (_kernelFailures)
            {
                return [.. _kernelFailures];
            }
        }
    }

    /// <summary>
    /// KernelPaths' lines from a loaded set's target, format, origin, kernel count, formats refused and kernels left out
    /// (each "name: reason", "; " between them), or, with no set, <paramref name="unavailable"/>; then IDRAK_HIP_HIDE's
    /// <paramref name="hide"/> where set. Pure, for tests.
    /// </summary>
    internal static IReadOnlyList<string> PathLines((string Target, int Format, bool FromCache, int Kernels, string Refused, string Withheld)? set, string? unavailable,
        string? hide)
    {
        var lines = new List<string>();
        if (set is { } s)
        {
            lines.Add(string.Create(CultureInfo.InvariantCulture,
                $"GCN {s.Target}, code object v{s.Format} ({(s.FromCache ? "from the kernel cache" : "assembled")}), {s.Kernels} kernels"));
            if (s.Refused.Length > 0)
            {
                lines.Add($"refused before it: {s.Refused}");
            }

            foreach (string kernel in s.Withheld.Split("; ", StringSplitOptions.RemoveEmptyEntries))
            {
                lines.Add($"left out (its operation through the host fallback): {kernel}");
            }
        }
        else
        {
            lines.Add($"no GCN kernels: {unavailable ?? "not loaded"}");
        }

        if (!string.IsNullOrWhiteSpace(hide))
        {
            lines.Add($"{HideVariable}: {hide.Trim()}");
        }

        return lines;
    }
}
