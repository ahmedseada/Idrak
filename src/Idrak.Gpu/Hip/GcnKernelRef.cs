// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

/// <summary>
/// One of <see cref="GcnKernels.All"/> by name, its index there found once, the list walked in order, so an operation
/// reads the loaded set's slot at that index (HipBackend.Gcn) instead of looking its name up on every call. A name
/// GcnKernels.All does not hold fails as not registered.
/// </summary>
internal sealed class GcnKernelRef(string name)
{
    private int _index = -1;

    /// <summary>The kernel's name, as GcnKernels.All writes it.</summary>
    public string Name { get; } = name;

    /// <summary>The kernel's index in <see cref="GcnKernels.All"/>, found the first time.</summary>
    /// <exception cref="InvalidOperationException">No kernel of GcnKernels.All has the name.</exception>
    public int Index => _index >= 0 ? _index : Resolve();

    public override string ToString() => Name;

    private int Resolve()
    {
        var all = GcnKernels.All;
        for (int i = 0; i < all.Count; i++)
        {
            if (string.Equals(all[i].Name, Name, StringComparison.Ordinal))
            {
                return _index = i;
            }
        }

        throw new InvalidOperationException($"HIP kernel '{Name}' is not registered: GcnKernels.All holds no kernel of that name.");
    }
}
