// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The norms over a gain kept as stored in a type of its own (RmsNormAffine, AddRmsNormAffine, RmsNormRope and its pair;
// LayerNormFused over a stored gain, shift or both of one type):
// the float32 kernels' generators with the gain read through the type's reader (VulkanKernels.Gains.cs), so each output is
// the float32 gain's bits; the kernels held in the type's plan (its Norms slot on this device). A type the reader does not
// read here, rows not of whole pattern blocks, or a float64 gain stay the host's norm (never a wider copy). The heads' pass
// (NormRopeHeads) over both gains of one type read a value at a time runs the type's kernel of the float32 pass's measured
// candidate (VulkanBackend.Fused.cs); other gains: it declines, and its caller's composition runs these norms.
internal sealed partial class VulkanBackend
{
    /// <summary>The stored-gain norms, an index of <see cref="StoredNormKernels"/>.</summary>
    private enum StoredNorm
    {
        Affine,
        AddAffine,
        Rope,
        RopePair,

        /// <summary>The layer norm (layer_norm) over a stored gain and shift of one type.</summary>
        LayerNorm,

        /// <summary>The layer norm over a stored gain, the shift float32's words.</summary>
        LayerNormGain,

        /// <summary>The layer norm over a stored shift, the gain float32's words.</summary>
        LayerNormShift,
    }

    /// <summary>
    /// One type's norm kernels on a device: by norm (<see cref="StoredNorm"/>) and form (0 an invocation a row, 1 a workgroup
    /// a row through workgroup memory, 2 a workgroup a row finished by the subgroup butterfly where the device has it), all
    /// made at once the first time a norm reads the type.
    /// </summary>
    private sealed class StoredNormKernels(VulkanKernel?[,] kernels, VulkanKernel?[] heads)
    {
        public VulkanKernel? this[StoredNorm norm, int form] => kernels[(int)norm, form];

        /// <summary>The heads' pass (NormRopeHeads) over both gains of the type by the candidate whose place (HeadSlot) is <paramref name="at"/>; null where the type is not read a value at a time.</summary>
        public VulkanKernel? Heads(int at) => (uint)at < (uint)heads.Length ? heads[at] : null;
    }

    /// <summary>Whether this device's norms read a gain of <paramref name="description"/> over rows of <paramref name="cols"/> in registers (tests).</summary>
    internal bool ReadsGain(TypeDescription? description, int cols, int half = -1, bool interleaved = false) =>
        ReaderOf(description) is { } reader && VulkanKernels.GainBlocks(reader, cols, half, interleaved);

    // The stored-gain norm `norm` over `storages` (its float32 kernel's bindings and push constants): the float32 kernel's
    // measured form at the shape (narrow or a workgroup a row: the same bits either way, RowWork), else its formula's.
    // False where it does not run here (the host's then). The layer norms read their operands a value at a time or a row's
    // pattern blocks (GainRead.Columns); the others a row's pattern blocks.
    private bool StoredGainRows(StoredNorm norm, Storage gain, string float32Kernel, int rows, int cols, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push,
        int half = -1, bool interleaved = false)
    {
        if (rows <= 0 || ReaderOf(gain.Description) is not { } reader || !Fit(storages)
            || !(norm >= StoredNorm.LayerNorm ? VulkanKernels.ReadsRows(reader, cols) : VulkanKernels.GainBlocks(reader, cols, half, interleaved)))
        {
            return false;
        }

        var kernels = Kept(VulkanTypePlan.Of(gain.Description!)).Form(VulkanForm.Norms, () => MakeStoredNorms(reader));
        var key = RowsKey(StableId(float32Kernel), rows, cols);
        int choice = TryTuned(key, out int known) || TryLentKnown(key, out known) ? known : cols <= Width / 4 ? RowsNarrow : 0;
        if (choice == RowsNarrow)
        {
            Dispatch(kernels[norm, 0]!, GridGroups(rows), 1, 1, storages, push);
        }
        else
        {
            DispatchKernel(SubgroupsOf(choice) && kernels[norm, 2] is { } butterfly ? butterfly : kernels[norm, 1]!, RowGroups(rows), 1, 1, storages, push);
        }

        return true;
    }

    // Every stored-gain norm of `reader`'s type at this device's width: an invocation a row, a workgroup a row through
    // workgroup memory, and (where this backend has subgroup shuffles) finished by the butterfly.
    private StoredNormKernels MakeStoredNorms(VulkanReader reader)
    {
        int butterfly = Limits.SubgroupReductions ? Math.Min(Width, Limits.Butterfly) : 0;
        var kernels = new VulkanKernel?[7, 3];
        string type = reader.Description.KeyNumber.ToString("x8", System.Globalization.CultureInfo.InvariantCulture);
        for (int form = 0; form < 3; form++)
        {
            if (form == 2 && butterfly == 0)
            {
                continue;
            }

            bool narrow = form == 0;
            int finish = form == 2 ? butterfly : 0;
            string tail = (narrow ? "_narrow_" : "_") + type;
            kernels[(int)StoredNorm.Affine, form] = Made(VulkanKernels.BuiltAt(() => VulkanKernels.RmsNormAffine("rms_norm_affine" + tail, narrow, reader), Width, finish));
            kernels[(int)StoredNorm.AddAffine, form] = Made(VulkanKernels.BuiltAt(() => VulkanKernels.AddRmsNormAffine("add_rms_norm_affine" + tail, narrow, reader), Width, finish));
            kernels[(int)StoredNorm.Rope, form] = Made(VulkanKernels.BuiltAt(() => VulkanKernels.NormRope("rms_norm_rope" + tail, pair: false, narrow, reader), Width, finish));
            kernels[(int)StoredNorm.RopePair, form] = Made(VulkanKernels.BuiltAt(() => VulkanKernels.NormRope("rms_norm_rope_pair" + tail, pair: true, narrow, reader), Width, finish));
            for (int stored = 1; stored <= 3; stored++)
            {
                int kept = stored;
                var layerNorm = stored == 3 ? StoredNorm.LayerNorm : stored == 1 ? StoredNorm.LayerNormGain : StoredNorm.LayerNormShift;
                kernels[(int)layerNorm, form] = Made(VulkanKernels.BuiltAt(() => VulkanKernels.LayerNorm($"layer_norm{tail}_{kept}", stats: false, narrow, reader, kept), Width, finish));
            }
        }

        // The heads' pass, one kernel a candidate of the float32 pass (HeadRowCandidates) at the candidate's place (HeadSlot),
        // each as KernelAt and HeadTeamsKernel build the float32 one: the gains read a value at a time.
        var candidates = HeadRowCandidates;
        var heads = new VulkanKernel?[HeadSlots];
        for (int at = 0; VulkanKernels.ReadsElements(reader) && at < candidates.Length; at++)
        {
            int choice = candidates[at], width = WidthOf(choice);
            heads[HeadSlot(choice)] = (choice & HeadTeams) == 0
                ? Made(VulkanKernels.BuiltAt(() => VulkanKernels.NormRopeHeads("norm_rope_heads_" + type, reader), width,
                    SubgroupsOf(choice) ? Math.Min(width, Limits.Butterfly) : 0))
                : Made(VulkanKernels.NormRopeHeadsTeams(width, Limits.Butterfly, reader));
        }

        return new StoredNormKernels(kernels, heads);

        static VulkanKernel Made(SpirvKernel built) => new(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes);
    }
}
