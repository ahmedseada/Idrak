// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Operations;

namespace Idrak.Gpu.Vulkan;

// Prompt processing (many rows at once) as kernels: attention over many query rows (attention_tiled, with each row's
// log-sum-exp for training). Which kernel serves a shape is measured on the device, as the other choices
// (VulkanBackend.KernelTuning.cs): the tiled kernels at each candidate width against the decoding attention, so a device
// where the older path is faster keeps it.
internal sealed partial class VulkanBackend
{
    /// <summary>Tests and benchmarks only: the attention for many rows, tiled (true) or the decoding kernel (false), instead of the measured choice.</summary>
    internal static bool? TiledAttentionKernel { get; set; }

    // The choices' own part (WithWidth adds the width): the decoding kernel, the tiled kernel, the KHR cooperative lane over
    // a float16 cache, the cooperative_matrix2 lane (over a float16 cache, or the float32 cache's bfloat16-term one:
    // VulkanBackend.Half.cs).
    private const int TiledDecode = 1, TiledKernel = 2, TiledCoop = 3, TiledCoop2 = 4;
    // ------------------------------------------------------------------ attention over many rows

    // A shape the kernels do not take (a head past AttentionMaxDim, storages past one binding): without a log-sum-exp the
    // decoding path, with one (training) the host's tiled pass, never a missing kernel (its gradient the host's too,
    // VulkanBackend.Training.cs).
    public override void AttentionTiledKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        if (dim <= 0 || dim > VulkanKernels.AttentionMaxDim || steps <= 0 || !Fit(q, keys, values, position, y) || logSumExp is not null && !Fit(logSumExp))
        {
            if (logSumExp is null)
            {
                base.AttentionTiledKernel(q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                return;
            }

            using var h = new HostCall(this, Ops.AttentionTiled);
            Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.AttentionTiled(h[q], h[keys], h[values], h[position], h[y], h[logSumExp], heads, rowsPerHead, steps, capacity,
                dim, scale, variant);
            return;
        }

        if (heads * rowsPerHead <= 0)
        {
            return;
        }

        Span<Storage> all = [q, keys, values, position, y, logSumExp ?? y];
        AttendTiled(half: false, logSumExp is not null ? all : all[..5], heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // Attention for many rows (storages: q, keys, values, position, y, and the log-sum-exp when asked) with the forced,
    // stored, measured or formula's choice; `half`: over a float16 cache (VulkanBackend.Half.cs: its own kernels and keys,
    // variants 4 and 5, and the cooperative lane among the candidates where the device has it).
    private void AttendTiled(bool half, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant)
    {
        int rows = heads * rowsPerHead;
        bool lse = storages.Length == 6;
        if (half && HalfCoopLane == true)
        {
            var coop = HalfCoopKernel(dim) ?? throw new NotSupportedException($"The cooperative lane over a float16 cache of head size {dim} is not offered on {Name}.");
            RunHalfCoop(coop, 1, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        if (half && HalfCoop2Lane == true)
        {
            var coop2 = HalfCoop2Kernel(dim) ?? throw new NotSupportedException($"The cooperative_matrix2 lane over a float16 cache of head size {dim} is not offered on {Name}.");
            RunCoopAttention(coop2, VulkanKernels.HalfCoop2Tile, 1, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        if (!half && !lse && FloatCoopLane == true)
        {
            var coop = FloatCoopKernel(dim) ?? throw new NotSupportedException($"The cooperative_matrix2 prompt lane over a float32 cache of head size {dim} is not offered on {Name}.");
            RunFloatCoop(coop, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        int fallback = WithWidth(Width, TiledKernel);
        int choice;
        if (TiledAttentionKernel is bool forced)
        {
            choice = forced || lse ? fallback : WithWidth(Width, TiledDecode);
        }
        else
        {
            // A window shorter than the capacity under a key of its own (variants 2 and 3, the window last; a float16
            // cache's 4 and 5). The cooperative lanes among the candidates move the key (a float16 cache's KHR one 16
            // more, cooperative_matrix2's, the float32 cache's among them, 32 more), so a choice measured without them is
            // measured again.
            bool windowed = variant.Window > 0 && variant.Window < capacity;
            int lane = half ? (HalfCoopOffers(dim) ? 16 : 0) + (HalfCoop2Offers(dim) ? 32 : 0) : !lse && FloatCoopOffers(dim) ? 32 : 0;
            var key = windowed
                ? new VulkanTuneKey(VulkanTuneOp.TiledAttention, (half ? HalfTiledVariant + 1 : lse ? 3 : 2) + lane, rows, rowsPerHead, steps, capacity, dim, variant.Window)
                : new VulkanTuneKey(VulkanTuneOp.TiledAttention, (half ? HalfTiledVariant : lse ? 1 : 0) + lane, rows, rowsPerHead, steps, capacity, dim);
            if (!TryTuned(key, out choice) || !TiledAttentionValid(choice, lse, half, dim))
            {
                choice = fallback;
                if (CanTune)
                {
                    choice = TuneTiledAttention(key, half, storages.ToArray(), fallback, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                }
            }
        }

        RunTiledAttention(half, choice, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // Whether a choice (a stored one too) can run here: the tiled kernel at a candidate width, the decoding kernel where
    // no log-sum-exp is asked for, or a cooperative lane where the device has it.
    private bool TiledAttentionValid(int choice, bool lse, bool half, int dim) => (choice & Rest) switch
    {
        TiledKernel => CandidateWidth(WidthOf(choice)),
        TiledDecode => !lse,
        TiledCoop => half && HalfCoopOffers(dim),
        TiledCoop2 => half ? HalfCoop2Offers(dim) : !lse && FloatCoopOffers(dim),
        _ => false,
    };

    // Whether the cooperative lane over a float16 cache, or the float32 cache's (prompts without a log-sum-exp), is a
    // candidate for head size `dim` (offered, not refused).
    private bool HalfCoopOffers(int dim) => HalfCoopLane != false && HalfCoopKernel(dim) is not null;

    private bool HalfCoop2Offers(int dim) => HalfCoop2Lane != false && HalfCoop2Kernel(dim) is not null;

    private bool FloatCoopOffers(int dim) => FloatCoopLane != false && FloatCoopKernel(dim) is not null;

    // Measures the tiled kernel at each candidate width (and the decoding kernel without a log-sum-exp) over a nearly
    // full cache: the position read from a scratch storage holding capacity - steps, so the last row sees every position
    // (where attention costs most), the outputs written to scratch storages. The decoding kernel's own choice (its
    // splits) is settled first, outside the timing, unless at its formula's choice it is past the margin of the quickest
    // other candidate (FamilyOutpaced): the route is then measured without it.
    private int TuneTiledAttention(VulkanTuneKey key, bool half, Storage[] storages, int fallback, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant)
    {
        bool lse = storages.Length == 6;
        var candidates = CandidateWidths.Select(w => WithWidth(w, TiledKernel)).ToList();
        if (!lse)
        {
            candidates.Add(WithWidth(Width, TiledDecode));
        }

        if (half && HalfCoopOffers(dim))
        {
            candidates.Add(WithWidth(Width, TiledCoop));
        }

        if (half ? HalfCoop2Offers(dim) : !lse && FloatCoopOffers(dim))
        {
            candidates.Add(WithWidth(Width, TiledCoop2));
        }

        int chosen = fallback;
        int[] lengths = [0, 0, 0, 1, storages[4].Length, .. lse ? new[] { storages[5].Length } : []];
        WithScratch(lengths, scratch =>
        {
            Fill(scratch[3], 1, Math.Max(0, capacity - steps));
            var bound = new Storage[storages.Length];
            for (int i = 0; i < bound.Length; i++)
            {
                bound[i] = scratch[i] ?? storages[i];
            }

            void Run(int c) => RunTiledAttention(half, c, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            int decode = WithWidth(Width, TiledDecode);
            if (!lse && FamilyOutpaced(key, [.. candidates], decode, Run))
            {
                candidates.Remove(decode);                                 // route first: past the margin, its own choice unmeasured
            }
            else if (!lse)
            {
                Run(decode);                                               // its own choice settled first, outside the timing
            }

            chosen = Tune(key, [.. candidates], CandidateWidths[0] == Width ? 0 : -1, Run);
        });
        return chosen;
    }

    // Runs attention for many rows with `choice`: the decoding kernel, or the tiled kernel at its width (a workgroup per
    // block of TiledAttentionRows rows of a head, at most what the device takes; the kernel loops over the rest).
    private void RunTiledAttention(bool half, int choice, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant)
    {
        if ((choice & Rest) == TiledCoop2)
        {
            if (half)
            {
                RunCoopAttention(HalfCoop2Kernel(dim)!, VulkanKernels.HalfCoop2Tile, 1, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }
            else
            {
                RunFloatCoop(FloatCoopKernel(dim)!, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }

            return;
        }

        if ((choice & Rest) == TiledCoop)
        {
            RunHalfCoop(HalfCoopKernel(dim)!, 1, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        if ((choice & Rest) == TiledDecode)
        {
            if (half)
            {
                Attend(AttentionKernel.Half(VulkanKernels.HalfForm.Decode), HalfDecodeFormat, storages[..5], heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }
            else
            {
                Attend(VulkanKernels.AttentionDecodeKernel, 0, storages[..5], heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }

            return;
        }

        int width = WidthOf(choice), rowsPerBlock = VulkanKernels.TiledAttentionRows(width);
        long blocks = (long)heads * ((rowsPerHead + rowsPerBlock - 1) / rowsPerBlock);
        Span<byte> b = stackalloc byte[32];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(variant.Window).F(variant.Softcap).Bytes;

        if (half)
        {
            RunAt(AttentionKernel.Half(VulkanKernels.HalfForm.Tiled), width, RowGroups(blocks), 1, 1, storages, push);
        }
        else
        {
            RunAt(storages.Length == 6 ? VulkanKernels.AttentionTiledLseKernel : VulkanKernels.AttentionTiledKernel, width, RowGroups(blocks), 1, 1, storages, push);
        }
    }
}
