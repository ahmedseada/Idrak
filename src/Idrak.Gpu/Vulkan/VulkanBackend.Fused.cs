// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Vulkan;

// The fused decoding operations (Backend.FusedKernels) as generated kernels (VulkanKernels.Fused.cs): fewer
// dispatches per token, the same math as the steps they replace. Each returns false where its kernel does not fit
// (storages larger than a binding, kernels off), and the caller then runs the unfused steps.
internal sealed partial class VulkanBackend
{
    /// <summary>Tests: true makes the fused operations decline (callers run the unfused steps), to compare the two.</summary>
    internal static bool FusedOff { get; set; }

    // Operands of a fused dispatch, on the stack (no allocation per dispatch).
    [InlineArray(16)]
    private struct Operands
    {
        private Storage _first;
    }

    // ------------------------------------------------------------------ attention heads: norms, rotation, layout, cache

    [ReadsStored(nameof(gainQ), nameof(gainK), nameof(yk), nameof(yv))]
    public override bool NormRopeHeadsKernel(Storage q, Storage k, Storage v, int batch, int steps, int heads, int kvHeads, int cols,
        Storage? gainQ, float epsQ, float offsetQ, Storage? gainK, float epsK, float offsetK, Storage? cos, Storage? sin, Storage? positions,
        int half, bool interleaved, Storage yq, Storage yk, Storage yv, Storage? position, int capacity, int stride)
    {
        int rot = cos is null ? 0 : half;
        if (FusedOff || cols <= 0 || cols > VulkanKernels.NormRopeMaxCols || batch <= 0 || steps <= 0 || heads <= 0 || kvHeads <= 0
            || (gainQ is null) != (gainK is null) || (cos is null) != (sin is null) || cos is not null && positions is null
            || rot < 0 || 2 * rot > cols || (long)batch * steps * (heads + 2L * kvHeads) > int.MaxValue)
        {
            return false;
        }

        // Gains kept as stored: both of one type the kernels read a value at a time (the type's kernels, the float32 pass's
        // candidate: its bits), else the caller composes (the norms read them).
        StoredNormKernels? stored = null;
        if (StoredOperand(gainQ) || StoredOperand(gainK))
        {
            if (!StoredOperand(gainQ) || !StoredOperand(gainK) || !Equals(gainQ!.Description, gainK!.Description) || ReaderOf(gainQ.Description) is not { } reader
                || !VulkanKernels.ReadsElements(reader))
            {
                return false;
            }

            stored = Kept(VulkanTypePlan.Of(reader.Description)).Form(VulkanForm.Norms, () => MakeStoredNorms(reader));
        }

        // A cache of stored rows (typed keys and values, rows of cols values): bfloat16 rows or int8 rows
        // (norm_rope_heads_sb, norm_rope_heads_s8: a workgroup a head, float32 gains), each row rounded once as
        // KeyValueLayouts.RoundRows rounds it; other types, or gains kept as stored, are the layout's write.
        VulkanKernels.StoredForm? rowForm = null;
        Cuda.PtxKernels.CodeScales rowScales = default;
        if (yk.Typed || yv.Typed)
        {
            var read = StoredReadHere(yk.Type, out rowScales);
            rowForm = VulkanKernels.StoredNormRopeOf(read);
            if (rowForm is null || stored is not null || position is null || !yk.Typed || !yv.Typed || yv.Type.Description != yk.Type.Description
                || stride != cols || StoredDim(read, cols) is not null)
            {
                return false;
            }
        }

        int rows1 = batch * steps * heads, rows2 = batch * steps * kvHeads;
        var io = new Operands();
        (io[0], io[1], io[2], io[3], io[4], io[5]) = (q, k, v, gainQ ?? q, gainK ?? q, cos ?? q);
        (io[6], io[7], io[8], io[9], io[10], io[11]) = (sin ?? q, positions ?? q, position ?? q, yq, yk, yv);
        ReadOnlySpan<Storage> operands = io[..12];
        if (!Fit(operands) || !Bindable(VulkanKernels.NormRopeHeadsKernel))
        {
            return false;
        }

        // A cache row of `stride` words for `cols` values: two float16 values a word where stride · 2 = cols (the float16
        // cache, VulkanBackend.Half.cs: norm_rope_heads_h rounds each key and value once as it writes it).
        bool halfCache = position is not null && cols % 2 == 0 && stride * 2 == cols;
        int flags = (gainQ is null ? 0 : 1) | (position is null ? 0 : 4);
        Span<byte> b = stackalloc byte[60];
        var push = new Push(b).I(rows1).I(rows2).I(heads).I(kvHeads).I(steps).I(cols).I(rot).B(interleaved).I(flags).I(capacity).I(stride)
            .F(epsQ).F(offsetQ).F(epsK).F(offsetK).Bytes;
        if (rowForm is { } form)
        {
            DispatchKernel(StoredKernel(form, Width, Limits.SubgroupReductions, rowScales), RowGroups(rows1 + 2L * rows2), 1, 1, operands, push);
            return true;
        }

        if (halfCache)
        {
            // The float16 cache's pass (its gains float32 words; gains kept as stored: the caller composes): a workgroup a
            // head (norm_rope_heads_h, the default) against a team of a subgroup's lanes a head (norm_rope_heads_teams_h,
            // IDRAK_VULKAN_HIDE halfheads takes them away), measured once per head size, row count class and rotation order
            // (its own key: variant 1).
            if (stored is not null)
            {
                return false;
            }

            int all = rows1 + 2 * rows2;
            int[] halves = HalfHeadCandidates;
            int halfChoice = halves[0];
            if (HeadRowsLane is int forcedHalf && HalfHeadOffered(forcedHalf))
            {
                halfChoice = forcedHalf;
            }
            else if (halves.Length > 1)
            {
                var halfKey = new VulkanTuneKey(VulkanTuneOp.HeadRows, 1, cols, TuneSizes.Class(all), interleaved ? 1 : 0);
                if (!TryTuned(halfKey, out halfChoice) || !HalfHeadOffered(halfChoice))
                {
                    halfChoice = CanTune ? MeasureHalfHeads(halfKey, halves, all, operands, push) : halves[0];
                }
            }

            return RunHalfHeads(halfChoice, all, operands, push);
        }

        // A row is one head: a workgroup a head (the device's width first, then its other widths and reductions) against a
        // team of a subgroup's lanes a head (its heads a workgroup), measured once per head size, row count class and
        // rotation order. Every run writes the outputs (and cache slots) the final run writes again.
        int rows = rows1 + 2 * rows2, formula = WithWidth(Width, 0);
        var key = new VulkanTuneKey(VulkanTuneOp.HeadRows, 0, cols, TuneSizes.Class(rows), interleaved ? 1 : 0);
        int[] candidates = HeadRowCandidates;
        int choice;
        if (HeadRowsLane is int forced)
        {
            choice = forced;
        }
        else if (!TryTuned(key, out choice) || !HeadOffered(choice))
        {
            choice = CanTune ? MeasureHeadRows(key, candidates, formula, rows, operands, push, stored) : formula;
        }

        // Stored gains: the type's kernel of the same candidate as float32 gains take (one key for both), so the float32
        // gains' bits.
        return stored is null ? RunHeadRows(choice, rows, operands, push) : RunStoredHeads(stored, choice, rows, operands, push);
    }

    // The heads' pass over stored gains by candidate `choice` (HeadRowCandidates): the type's kernel of it, dispatched as
    // RunHeadRows dispatches the float32 one; false where the type has none.
    private bool RunStoredHeads(StoredNormKernels stored, int choice, int rows, ReadOnlySpan<Storage> operands, ReadOnlySpan<byte> push)
    {
        if (stored.Heads(HeadSlot(choice)) is not { } kernel)
        {
            return false;
        }

        int teams = (choice & HeadTeams) == 0 ? 1 : WidthOf(choice) / Limits.Butterfly;
        DispatchKernel(kernel, RowGroups((rows + teams - 1L) / teams), 1, 1, operands, push);
        return true;
    }

    /// <summary>Tests: runs the heads' pass (NormRopeHeads) by this candidate of <see cref="HeadRowCandidates"/>, unmeasured; null: measured.</summary>
    internal static int? HeadRowsLane { get; set; }

    // The heads' pass by a team of a subgroup's lanes a head (bit 22 of a choice: VulkanKernels.NormRopeHeadsTeams).
    private const int HeadTeams = 1 << 22;

    // A heads' pass choice's place among the stored-gain kernels (StoredNormKernels.Heads), from the choice's own bits:
    // its width's log2 (bits 24 and up), the team lane (HeadTeams) and reductions through workgroup memory (Plain). Every
    // candidate of HeadRowCandidates has a place of its own; nothing is searched for.
    private static int HeadSlot(int choice) => (((choice >> 24) & 31) << 2) | ((choice & HeadTeams) != 0 ? 2 : 0) | ((choice & Plain) != 0 ? 1 : 0);

    // The places HeadSlot gives: four a width's log2.
    private const int HeadSlots = 32 << 2;

    // Each candidate of HeadRowCandidates at its place (HeadSlot), noted as the candidates are made; -1 elsewhere.
    private int[] _headChoice = [];

    // Whether `choice` (a stored one) is a candidate of HeadRowCandidates: the candidate at its place (nothing searched for).
    private bool HeadOffered(int choice) => HeadRowCandidates.Length > 0 && _headChoice[HeadSlot(choice)] == choice;

    /// <summary>
    /// The heads' pass's candidates (choices: WithWidth(width, flags)): a workgroup a head at the device's width with its
    /// reductions (the default, first), then the other widths and reductions; then, where the device has subgroup shuffles,
    /// a team of the butterfly's lanes a head at one, two, four and eight teams a workgroup (within its limits).
    /// </summary>
    internal int[] HeadRowCandidates => _headRowCandidates ??= MakeHeadRowCandidates();

    private int[]? _headRowCandidates;

    private int[] MakeHeadRowCandidates()
    {
        var list = new List<int> { WithWidth(Width, 0) };
        foreach (int width in CandidateWidths)
        {
            foreach (int reduction in ReductionFlags)
            {
                if (width != Width || reduction != 0)
                {
                    list.Add(WithWidth(width, reduction));
                }
            }
        }

        int team = Limits.Butterfly;
        if (Limits.SubgroupReductions && team >= 4)
        {
            for (int teams = 1; teams <= HeadTeamWidths; teams *= 2)
            {
                int width = team * teams;
                if (width <= Limits.MaxInvocations && width <= Limits.MaxSizeX && 4L * teams * VulkanKernels.NormRopeMaxCols <= Limits.SharedBytes)
                {
                    list.Add(WithWidth(width, HeadTeams));
                }
            }
        }

        var at = new int[HeadSlots];
        Array.Fill(at, -1);
        foreach (int choice in list)
        {
            at[HeadSlot(choice)] = choice;
        }

        _headChoice = at;
        return [.. list];
    }

    // Teams a workgroup of the team lanes, at most (a power of two: one kernel a power below it, _headTeams).
    private const int HeadTeamWidths = 8;

    // The team lanes' kernels by log2 of their teams a workgroup, each made the first time it runs.
    private readonly VulkanKernel?[] _headTeams = new VulkanKernel?[4];

    // The heads' pass by candidate `choice` (HeadRowCandidates).
    private bool RunHeadRows(int choice, int rows, ReadOnlySpan<Storage> operands, ReadOnlySpan<byte> push)
    {
        int width = WidthOf(choice);
        if ((choice & HeadTeams) == 0)
        {
            RunAt(VulkanKernels.NormRopeHeadsKernel, width, RowGroups(rows), 1, 1, operands, push, SubgroupsOf(choice));
            return true;
        }

        int teams = width / Limits.Butterfly;
        DispatchKernel(HeadTeamsKernel(teams), RowGroups((rows + teams - 1L) / teams), 1, 1, operands, push);
        return true;
    }

    // The team lane of `teams` heads a workgroup (VulkanKernels.NormRopeHeadsTeams), made the first time.
    private VulkanKernel HeadTeamsKernel(int teams)
    {
        int at = BitOperations.Log2((uint)teams);
        if (Volatile.Read(ref _headTeams[at]) is { } made)
        {
            return made;
        }

        lock (_headTeams)
        {
            if (_headTeams[at] is not { } kernel)
            {
                var built = VulkanKernels.NormRopeHeadsTeams(teams * Limits.Butterfly, Limits.Butterfly);
                kernel = new VulkanKernel(built);
                Volatile.Write(ref _headTeams[at], kernel);
            }

            return kernel;
        }
    }

    /// <summary>
    /// The float16 cache's heads' pass's candidates (choices as <see cref="HeadRowCandidates"/>'): a workgroup a head at the
    /// device's width (norm_rope_heads_h, the default, first); then, where the device has subgroup shuffles and the backend
    /// enables them (IDRAK_VULKAN_HIDE halfheads), a team of the butterfly's lanes a head at one, two, four and eight teams a
    /// workgroup (norm_rope_heads_teams_h, within its limits).
    /// </summary>
    internal int[] HalfHeadCandidates => _halfHeadCandidates ??= MakeHalfHeadCandidates();

    private int[]? _halfHeadCandidates;

    private int[] MakeHalfHeadCandidates()
    {
        var list = new List<int> { WithWidth(Width, 0) };
        int team = Limits.Butterfly;
        if (Has(VulkanFeatures.HalfHeads) && Limits.SubgroupReductions && team >= 4)
        {
            for (int teams = 1; teams <= HeadTeamWidths; teams *= 2)
            {
                int width = team * teams;
                if (width <= Limits.MaxInvocations && width <= Limits.MaxSizeX && 4L * teams * VulkanKernels.NormRopeMaxCols <= Limits.SharedBytes)
                {
                    list.Add(WithWidth(width, HeadTeams));
                }
            }
        }

        return [.. list];
    }

    // Whether `choice` (a stored or forced one) is a candidate of HalfHeadCandidates (at most five: a walk over them).
    private bool HalfHeadOffered(int choice)
    {
        foreach (int candidate in HalfHeadCandidates)
        {
            if (candidate == choice)
            {
                return true;
            }
        }

        return false;
    }

    // The float16 cache's team lanes' kernels by log2 of their teams a workgroup, each made the first time it runs.
    private readonly VulkanKernel?[] _halfHeadTeams = new VulkanKernel?[4];

    // The float16 cache's heads' pass by candidate `choice` (HalfHeadCandidates).
    private bool RunHalfHeads(int choice, int rows, ReadOnlySpan<Storage> operands, ReadOnlySpan<byte> push)
    {
        if ((choice & HeadTeams) == 0)
        {
            DispatchKernel(HalfKernel(VulkanKernels.HalfForm.NormRopeHeads, Width, Limits.SubgroupReductions), RowGroups(rows), 1, 1, operands, push);
            return true;
        }

        int teams = WidthOf(choice) / Limits.Butterfly, at = BitOperations.Log2((uint)teams);
        if (Volatile.Read(ref _halfHeadTeams[at]) is not { } kernel)
        {
            lock (_halfHeadTeams)
            {
                if (_halfHeadTeams[at] is not { } made)
                {
                    made = new VulkanKernel(VulkanKernels.NormRopeHeadsTeams(teams * Limits.Butterfly, Limits.Butterfly, halfCache: true));
                    Volatile.Write(ref _halfHeadTeams[at], made);
                }

                kernel = made;
            }
        }

        DispatchKernel(kernel, RowGroups((rows + teams - 1L) / teams), 1, 1, operands, push);
        return true;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureHalfHeads(VulkanTuneKey key, int[] candidates, int rows, ReadOnlySpan<Storage> operands, ReadOnlySpan<byte> push)
    {
        var saved = operands.ToArray();
        var pushed = push.ToArray();
        return Tune(key, candidates, 0, choice => RunHalfHeads(choice, rows, saved, pushed));   // the workgroup a head (the default) first
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureHeadRows(VulkanTuneKey key, int[] candidates, int formula, int rows, ReadOnlySpan<Storage> operands, ReadOnlySpan<byte> push,
        StoredNormKernels? stored)
    {
        var saved = operands.ToArray();
        var pushed = push.ToArray();
        return Tune(key, candidates, 0, choice =>                       // the formula (the default) first among HeadRowCandidates
        {
            if (stored is null)
            {
                RunHeadRows(choice, rows, saved, pushed);
            }
            else
            {
                RunStoredHeads(stored, choice, rows, saved, pushed);
            }
        });
    }
}
