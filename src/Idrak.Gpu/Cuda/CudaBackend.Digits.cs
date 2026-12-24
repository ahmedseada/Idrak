// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Cuda;

// x's digits written by the kernel that writes x, asked for explicitly by the step (Backend.Digits.cs): the layout the
// products of x take it in (StoredXLayout: their measured lanes, read without measuring or using a re-timing's turn: a
// tie re-timed in the real step or over whole passes by the lane it runs now, one re-timed by segments as not settled), the
// norm or the gated activation writing x and its digits in that layout into a scratch of their own (WrittenScratch), and
// the products reading them (StoredMatMulOnDigits) where their lanes take that layout. Each set of written digits holds a
// scratch slot of its own (_writtenX) until the step disposes of it after the products. Nothing here remembers a layout or
// matches an incoming x: a product without digits handed to it rounds x itself (a group of products of one x once for all
// of them).
// IDRAK_CUDA_HIDE=writers answers no layout (every product rounds x itself: the same digits).
internal sealed unsafe partial class CudaBackend
{
    // The digits each scratch slot holds now (the step's, until it disposes of them), or null: a writer asked while every
    // slot is held declines.
    private readonly CudaXDigits?[] _writtenHeld = new CudaXDigits?[3];

    // A slot no digits hold, or -1.
    private int FreeWrittenSlot()
    {
        for (int slot = 0; slot < _writtenHeld.Length; slot++)
        {
            if (_writtenHeld[slot] is null)
            {
                return slot;
            }
        }

        return -1;
    }

    // Whether the writers are on (IDRAK_CUDA_HIDE=writers hides them).
    private bool Writes => (_limits.Features & CudaFeatures.XWriters) != 0;

    // A layout this device's products take x in, for `rows` rows (StoredXLayout's answer).
    private sealed class CudaXLayout(Rounding rounding, int rows) : XDigitLayout
    {
        public Rounding Rounding { get; } = rounding;

        public int Rows { get; } = rows;
    }

    // Digits a writer wrote on this device (`written`), held until the step disposes of them.
    private sealed class CudaXDigits(CudaBackend owner, Written written) : XDigits
    {
        public CudaBackend Owner { get; } = owner;

        public Written Written { get; } = written;

        public override XDigitLayout Layout { get; } = new CudaXLayout(written.Layout, written.Rows);

        internal override void Release()
        {
            if (ReferenceEquals(Owner._writtenHeld[Written.Slot], this))
            {
                Owner._writtenHeld[Written.Slot] = null;                    // the slot's next writer may write (queue order)
            }
        }
    }

    // The layout lane `lane` takes x of k values a row in (its own rounding's: DescribedQuantize's for the integer lanes over
    // narrow codes and the dp4a lanes, Float4Quantize's for the float4 lane), or null where it takes x otherwise.
    private Rounding? LaneLayout(int lane, DescribedPlan plan, int k) =>
        IsNarrowLane(lane) || IsDotLane(lane)
            ? new Rounding(k, DescribedPadded(plan, k), plan.NarrowChunk > 0 ? plan.NarrowChunk : 16, plan.Factors.Any(f => f.Min), Math.Max(1, plan.XDigits))
            : IsFloat4Lane(lane) && Float4Module(plan) is { } functions ? Float4Layout(plan, functions, k) : null;

    // The digits lane `lane` reads of `written` for x [m, k]: theirs where they round those rows in the lane's layout, else
    // null (the lane rounds x itself, or takes it otherwise).
    private (ulong Codes, ulong Scales, ulong Sums)? WrittenFor(Written? written, int lane, DescribedPlan plan, int m, int k) =>
        written is { } w && w.Rows == m && LaneLayout(lane, plan, k) is { } layout && layout == w.Layout ? (w.Codes, w.Scales, w.Sums) : null;

    // Whether a writer here writes x's digits in `layout`: an integer lane's one or two digits over unpadded rows of whole
    // blocks of 32, or the float4 lane's digits over rows of whole blocks of 32.
    private static bool WriterTakes(Rounding layout) =>
        layout.K % 32 == 0 && (layout.Float4 is not null || layout.Kp == layout.K && layout.Digits is 1 or 2);

    // A product's measured lane at the shape as StoredRouted would take it, read without measuring (null where it is not
    // settled yet) and without using a turn of a tie re-timed in the pass.
    private int? SettledLane(Storage weight, int m, int n, int k)
    {
        if (weight.Description is not { } description || DescribedOf(description) is not { } plan)
        {
            return null;
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        if (!Float4Reads(weight))
        {
            count = WithoutFloat4(candidates, count);
        }

        if (count == 0)
        {
            return null;
        }

        if (count == 1 || m <= 0 || n <= 0)
        {
            return candidates[0];
        }

        if (PinnedRouteForTests is int pinned && pinned < count)
        {
            return candidates[pinned];                                     // (tests: the lane RoutedLane takes pinned)
        }

        var key = new TuneKey(TuneOp.ProductRoute, 6000, m <= PtxKernels.TypedGemvRows[^1] ? m : TuneSizes.Class(m), n, k, count, 0, plan.Owner!.KeyNumber);
        return SettledChoice(key, candidates[..count], candidates[0], out int lane) ? lane : null;
    }

    // TryTuned's answer without its side effects: a choice made or lent in this process, the only candidate, or the
    // formula's with IDRAK_AUTOTUNE=0; false where the choice is not settled here yet (nothing measured, nothing read from
    // the cache file). A recorded choice is one of the key's candidates as it stands: the key holds what makes them (the
    // shape, their count, the type's number), and the records of other kernels or devices are not read (TuningIdentity).
    // A tie re-timed in the real decoding step or over whole prompt passes is read as the lane the step or pass runs now
    // (its turn's while it is timed: StepRetimes.Value, no turn used), so the writer writes the digits the lane being timed
    // reads, as it would once decided. A tie re-timed by its uses' segments (PassRetimes) is not settled until decided: its
    // lane at a use is its turn's, known only by taking that turn, so no lane of it is timed with a writer's digits the
    // others lack. `standing`: such a tie answers the lane it stands for (the winner its cold head to head called), for a
    // reader whose choice is the same whichever lane the tie decides (a launch's: the gate/up pair's fused tile, whose key,
    // launch and split then stay those its products' measurement left).
    private bool SettledChoice(TuneKey key, ReadOnlySpan<int> candidates, int fallback, out int choice, bool standing = false)
    {
        choice = candidates.Length == 1 ? candidates[0] : fallback;
        if (!Autotune || candidates.Length <= 1)
        {
            return true;
        }

        lock (_tuned)
        {
            if (KnownLocked(key, out int known))
            {
                if (PassRetimes.IsCode(known, out int index) && _retimes.At(index) is { Decided: < 0 } open)
                {
                    bool stands = standing && candidates.Contains(open.Value);
                    choice = stands ? open.Value : choice;
                    return stands;
                }

                choice = StepRetimes.IsCode(known, out int step) && _steps.Holds(step) ? _steps.Value(step)
                    : StepRetimes.IsPassCode(known, out int pass) && _passSets.Holds(pass) ? _passSets.Value(pass)
                    : RecordValue(known);
                return true;
            }
        }

        return false;
    }

    public override XDigitLayout? StoredXLayout(int m, int k, ReadOnlySpan<(Storage Values, int Columns)> weights)
    {
        if (!Writes || m <= 0 || k <= 0 || weights.Length is < 1 or > 3 || weights[0].Values.Description is not { } description
            || DescribedOf(description) is not { } plan)
        {
            return null;
        }

        if (m <= PtxKernels.TypedGemvRows[^1] && weights.Length > 1)
        {
            // A few rows' group reads x's digits only by its split launches (each product by its own lane: FewMany's 0).
            var products = new (Storage Values, Storage Output, int Columns)[weights.Length];
            for (int i = 0; i < products.Length; i++)
            {
                products[i] = (weights[i].Values, weights[i].Values, weights[i].Columns);   // (GroupCandidates and GroupKey read no output)
            }

            Span<int> candidates = stackalloc int[GroupLanes];
            int count = GroupCandidates(products, m, k, candidates);
            if (count > 1 && (!SettledChoice(GroupKey(description, m, k, products), candidates[..count], 0, out int group) || group != 0))
            {
                return null;
            }
        }

        Rounding? layout = null;
        foreach (var (values, columns) in weights)
        {
            if (!Equals(values.Description, description) || SettledLane(values, m, columns, k) is not { } lane || LaneLayout(lane, plan, k) is not { } own
                || layout is { } first && first != own)
            {
                return null;
            }

            layout = own;
        }

        return layout is { } chosen && WriterTakes(chosen) ? new CudaXLayout(chosen, m) : null;
    }

    // Holds `written` as the step's digits in its slot (disposed of by it).
    private CudaXDigits Hold(Written written) => _writtenHeld[written.Slot] = new CudaXDigits(this, written);

    [ReadsStored(nameof(gain))]
    public override XDigits? AddRmsNormAffineDigitsKernel(Storage a, Storage b, Storage sum, Storage gain, Storage y, int rows, int cols, float eps, float offset,
        XDigitLayout layout)
    {
        int slot = FreeWrittenSlot();
        if (!Writes || layout is not CudaXLayout own || own.Rows != rows || slot < 0 || !Whole(cols, a, b, sum, gain, y))
        {
            return null;
        }

        var stored = StoredGainNorms(gain);
        if (stored is { Loaded: false })
        {
            return null;                                                   // (a gain kept as stored whose norms did not load: the caller's norm)
        }

        var into = WrittenScratch(own.Rounding, rows, slot);
        return AddRmsNormRounded(a, b, sum, gain, y, rows, cols, eps, offset, into, stored) ? Hold(into) : null;
    }

    public override XDigits? GatedActivationDigitsKernel(Storage gate, Storage up, Storage y, int n, int kind, XDigitLayout layout)
    {
        int slot = FreeWrittenSlot();
        if (!Writes || layout is not CudaXLayout own || (long)own.Rows * own.Rounding.K != n || slot < 0)
        {
            return null;
        }

        var into = WrittenScratch(own.Rounding, own.Rows, slot);
        return GatedRounded(gate, up, y, n, kind, into) ? Hold(into) : null;
    }

    public override bool StoredMatMulOnDigitsKernel(Storage x, XDigits digits, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        ArgumentNullException.ThrowIfNull(digits);
        if (products.Length is < 1 or > 3)
        {
            return false;
        }

        // The digits read where they are this device's, still held and of these rows; else each product rounds x itself.
        Written? written = digits is CudaXDigits own && ReferenceEquals(own.Owner, this) && ReferenceEquals(_writtenHeld[own.Written.Slot], own)
            && own.Written.Rows == m ? own.Written : null;
        if (products.Length > 1 && (m <= PtxKernels.TypedGemvRows[^1] ? FewMany(x, m, k, products, written) : PromptMany(x, m, k, products, written)))
        {
            return true;
        }

        // A product alone, or a group no single pass takes: each by its own lane, as StoredMatMulKernel runs it.
        foreach (var (values, output, columns) in products)
        {
            if (!StoredRouted(x, values, output, m, columns, k, written))
            {
                base.StoredMatMulKernel(x, values, output, m, columns, k);
            }
        }

        return true;
    }
}
