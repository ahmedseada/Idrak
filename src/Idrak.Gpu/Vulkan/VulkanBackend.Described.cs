// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The stored types on Vulkan: each read from its description alone (VulkanTypePlan, VulkanKernels.Described.cs), its
// values decoded in registers from the stored words; x's int8 digits (VulkanKernels.Digits.cs) for the integer lanes.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// The reader of <paramref name="description"/> on this backend (its type plan's: VulkanTypePlan.Reader), or null where
    /// the Vulkan kernels do not decode it here: no description, one the reader does not read, one whose float64 numbers
    /// this device does not have (IDRAK_VULKAN_HIDE=float64 among them: never narrowed; a 64-bit integer is read through
    /// float64, without shaderInt64), or one this device's proof refused.
    /// </summary>
    internal VulkanReader? ReaderOf(TypeDescription? description) =>
        description is not null && VulkanTypePlan.Of(description) is { Reader: { } reader } plan && !Kept(plan).Refused && Has(reader.Needs)
        && reader.TableWords.Length * 4 <= Limits.SharedBytes / 2 ? reader : null;

    // What this device keeps of a type, in the type's plan (by the device's ordinal; a separate backend of the device shares it).
    private VulkanTypePlan.OnDevice Kept(VulkanTypePlan plan) =>
        plan.On(_ordinal) ?? throw new InvalidOperationException($"vulkan:{_ordinal} is past the probe's devices.");

    // ------------------------------------------------------------------ x's int8 digits

    // The digit kernels by format (digits 1 to MostTerms, chunk 0, 16 or 32): each slot made the first time its format runs.
    private static readonly VulkanKernel?[,] DigitKernels = new VulkanKernel?[ProductPrecision.MostTerms, 3];
    private static readonly Lock DigitLock = new();

    private static VulkanKernel DigitKernel(XDigitFormat format)
    {
        int at = format.Chunk switch { 0 => 0, 16 => 1, 32 => 2, _ => throw new ArgumentOutOfRangeException(nameof(format), format.Chunk, "A chunk sum covers 16 or 32 values, or none is kept.") };
        if (format.Digits is < 1 or > ProductPrecision.MostTerms)
        {
            throw new ArgumentOutOfRangeException(nameof(format), format.Digits, "1 to ProductPrecision.MostTerms digits.");
        }

        lock (DigitLock)
        {
            if (DigitKernels[format.Digits - 1, at] is not { } kernel)
            {
                var built = VulkanKernels.XDigitsKernel(format);
                kernel = new VulkanKernel(built) { DefaultSubgroupSize = true };
                DigitKernels[format.Digits - 1, at] = kernel;
            }

            return kernel;
        }
    }

    /// <summary>
    /// x [rows, cols] (float32, cols a whole number of blocks of 32) written in <paramref name="format"/> (XDigitFormat:
    /// int8 digits four to a word, each block's float32 scale, each chunk's sum where the format keeps them): what the
    /// integer lanes read. False where the kernels are off or a storage does not fit one binding.
    /// </summary>
    internal bool XDigits(Storage x, Storage digits, Storage scales, Storage? sums, int rows, int cols, XDigitFormat format)
    {
        ArgumentNullException.ThrowIfNull(format);
        if (rows <= 0 || !XDigitFormat.Takes(cols) || (format.Chunk > 0) != (sums is not null) || x.Length < (long)rows * cols
            || digits.Length < format.DigitWords(rows, cols) || scales.Length < format.ScaleCount(rows, cols) || (sums?.Length ?? 0) < format.SumCount(rows, cols)
            || !Fit(x, digits, scales) || sums is not null && !Fit(sums))
        {
            return false;
        }

        var kernel = DigitKernel(format);
        Span<byte> b = stackalloc byte[8];
        var push = new Push(b).I(rows).I(cols).Bytes;
        uint groups = (uint)Math.Clamp(((long)rows * cols / XDigitFormat.Block + 63) / 64, 1, Limits.MaxGroupsX);
        if (sums is null)
        {
            Dispatch(kernel, groups, 1, 1, [x, digits, scales], push);
        }
        else
        {
            Dispatch(kernel, groups, 1, 1, [x, digits, scales, sums], push);
        }

        return true;
    }

    // ------------------------------------------------------------------ rows of a stored table (the embedding)

    /// <summary>The gather kernels of one type: one for rows whose pattern blocks start on whole words, one for any start.</summary>
    private sealed class GatherKernels(VulkanKernel aligned, VulkanKernel any)
    {
        public VulkanKernel Aligned { get; } = aligned;

        public VulkanKernel Any { get; } = any;
    }

    // Rows of a table stored as its type, decoded in registers: y[i, :] = table[indices[i], :]. False where this device
    // does not read the type (the caller's host path then), never a wider copy of the table.
    private bool DescribedGather(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        var description = table.Description;
        if (count <= 0 || dim <= 0 || vocabulary <= 0 || ReaderOf(description) is not { } reader || dim % reader.PatternValues != 0
            || (long)count * dim > int.MaxValue || !Fit(table, indices, y))
        {
            return false;
        }

        long rowBytes = (long)dim / description!.UnitValues * description.UnitBytes;
        if (rowBytes * vocabulary > table.Length * 4L || rowBytes * vocabulary > uint.MaxValue)
        {
            return false;
        }

        var kernels = Kept(VulkanTypePlan.Of(description)).Form(VulkanForm.Gather, () => new GatherKernels(GatherKernel(reader, aligned: true), GatherKernel(reader, aligned: false)));
        bool aligned = rowBytes % 4 == 0 && reader.PatternBytes % 4 == 0;
        int blocks = dim / reader.PatternValues;
        long items = (long)count * blocks;
        Span<byte> b = stackalloc byte[20];
        var push = new Push(b).I(count).I(blocks).U((uint)rowBytes).I(vocabulary).I((int)items).Bytes;
        Dispatch(aligned ? kernels.Aligned : kernels.Any, (uint)Math.Clamp((items + 63) / 64, 1, Limits.MaxGroupsX), 1, 1, [table, indices, y], push);
        return true;
    }

    // The gather of a reader: an invocation a pattern block of a row, over the grid in strides; the row's index clamped into
    // the table (as the float32 gather does); `aligned`: every pattern block starts on a whole word.
    private static VulkanKernel GatherKernel(VulkanReader reader, bool aligned)
    {
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"described_gather_{reader.Description.KeyNumber:x8}{(aligned ? "" : "_any")}"), 64);
        var table = k.Buffer("table");
        var indices = k.Buffer("indices");
        var y = k.Buffer("y");
        var count = k.PushInt("count");
        var blocks = k.PushInt("blocks");
        var rowBytes = k.PushUInt("row_bytes");
        var vocabulary = k.PushInt("vocabulary");
        var items = k.PushInt("items");
        _ = count;
        var tables = reader.Tables(k, k.LocalX, 64);
        k.For(k.GlobalX, items, item =>
        {
            var i = item / blocks;
            var p = item % blocks;
            var row = k.Clamp(indices.Int(i), k.Int(0), vocabulary - 1);
            var start = row.AsUInt() * rowBytes + p.AsUInt() * k.UInt((uint)reader.PatternBytes);
            var words = aligned
                ? new DescribedWords(k, w => table.UInt(w), (start >> 2).AsInt())
                : new DescribedWords(k, w => table.UInt(w), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt());
            var block = new DescribedBlock(reader, words, tables);
            var first = (i * blocks + p) * reader.PatternValues;
            for (int u = 0; u < reader.PatternValues; u++)
            {
                var value = block.Value(u);
                y[first + u] = value.Kind == ScalarKind.Float ? value : k.Convert(value, ScalarKind.Float);
            }
        }, k.GridStrideX);
        var built = k.Build();
        return new VulkanKernel(built) { DefaultSubgroupSize = true };
    }

    // ------------------------------------------------------------------ the stored product (m ≤ 8 a pass)

    /// <summary>Whether this device's own stored product reads <paramref name="description"/> where it lives (its type plan's reader, here).</summary>
    public override bool Reads(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        return ReaderOf(description) is not null;
    }

    /// <summary>The rate this device reads the type at, kept in the type's Vulkan plan for this device.</summary>
    public override double ReadRate(TypeDescription description, Func<double> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        var kept = Kept(VulkanTypePlan.Of(description));
        return kept.Rate ??= measure();
    }

    /// <summary>This device no longer reads <paramref name="description"/> (its proof refused it): its products go through the host.</summary>
    public override bool RefuseType(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        var plan = VulkanTypePlan.Of(description);
        if (plan.Reader is null)
        {
            return false;
        }

        Kept(plan).Refused = true;
        return true;
    }

    // The lanes of the stored product: the rows lane (x exact), the integer lanes with x as 1 or 2 int8 digits (their
    // number), and the rows lane's factored form (x exact, each chunk's factors applied once to its sums: its own bits, held
    // to the float64 bound as every lane is). A choice is the lane's number times 16 plus its place: the rows lane's (and
    // its factored form's) split place times the groups' count plus its group's place (VulkanKernels.DescribedPlaces; split
    // 1's places are the groups' own), an integer lane's group place (a lane a block).
    private const int LaneRows = 0, LaneDot1 = 1, LaneDot2 = 2, LaneFactored = 3, Lanes = 4;

    // Whether a lane is the rows lane or its factored form (x exact, the rows lane's places).
    private static bool RowsLane(int lane) => lane is LaneRows or LaneFactored;

    // Whether the rows lane's factored form runs for a reader here: its type's factors repeat over chunks
    // (VulkanKernels.FactoredStep) and the form is enabled (IDRAK_VULKAN_HIDE rowsfactored takes it away).
    private bool FactoredRows(VulkanReader reader) => Has(VulkanFeatures.FactoredRows) && VulkanKernels.FactoredStep(RowsReaderOf(reader)) > 0;

    /// <summary>The decode lanes' kernels of one type on a device: [lane, place, rows class, aligned, subgroups], each made the first time it runs.</summary>
    private sealed class ProductKernels
    {
        public readonly VulkanKernel?[] Kernels = new VulkanKernel?[Lanes * VulkanKernels.DescribedPlaces * 4 * 2 * 2];
        public readonly Lock Gate = new();
    }

    // The rows product's workgroup: 256 invocations, or the device's most.
    private int DescribedWidth => Math.Min(256, Math.Min(Limits.MaxInvocations, Limits.MaxSizeX));

    // A place's group and split (VulkanKernels.DescribedPlaces).
    private static int GroupOf(int place) => VulkanKernels.DescribedGroups[place % VulkanKernels.DescribedGroups.Length];

    private static int SplitAtOf(int place) => place / VulkanKernels.DescribedGroups.Length;

    private static int SplitOf(int place) => VulkanKernels.DescribedSplits[SplitAtOf(place)];

    // Whether the rows lane runs at `place` for the reader's type (its split one the description takes, at most the group).
    private static bool RowsPlace(VulkanReader reader, int place) =>
        (uint)place < (uint)VulkanKernels.DescribedPlaces && VulkanKernels.SplitOffered(reader, SplitAtOf(place), GroupOf(place));

    // The rows lane's reading of a type (its type plan's RowsReader: the small tables among the workgroup tables).
    private static VulkanReader RowsReaderOf(VulkanReader reader) => VulkanTypePlan.Of(reader.Description).RowsReader ?? reader;

    // A lane's kernel for (place, rows class place, aligned), with subgroup sums where the group fits a subgroup's
    // butterfly; null where the place is not the lane's or its workgroup memory passes the device's.
    private VulkanKernel? RowsKernel(VulkanReader reader, ProductKernels kernels, int lane, int place, int classAt, bool aligned)
    {
        if (RowsLane(lane) ? !RowsPlace(reader, place) || lane == LaneFactored && !FactoredRows(reader) : (uint)place >= (uint)VulkanKernels.DescribedGroups.Length)
        {
            return null;
        }

        int group = GroupOf(place);
        bool subgroups = Limits.SubgroupReductions && group <= Limits.Butterfly;
        int at = (((lane * VulkanKernels.DescribedPlaces + place) * 4 + classAt) * 2 + (aligned ? 1 : 0)) * 2 + (subgroups ? 1 : 0);
        if (Volatile.Read(ref kernels.Kernels[at]) is { } made)
        {
            return made;
        }

        lock (kernels.Gate)
        {
            if (kernels.Kernels[at] is null)
            {
                var built = VulkanKernels.DescribedRows(RowsLane(lane) ? RowsReaderOf(reader) : reader, group, VulkanKernels.DescribedRowClasses[classAt], aligned, subgroups,
                    DescribedWidth, digits: RowsLane(lane) ? 0 : lane, splitAt: SplitAtOf(place), factored: lane == LaneFactored);
                if (built.SharedBytes > Limits.SharedBytes)
                {
                    return null;
                }

                Volatile.Write(ref kernels.Kernels[at], new VulkanKernel(built) { DefaultSubgroupSize = true });
            }

            return kernels.Kernels[at];
        }
    }

    // The rows class place of m rows (1, 2, 4, 8; more: passes of 8).
    private static int RowClassAt(int m) => m <= 1 ? 0 : m <= 2 ? 1 : m <= 4 ? 2 : 3;

    // The formula's group: about a pattern block a lane (the fewest lanes that cover the row's blocks, 4 to 32).
    private static int FormulaGroupAt(int blocks) => blocks <= 4 ? 0 : blocks <= 8 ? 1 : blocks <= 16 ? 2 : 3;

    // The formula's place (the default while unmeasured): the first split past one the type takes, at the widest group
    // (a split block's lanes read neighbouring words of the block and of x), else a lane a block at the formula's group.
    private static int FormulaPlace(VulkanReader reader, int blocks)
    {
        int widest = VulkanKernels.DescribedGroups.Length - 1;
        for (int s = 1; s < VulkanKernels.DescribedSplits.Length; s++)
        {
            int place = s * VulkanKernels.DescribedGroups.Length + widest;
            if (RowsPlace(reader, place))
            {
                return place;
            }
        }

        return FormulaGroupAt(blocks);
    }

    // The integer lanes this device runs for a reader: 1 digit where the type's gate passes it, 2 where it passes 2 (never
    // fewer digits than the gate asks); none without integer dot products (IDRAK_VULKAN_HIDE=dot) or an int8 reading.
    private bool DotLane(VulkanReader reader, int lane) =>
        lane is LaneDot1 or LaneDot2 && Has(VulkanFeatures.Dot) && reader.Narrow is { Lanes: true } narrow && narrow.Digits <= lane;

    /// <summary>
    /// Tests: a position among a stored product's candidates (a prompt's lanes, a few rows' choices) taken where there are
    /// that many, measuring nothing; null: the measured choice.
    /// </summary>
    internal static int? PinnedRouteForTests { get; set; }

    /// <summary>
    /// Tests: one candidate of each lane of a stored product at the shape (a prompt's lanes by their lane apart from their
    /// splits, a few rows' by their lane apart from their place), as positions among the candidates
    /// (<see cref="PinnedRouteForTests"/>).
    /// </summary>
    internal int[] RouteCoverForTests(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(weight);
        var cover = new List<int>();
        if (m > 8)
        {
            if (weight.Description is { } description && PromptOf(description) is { Any: true } kernels)
            {
                Span<int> candidates = stackalloc int[PromptLanesMost];
                int count = AddPrompt(kernels, k, candidates, out _);
                Span<bool> seen = stackalloc bool[1 << SplitShift];
                for (int i = 0; i < count; i++)
                {
                    if (!seen[LaneOf(candidates[i])])
                    {
                        seen[LaneOf(candidates[i])] = true;
                        cover.Add(i);
                    }
                }
            }
        }
        else if (ProductShape(x, weight, y, m, n, k, out var reader, out _, out int blocks))
        {
            var candidates = ProductCandidates(reader, blocks);
            Span<bool> seen = stackalloc bool[Lanes];
            for (int i = 0; i < candidates.Length; i++)
            {
                if (!seen[candidates[i] / 16])
                {
                    seen[candidates[i] / 16] = true;
                    cover.Add(i);
                }
            }
        }

        return [.. cover];
    }

    // The shape's candidates as choices: the rows lane, x exact, at the formula's place first (the default), its other
    // places the type takes, then the integer lanes (1 digit, 2 digits) at each group.
    private int[] ProductCandidates(VulkanReader reader, int blocks)
    {
        int formula = FormulaPlace(reader, blocks);
        var candidates = new List<int>(2 * VulkanKernels.DescribedPlaces + 2 * VulkanKernels.DescribedGroups.Length) { LaneRows * 16 + formula };
        for (int place = 0; place < VulkanKernels.DescribedPlaces; place++)
        {
            if (place != formula && RowsPlace(reader, place))
            {
                candidates.Add(LaneRows * 16 + place);
            }
        }

        for (int place = 0; FactoredRows(reader) && place < VulkanKernels.DescribedPlaces; place++)
        {
            if (RowsPlace(reader, place))
            {
                candidates.Add(LaneFactored * 16 + place);
            }
        }

        for (int lane = LaneDot1; lane <= LaneDot2; lane++)
        {
            if (DotLane(reader, lane))
            {
                for (int g = 0; g < VulkanKernels.DescribedGroups.Length; g++)
                {
                    candidates.Add(lane * 16 + g);
                }
            }
        }

        return [.. candidates];
    }

    // A product of more than 8 rows by the prompt lanes (VulkanBackend.Described.Prompt.cs: the tiles, this rows lane in
    // passes of 8 among them), of at most 8 by the lanes here.
    [ReadsStored(nameof(weight))]
    public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (!(m > 8 ? PromptProduct(x, weight, y, m, n, k) : StoredProduct(x, weight, y, m, n, k)))
        {
            base.StoredMatMulKernel(x, weight, y, m, n, k);
        }
    }

    // What a stored product of this shape reads: the reader, the row's bytes and pattern blocks; false where this device
    // does not take it (the host's then).
    private bool ProductShape(Storage x, Storage weight, Storage y, int m, int n, int k, out VulkanReader reader, out long rowBytes, out int blocks)
    {
        (reader, rowBytes, blocks) = (null!, 0, 0);
        var description = weight.Description;
        if (m <= 0 || n <= 0 || k <= 0 || ReaderOf(description) is not { } read || k % read.PatternValues != 0 || !Fit(x, weight, y)
            || x.Length < (long)m * k || y.Length < (long)m * n)
        {
            return false;
        }

        rowBytes = (long)k / description!.UnitValues * description.UnitBytes;
        if (rowBytes * n > weight.Length * 4L || rowBytes * n > uint.MaxValue)
        {
            return false;
        }

        (reader, blocks) = (read, k / read.PatternValues);
        return true;
    }

    // The stored product: the measured lane of the shape (the formula's while it cannot be measured), in passes of 8 rows.
    // `given`: x's digits a group of products of x made for all of them (read by an integer lane in their format).
    private bool StoredProduct(Storage x, Storage weight, Storage y, int m, int n, int k, MadeDigits? given = null) =>
        ProductChoice(x, weight, y, m, n, k, out var reader, out long rowBytes, out int blocks, out int choice, out int formula)
        && (RunProduct(choice, reader, x, weight, y, m, n, k, rowBytes, blocks, given) || RunProduct(formula, reader, x, weight, y, m, n, k, rowBytes, blocks, given));

    // The stored product's choice at the shape (measured the first time, asked once a use), the formula's beside it, and
    // what the product reads; false where this device does not take it.
    private bool ProductChoice(Storage x, Storage weight, Storage y, int m, int n, int k, out VulkanReader reader, out long rowBytes, out int blocks, out int choice,
        out int formula)
    {
        (choice, formula) = (0, 0);
        if (!ProductShape(x, weight, y, m, n, k, out reader, out rowBytes, out blocks))
        {
            return false;
        }

        var (shaped, shapedBytes, shapedBlocks) = (reader, rowBytes, blocks);

        var plan = VulkanTypePlan.Of(weight.Description!);
        var candidates = ProductCandidates(reader, blocks);
        formula = candidates[0];
        if (PinnedRouteForTests is int pinned && pinned < candidates.Length)
        {
            choice = candidates[pinned];                                   // (tests: a lane pinned, nothing measured)
            return true;
        }

        var key = new VulkanTuneKey(VulkanTuneOp.ProductRoute, 6000, m <= 8 ? m : 8 + RowClassAt(m), n, k, 0, 0, plan.KeyNumber);
        if (!TryTuned(key, out choice) || !ValidChoice(reader, choice))
        {
            choice = candidates[0];
            if (CanTune && TunesOp(VulkanTuneOp.ProductRoute))
            {
                // A decoding step's product (at most 8 rows): timed replayed over copies of the weight rotated past the L2,
                // as a step reads it, a tie re-timed in that replay; where no replay can be made (no graphs, no timestamps,
                // no room for the copies), the tie re-timed inside the real pass, this product asking its lane once a use
                // (CUDA's MeasureRouted likewise).
                var saved = new[] { x, weight, y };
                choice = TuneWithScratch(key, candidates, 0, saved, 1UL << 2,
                    (candidate, bound) => RunProduct(candidate, shaped, bound[0], bound[1], bound[2], m, n, k, shapedBytes, shapedBlocks), rotated: 1UL << 1, inPass: true);
            }
        }

        return true;
    }

    // The format an integer lane (LaneDot1, LaneDot2: its digits) takes x in for a reader: the chunk sums where the
    // description has minimums.
    private static XDigitFormat DotFormat(VulkanReader reader, int lane) => new(lane, reader.MinStep > 0 ? reader.Narrow!.Chunk : 0);

    // Whether a stored choice is one of this lane set's (an older one is measured again).
    private bool ValidChoice(VulkanReader reader, int choice) => choice >= 0
        && (RowsLane(choice / 16) ? RowsPlace(reader, choice % 16) && (choice / 16 == LaneRows || FactoredRows(reader))
            : DotLane(reader, choice / 16) && choice % 16 < VulkanKernels.DescribedGroups.Length);

    // Runs the product with `choice` (`given`: x's digits a group of products of x made, read by an integer lane in their
    // format; else it makes its own and releases them after its passes); false where its kernel is not made here.
    private bool RunProduct(int choice, VulkanReader reader, Storage x, Storage weight, Storage y, int m, int n, int k, long rowBytes, int blocks,
        MadeDigits? given = null)
    {
        int lane = choice / 16, place = choice % 16, classAt = RowClassAt(m);
        var kernels = Kept(VulkanTypePlan.Of(weight.Description!)).Form(VulkanForm.Decode, static () => new ProductKernels());
        bool aligned = rowBytes % 4 == 0 && reader.PatternBytes % 4 == 0;
        if (lane >= Lanes || !RowsLane(lane) && !DotLane(reader, lane) || RowsKernel(reader, kernels, lane, place, classAt, aligned) is not { } kernel)
        {
            return false;
        }

        int rowClass = VulkanKernels.DescribedRowClasses[classAt];
        int rowsPer = DescribedWidth / GroupOf(place);
        uint groups = (uint)Math.Clamp((n + rowsPer - 1) / rowsPer, 1, Limits.MaxGroupsX);
        if (RowsLane(lane))
        {
            Span<byte> b = stackalloc byte[24];
            for (int first = 0; first < m; first += rowClass)
            {
                Dispatch(kernel, groups, 1, 1, [x, weight, y], new Push(b).I(m).I(n).I(k).U((uint)rowBytes).I(blocks).I(first).Bytes);
            }

            return true;
        }

        // x as int8 digits (XDigitFormat), written once for every row (or once for a group of products of x: `given`), then
        // the passes over them.
        if (DigitsFor(x, m, k, DotFormat(reader, lane), given, out var own) is not { } rounded)
        {
            return false;
        }

        var (digits, scales, sums) = rounded;
        Span<byte> pushed = stackalloc byte[24];
        try
        {
            for (int first = 0; first < m; first += rowClass)
            {
                var push = new Push(pushed).I(m).I(n).I(k).U((uint)rowBytes).I(blocks).I(first).Bytes;
                if (sums is null)
                {
                    Dispatch(kernel, groups, 1, 1, [digits, scales, weight, y], push);
                }
                else
                {
                    Dispatch(kernel, groups, 1, 1, [digits, scales, sums, weight, y], push);
                }
            }
        }
        finally
        {
            own?.Release();                                                    // made for this product alone
        }

        return true;
    }

    /// <summary>The stored product's ways at the shape (its lanes and groups: the measured choice's candidates), for a proof to run each.</summary>
    public override int StoredProductWays(TypeDescription description, int m, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        if (m > 8)
        {
            return PromptWays(description, k);
        }

        return ReaderOf(description) is { } reader && k > 0 && k % reader.PatternValues == 0 ? ProductCandidates(reader, k / reader.PatternValues).Length : 0;
    }

    /// <summary>Runs way <paramref name="way"/> of the stored product: its name, or null where it does not take the shape.</summary>
    public override string? StoredProductWay(int way, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(weight);
        using var operation = EnterOperation();
        if (m > 8)
        {
            return PromptWay(way, x, weight, y, m, n, k);
        }

        if (way < 0 || !ProductShape(x, weight, y, m, n, k, out var reader, out long rowBytes, out int blocks))
        {
            return null;
        }

        var candidates = ProductCandidates(reader, blocks);
        return way < candidates.Length && RunProduct(candidates[way], reader, x, weight, y, m, n, k, rowBytes, blocks) ? WayName(candidates[way]) : null;
    }

    // A choice's name, for the proof's lines.
    private static string WayName(int choice) => string.Create(CultureInfo.InvariantCulture,
        $"{(choice / 16 == LaneRows ? "rows lane, x exact" : choice / 16 == LaneFactored ? "rows lane, x exact, each chunk's factors once" : $"integer lane, x as {choice / 16} int8 digit{(choice / 16 == 1 ? "" : "s")}")}, {GroupOf(choice % 16)} lanes a row{(SplitOf(choice % 16) > 1 ? $", {SplitOf(choice % 16)} lanes a block" : "")}");

    // How a choice takes x.
    private static XRounding RoundingOf(int choice) => RowsLane(choice / 16) ? XRounding.Exact : new XRounding(XForm.Int8Blocks, choice / 16);

    /// <summary>
    /// How way <paramref name="way"/> takes x (the rows lane exactly, an integer lane as its int8 digits), or the measured
    /// choice's at the shape (way −1; the formula's before it is measured): a proof holds it to the type's gate.
    /// </summary>
    public override XRounding? StoredProductRounding(int way, TypeDescription description, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        if (m > 8)
        {
            return PromptRounding(way, description, m, n, k);
        }

        if (ReaderOf(description) is not { } reader || k <= 0 || k % reader.PatternValues != 0)
        {
            return null;
        }

        var candidates = ProductCandidates(reader, k / reader.PatternValues);
        if (way >= 0)
        {
            return way < candidates.Length ? RoundingOf(candidates[way]) : null;
        }

        var key = new VulkanTuneKey(VulkanTuneOp.ProductRoute, 6000, m <= 8 ? m : 8 + RowClassAt(m), n, k, 0, 0, VulkanTypePlan.Of(description).KeyNumber);
        return RoundingOf(TryTuned(key, out int choice) && ValidChoice(reader, choice) ? choice : candidates[0]);
    }
}