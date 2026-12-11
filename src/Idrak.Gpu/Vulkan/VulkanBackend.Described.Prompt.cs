// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Cuda;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The stored products' prompt lanes (more than 8 rows of x: VulkanBackend.Described.cs's StoredMatMulKernel sends them
// here; VulkanKernels.DescribedTile.cs, VulkanKernels.DescribedCoop.cs, VulkanKernels.Coop2Terms.cs), each over a weight
// where it lives. A weight whose description reads as a plain float (float16, bfloat16, float32 as stored:
// VulkanKernels.PlainFloatOf): the float32 tile (x exact: the default and the fallback of its lanes) in each of its shapes,
// and a term lane on the device's matrix units, x in the terms the type's gate asks for: for 16-bit codes the KHR term
// lane where the device reports the matrices' kind (float16 matrices for float16 codes: IDRAK_VULKAN_HIDE coop.f16;
// bfloat16 for bfloat16 codes: coop.bf16), W as stored; for float32 codes the cooperative_matrix2 term lane (coop2 and
// coop.bf16), W staged as its float32 words and its three exact bfloat16 terms made in registers (a KHR matrix, its
// operands only from memory, would need a wider copy of W: no KHR lane takes a float32 weight). Any other type the reader
// reads (VulkanReader: ReaderOf): the decode tile (x exact, the values decoded in
// registers by the reader) in each of its shapes, k a whole number of its pattern blocks; where its codes read as int8s
// the integer lanes take (VulkanReader.Narrow) and the device has integer dot products (IDRAK_VULKAN_HIDE dot), the
// integer-dot tile (VulkanKernels.DotTile.cs: x as the int8 digits its gate asks for) in each of its shapes, or, where its
// codes are their own int8s as stored (VulkanReader.CodeBytes) and the device reports int8 matrices (IDRAK_VULKAN_HIDE
// coop.s8), the int8-matrix lane instead (VulkanKernels.DescribedS8.cs: the same digits); where they are not and the
// device has cooperative_matrix2's per-element operations (coop2), the cooperative_matrix2 int8 lane
// (VulkanKernels.DescribedCoop2.cs: the codes read as int8s at run-time positions in registers). The rows lane of the few-row
// products (VulkanBackend.Described.cs) in passes of 8 rows, x exact, is the last candidate (a fallback). The lanes are
// candidates in that order (the exact lanes first), measured once a shape on the real operands (VulkanTuneOp.ProductRoute
// 6000, keyed by the rows' class, n, k, the candidates' count and the description's key number), the measured choice kept. Each type's kernels are made at once, the first time a backend of
// the device reads the type, and held in the type's plan for the device (VulkanTypePlan, VulkanForm.Prompt): no kernel
// looked up by name.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// A type's prompt kernels on a device (its plan's <see cref="VulkanForm.Prompt"/> slot): a plain float's float tile
    /// shapes and term lane, or another type's decode tile shapes.
    /// </summary>
    internal sealed class PromptKernels(PlainFloat kind, VulkanKernel?[] tiles, VulkanKernel? terms, TermLaneForm? termForm, VulkanReader? reader = null,
        VulkanKernel?[]? decodeTiles = null, TermSpec? termSpec = null, VulkanKernel?[]? dotTiles = null, VulkanKernel? s8 = null, S8Spec? s8Spec = null,
        VulkanKernel? coop2 = null, Coop2Spec? coop2Spec = null, VulkanKernel? coop2Terms = null, Coop2TermSpec? coop2TermSpec = null)
    {
        /// <summary>
        /// The cooperative_matrix2 term lane of a float32 weight (null for other codes, where the device reports no
        /// workgroup-scope bfloat16 shape the lane tiles, or its workgroup memory passes the device's).
        /// </summary>
        public VulkanKernel? Coop2Terms => coop2Terms;

        /// <summary>The cooperative_matrix2 term lane's spec (its grouped variant is made from it), or null.</summary>
        public Coop2TermSpec? Coop2TermSpec => coop2TermSpec;

        /// <summary>
        /// The cooperative_matrix2 int8 lane (null where the codes are their own int8s as stored, the reading has no int8 lane,
        /// the device reports no workgroup-scope int8 shape that tiles it, or its workgroup memory passes the device's).
        /// </summary>
        public VulkanKernel? Coop2 => coop2;

        /// <summary>The cooperative_matrix2 int8 lane's spec (its grouped variant is made from it), or null.</summary>
        public Coop2Spec? Coop2Spec => coop2Spec;

        /// <summary>
        /// The int8-matrix lane (null where the codes are not their own int8s as stored with factors over blocks of 32, the
        /// device reports no int8 matrix shape of int32 sums, or its workgroup memory passes the device's).
        /// </summary>
        public VulkanKernel? S8 => s8;

        /// <summary>The int8-matrix lane's spec (its grouped variant is made from it), or null.</summary>
        public S8Spec? S8Spec => s8Spec;

        /// <summary>The term lane's kernel's spec (its grouped variant is made from it), or null.</summary>
        public TermSpec? TermSpec => termSpec;

        /// <summary>How the plain lanes read the type's values (None: not a plain float).</summary>
        public PlainFloat Kind => kind;

        /// <summary>The reader of a type the decode tile reads, or null.</summary>
        public VulkanReader? Reader => reader;

        /// <summary>The decode tile in each shape of <see cref="VulkanKernels.DecodeTileRows"/> (null where its workgroup memory passes the device's).</summary>
        public VulkanKernel?[] DecodeTiles => decodeTiles ?? [];

        /// <summary>
        /// The integer-dot tile in each shape of <see cref="VulkanKernels.DotTileRows"/> (none where the reader has no int8
        /// reading the integer lanes take; null where its workgroup memory passes the device's).
        /// </summary>
        public VulkanKernel?[] DotTiles => dotTiles ?? [];

        /// <summary>Whether any lane reads the type here.</summary>
        public bool Any => tiles.Any(t => t is not null) || terms is not null || DecodeTiles.Any(t => t is not null) || DotTiles.Any(t => t is not null) || s8 is not null
            || coop2 is not null || coop2Terms is not null;

        /// <summary>The float tile in each shape of <see cref="VulkanKernels.PromptTiles"/> (null where its workgroup memory passes the device's).</summary>
        public VulkanKernel?[] Tiles => tiles;

        /// <summary>The KHR term lane of 16-bit codes (null for float32 codes, where the device reports no matrix shape of its kind, or no count of x's terms passes the gate).</summary>
        public VulkanKernel? Terms => terms;

        /// <summary>How the term lane takes the weight and x.</summary>
        public TermLaneForm? TermForm => termForm;
    }

    // The prompt lanes' numbers (apart from the few-row lanes' choices, below 64): the float tile's shapes, the decode
    // tile's, the integer-dot tile's, the KHR term lane, the int8-matrix lane, the cooperative_matrix2 int8 lane, the
    // cooperative_matrix2 term lane, and the few-row rows lane in passes of 8 at its formula's group.
    private const int PromptTileLane = 100, DecodeTileLane = 108, DotTileLane = 112, PromptTermLane = 116, S8Lane = 117, Coop2Lane = 118, Coop2TermLane = 119,
        PromptRowsLane = 124, PromptLanesMost = 32;

    // The type's prompt kernels on this device, made the first time; null where the reader does not read the description
    // here (ReaderOf: its needs, or this device's proof refused it) or the described lane has no plan of it.
    private PromptKernels? PromptOf(TypeDescription description)
    {
        var typePlan = VulkanTypePlan.Of(description);
        if (ReaderOf(description) is not { } reader || typePlan.Plan is not { } plan)
        {
            return null;
        }

        return Kept(typePlan).Form(VulkanForm.Prompt, () => MakePromptKernels(plan, reader));
    }

    // Every prompt kernel of a plan, generated at once from the device's reported features (each lane then runs only where
    // this backend enables its feature): the float tile's shapes whose workgroup memory fits, and the term lane in the
    // matrix shape the device reports for its kind, at the deepest staging that fits.
    private PromptKernels MakePromptKernels(DescribedPlan plan, VulkanReader reader)
    {
        var kind = VulkanKernels.PlainFloatOf(plan);
        if (kind == PlainFloat.None)
        {
            var decodeTiles = new VulkanKernel?[VulkanKernels.DecodeTileRows.Length];
            for (int shape = 0; shape < decodeTiles.Length; shape++)
            {
                decodeTiles[shape] = VulkanKernels.DecodeTileShared(reader, shape) <= Limits.SharedBytes ? Kernel(VulkanKernels.DecodeTile(reader, shape), defaultSubgroupSize: false) : null;
            }

            // The integer-dot tile where the codes read as int8s the integer lanes take (it runs only where this backend
            // enables integer dot products).
            var dotTiles = new VulkanKernel?[reader.Narrow is { Lanes: true } ? VulkanKernels.DotTileRows.Length : 0];
            for (int shape = 0; shape < dotTiles.Length; shape++)
            {
                var spirv = VulkanKernels.DotTile(reader, shape);
                dotTiles[shape] = spirv.SharedBytes <= Limits.SharedBytes ? Kernel(spirv, defaultSubgroupSize: false) : null;
            }

            // The int8-matrix lane where the codes are their own int8s as stored and the factors hold over blocks of 32, in
            // the int8 shape of int32 sums the device reports (it runs only where this backend enables int8 matrices).
            VulkanKernel? s8 = null;
            S8Spec? s8Spec = null;
            if (reader is { Narrow: { Lanes: true, Chunk: XDigitFormat.Block }, CodeBytes: not null }
                && ChooseMatrixShape(Probe.Value.Devices[_ordinal].Features.Shapes, ComponentSInt8, ComponentSInt32) is { } s8Shape)
            {
                var spec = new S8Spec(s8Shape, CoopWidth);
                var spirv = VulkanKernels.S8Tile(reader, spec);
                if (spirv.SharedBytes <= Limits.SharedBytes)
                {
                    (s8, s8Spec) = (Kernel(spirv, defaultSubgroupSize: true), spec);
                }
            }

            // The cooperative_matrix2 int8 lane for the other int8 readings, at the workgroup-scope int8 shape of the most
            // invocations that tiles it (it runs only where this backend enables cooperative_matrix2's per-element operations).
            VulkanKernel? coop2 = null;
            Coop2Spec? coop2Spec = null;
            var device = Probe.Value.Devices[_ordinal].Features;
            if (reader is { Narrow.Lanes: true, CodeBytes: null } && Coop2Threads(device) is int threads)
            {
                var spec = new Coop2Spec(threads);
                var spirv = VulkanKernels.Coop2Tile(reader, spec);
                if (spirv.SharedBytes + device.Coop2Limits.ReservedShared <= Limits.SharedBytes)
                {
                    (coop2, coop2Spec) = (Kernel(spirv, defaultSubgroupSize: true), spec);
                }
            }

            return new PromptKernels(kind, [], null, null, reader, decodeTiles, dotTiles: dotTiles, s8: s8, s8Spec: s8Spec, coop2: coop2, coop2Spec: coop2Spec);
        }

        var tiles = new VulkanKernel?[VulkanKernels.PromptTiles.Length];
        for (int shape = 0; shape < tiles.Length; shape++)
        {
            var spirv = VulkanKernels.PromptTile(kind, shape);
            tiles[shape] = spirv.SharedBytes <= Limits.SharedBytes ? Kernel(spirv, defaultSubgroupSize: false) : null;
        }

        // The KHR term lane of 16-bit codes (W as stored), in the matrix shape the device reports for its kind.
        VulkanKernel? terms = null;
        TermSpec? termSpec = null;
        var form = VulkanKernels.TermFormOf(plan);
        var reported = Probe.Value.Devices[_ordinal].Features;
        if (form is { WTerms: 1 } f && ChooseMatrixShape(reported.Shapes, f.Half ? ComponentFloat16 : ComponentBFloat16) is { } shape2)
        {
            foreach (int depth in VulkanKernels.CoopDepths)
            {
                if (depth % shape2.K == 0 && VulkanKernels.TermSharedBytes(f, depth) <= Limits.SharedBytes)
                {
                    termSpec = new TermSpec(f, shape2, CoopWidth, depth);
                    terms = Kernel(VulkanKernels.PromptTerms(termSpec.Value), defaultSubgroupSize: true);
                    break;
                }
            }
        }

        // The cooperative_matrix2 term lane of float32 codes (W staged as its words, its terms made in registers), at the
        // workgroup-scope bfloat16 shape the device reports, at the deepest staging that fits.
        VulkanKernel? coop2Terms = null;
        Coop2TermSpec? coop2TermSpec = null;
        if (form is { WTerms: > 1, Half: false } g && Coop2TermThreads(reported) is int termThreads)
        {
            foreach (int depth in VulkanKernels.CoopDepths)
            {
                var spec = new Coop2TermSpec(g, termThreads, depth);
                var spirv = VulkanKernels.PromptTerms2(spec);
                if (spirv.SharedBytes + reported.Coop2Limits.ReservedShared <= Limits.SharedBytes)
                {
                    (coop2Terms, coop2TermSpec) = (Kernel(spirv, defaultSubgroupSize: true), spec);
                    break;
                }
            }
        }

        return new PromptKernels(kind, tiles, terms, form, reader, null, termSpec, coop2Terms: coop2Terms, coop2TermSpec: coop2TermSpec);
    }

    // A generated kernel as dispatched here (the cooperative ones keep the device's default subgroup size: their subgroups
    // take the blocks in turns, whatever their size).
    private static VulkanKernel Kernel(SpirvKernel spirv, bool defaultSubgroupSize) =>
        new(spirv.Words, spirv.Bindings, spirv.PushBytes, spirv.Name, spirv.Writes) { DefaultSubgroupSize = defaultSubgroupSize };

    // The prompt lanes taking a shape, in order: the float tile's shapes or the decode tile's (k a whole number of the
    // reader's pattern blocks) (exact), the KHR term lane where this backend enables its matrices' kind, the
    // cooperative_matrix2 term lane where it enables cooperative_matrix2 and bfloat16 matrices, the int8-matrix lane
    // where it enables int8 matrices (IDRAK_VULKAN_HIDE coop.s8), the cooperative_matrix2 int8 lane where it enables
    // cooperative_matrix2 (coop2), the integer-dot tile's shapes where it enables integer dot products (dot) and the
    // int8-matrix lane does not take the shape (each k a whole number of pattern blocks), then the few-row rows lane in
    // passes of 8 (k a whole number of pattern blocks); `experts`: the lanes made over one expert's rows.
    private int AddPrompt(PromptKernels kernels, int k, Span<int> into, bool experts = false) => AddPrompt(kernels, k, into, out _, experts);

    // AddPrompt, with `offered`: bit (lane - PromptTileLane) of each lane offered, set as the lane is offered (a stored
    // choice is one of them where PromptOffered says so: nothing searched for).
    private int AddPrompt(PromptKernels kernels, int k, Span<int> into, out int offered, bool experts = false)
    {
        int count = 0;
        offered = 0;
        for (int shape = 0; shape < kernels.Tiles.Length; shape++)
        {
            if (kernels.Tiles[shape] is not null)
            {
                Offer(into, ref count, ref offered, PromptTileLane + shape);
            }
        }

        for (int shape = 0; shape < kernels.DecodeTiles.Length; shape++)
        {
            if (kernels.DecodeTiles[shape] is not null && kernels.Reader is { } reader && k % reader.PatternValues == 0)
            {
                Offer(into, ref count, ref offered, DecodeTileLane + shape);
            }
        }

        if (kernels is { Terms: not null, TermForm: { } form } && Has(form.Half ? VulkanFeatures.CoopF16 : VulkanFeatures.CoopBF16)
            && Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupBasic))
        {
            Offer(into, ref count, ref offered, PromptTermLane);
        }

        if (kernels.Coop2Terms is not null && Coop2TermsEnabled)
        {
            Offer(into, ref count, ref offered, Coop2TermLane);
        }

        bool s8 = S8Takes(kernels, k);
        if (s8)
        {
            Offer(into, ref count, ref offered, S8Lane);
        }

        if (Coop2Takes(kernels, k))
        {
            Offer(into, ref count, ref offered, Coop2Lane);
        }

        if (!s8 && DotTileTakes(kernels, k))
        {
            for (int shape = 0; shape < kernels.DotTiles.Length; shape++)
            {
                if (kernels.DotTiles[shape] is not null)
                {
                    Offer(into, ref count, ref offered, DotTileLane + shape);
                }
            }
        }

        if (!experts && kernels.Reader is { } read && k > 0 && k % read.PatternValues == 0)
        {
            Offer(into, ref count, ref offered, PromptRowsLane);
        }

        return count;

        static void Offer(Span<int> into, ref int count, ref int offered, int lane)
        {
            into[count++] = lane;
            offered |= 1 << (lane - PromptTileLane);
        }
    }

    // Whether `lane` (a stored choice) is one AddPrompt offered: its bit in `offered` (the prompt lanes' numbers run from
    // PromptTileLane to PromptRowsLane, fewer than 32 apart).
    private static bool PromptOffered(int offered, int lane) => (uint)(lane - PromptTileLane) < 32u && ((offered >> (lane - PromptTileLane)) & 1) != 0;

    // The stored product by the measured prompt lane; false where no lane reads the weight here (the host's then).
    private bool PromptProduct(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (weight.Description is not { } description || PromptOf(description) is not { Any: true } kernels || !Fit(x, weight, y))
        {
            return false;
        }

        if (m <= 0 || n <= 0)
        {
            return true;
        }

        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = AddPrompt(kernels, k, candidates, out int offered);
        if (count == 0)
        {
            return false;
        }

        int lane = candidates[0];
        if (count > 1)
        {
            var key = PromptKey(description, m, n, k, count);
            if (!TryTuned(key, out lane) || !PromptOffered(offered, lane))
            {
                lane = candidates[0];
                if (CanTune)
                {
                    lane = MeasurePrompt(key, candidates[..count].ToArray(), kernels, x, weight, y, m, n, k);
                    ProductRoutes.Chose(Kind, string.Create(CultureInfo.InvariantCulture,
                        $"described ({description.Values} values in {description.Bytes} bytes) {m}x{k}->{n}"), $"{PromptName(lane, kernels)} (of {count} lanes)");
                }
            }
        }

        return RunPrompt(lane, kernels, x, weight, y, m, n, k);
    }

    // The measured choice's key: the shape (a prompt's rows by class), the lanes' count, the description's number.
    private static VulkanTuneKey PromptKey(TypeDescription description, int m, int n, int k, int count) =>
        new(VulkanTuneOp.ProductRoute, 6000, m <= 8 ? m : TuneSizes.Class(m), n, k, count, 0, VulkanTypePlan.Of(description).KeyNumber);

    // Measures the lanes on the real operands, y replaced by scratch. Kept apart so the product's usual calls make no closure.
    // A tie of the cold timing is re-timed inside the real pass (Tune's inPass): PromptProduct asks its lane once a
    // product, at its dispatch (StoredProductRounding asks it only from the proof).
    private int MeasurePrompt(VulkanTuneKey key, int[] candidates, PromptKernels kernels, Storage x, Storage weight, Storage y, int m, int n, int k) =>
        TuneWithScratch(key, candidates, candidates[0], [x, weight, y], 1UL << 2, (lane, s) => RunPrompt(lane, kernels, s[0], s[1], s[2], m, n, k), inPass: true);

    // One prompt lane's product; false where its grid passes the device's workgroup counts.
    private bool RunPrompt(int lane, PromptKernels kernels, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (lane == PromptRowsLane)
        {
            return ProductShape(x, weight, y, m, n, k, out var shaped, out long rowBytes, out int blocks)
                && RunProduct(ProductCandidates(shaped, blocks)[0], shaped, x, weight, y, m, n, k, rowBytes, blocks);
        }

        if ((uint)(lane - DotTileLane) < (uint)kernels.DotTiles.Length)
        {
            return DotTileTakes(kernels, k) && RunOnDigits(kernels.DotTiles[lane - DotTileLane], 4 * VulkanKernels.DotTileRows[lane - DotTileLane], VulkanKernels.DecodeTileColumns,
                kernels.Reader!, x, weight, y, m, n, k);
        }

        if (lane == S8Lane)
        {
            return S8Takes(kernels, k) && RunOnDigits(kernels.S8, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock, kernels.Reader!, x, weight, y, m, n, k);
        }

        if (lane == Coop2Lane)
        {
            return Coop2Takes(kernels, k) && RunOnDigits(kernels.Coop2, VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge, kernels.Reader!, x, weight, y, m, n, k);
        }

        Span<byte> bytes = stackalloc byte[16];
        var push = new Push(bytes).I(m).I(n).I(k);
        VulkanKernel? kernel;
        int rows, columns;
        if (lane == PromptTermLane)
        {
            (kernel, rows, columns) = (kernels.Terms, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock);
        }
        else if (lane == Coop2TermLane)
        {
            (kernel, rows, columns) = (kernels.Coop2Terms, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock);
        }
        else if ((uint)(lane - DecodeTileLane) < (uint)kernels.DecodeTiles.Length && kernels.Reader is { } reader && k % reader.PatternValues == 0)
        {
            int shape = lane - DecodeTileLane;
            (kernel, rows, columns) = (kernels.DecodeTiles[shape], 4 * VulkanKernels.DecodeTileRows[shape], VulkanKernels.DecodeTileColumns);
            push = push.U((uint)((long)k / reader.Description.UnitValues * reader.Description.UnitBytes));
        }
        else if ((uint)(lane - PromptTileLane) < (uint)kernels.Tiles.Length)
        {
            int shape = lane - PromptTileLane;
            (kernel, rows, columns) = (kernels.Tiles[shape], VulkanKernels.PromptTiles[shape].Rows, VulkanKernels.PromptTiles[shape].Columns);
        }
        else
        {
            return false;
        }

        long groupsX = (n + (long)columns - 1) / columns, groupsY = (m + (long)rows - 1) / rows;
        if (kernel is null || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY)
        {
            return false;
        }

        DigitsUnused(x);                                                       // x as it is (or its own terms): a writer's digits go unused
        DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [x, weight, y], push.Bytes);
        return true;
    }

    // Whether the integer-dot tile takes the shape here: its kernels made (an int8 reading the integer lanes take), integer
    // dot products enabled (IDRAK_VULKAN_HIDE dot), k a whole number of pattern blocks (so of x's blocks of 32).
    private bool DotTileTakes(PromptKernels kernels, int k) =>
        kernels.DotTiles.Length > 0 && Has(VulkanFeatures.Dot) && kernels.Reader is { } reader && k > 0 && k % reader.PatternValues == 0;

    // Whether the int8-matrix lane takes the shape here: its kernel made, int8 matrices enabled (IDRAK_VULKAN_HIDE
    // coop.s8) with subgroups, k a whole number of pattern blocks.
    private bool S8Takes(PromptKernels kernels, int k) =>
        kernels.S8 is not null && Has(VulkanFeatures.CoopS8) && Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupBasic) && kernels.Reader is { } reader
        && k > 0 && k % reader.PatternValues == 0;

    // Whether the cooperative_matrix2 int8 lane takes the shape here: its kernel made, cooperative_matrix2 enabled
    // (IDRAK_VULKAN_HIDE coop2) with its per-element operations, 8-bit integers, k a whole number of pattern blocks.
    private bool Coop2Takes(PromptKernels kernels, int k) =>
        kernels.Coop2 is not null && Has(VulkanFeatures.Coop2 | VulkanFeatures.Int8) && (Features.Coop2Parts & Coop2PerElement) != 0 && kernels.Reader is { } reader
        && k > 0 && k % reader.PatternValues == 0;

    // cooperative_matrix2's per-element operations among its reported parts (VulkanFeatureSet.Coop2Parts bit 4).
    private const uint Coop2PerElement = 1u << 4;

    // The workgroup of the cooperative_matrix2 int8 lane: of the workgroup-scope shapes of signed 8-bit operands and int32
    // sums the device reports, one whose granularities tile 64 x 64 outputs in steps of 32 values within the device's
    // workgroup limits, the most invocations; null where none.
    private int? Coop2Threads(VulkanFeatureSet device)
    {
        int? best = null;
        foreach (var f in device.FlexibleShapes)
        {
            int threads = (int)f.WorkgroupInvocations;
            if (f.AType == ComponentSInt8 && f.BType == ComponentSInt8 && f.CType == ComponentSInt32 && f.ResultType == ComponentSInt32 && f.Scope == ScopeWorkgroup
                && threads > 0 && threads <= device.Coop2Limits.MaxWorkgroup && threads <= Limits.MaxInvocations && threads <= Limits.MaxSizeX
                && f.MGranularity > 0 && VulkanKernels.Coop2Edge % f.MGranularity == 0 && f.NGranularity > 0 && VulkanKernels.Coop2Edge % f.NGranularity == 0
                && f.KGranularity > 0 && XDigitFormat.Block % f.KGranularity == 0 && VulkanKernels.Coop2Edge <= device.Coop2Limits.MaxDimension
                && (best is not { } b || threads > b))
            {
                best = threads;
            }
        }

        return best;
    }

    // A product over x's int8 digits (the integer-dot tile, the int8-matrix lane: `rows` of x by `columns` of W a
    // workgroup): x written in XDigitFormat (the digits the type's gate asks for, the chunk sums where the description has
    // minimums) into storages of the call, then the kernel over them. False where its kernel is not made here, its grid
    // passes the device's workgroup counts or a row's bytes pass 32-bit offsets.
    private bool RunOnDigits(VulkanKernel? kernel, int rows, int columns, VulkanReader reader, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        long groupsX = (n + (long)columns - 1) / columns, groupsY = (m + (long)rows - 1) / rows;
        long rowBytes = (long)k / reader.Description.UnitValues * reader.Description.UnitBytes;
        var narrow = reader.Narrow!;
        bool mins = reader.MinStep > 0;
        var format = new XDigitFormat(narrow.Digits, mins ? narrow.Chunk : 0);
        if (kernel is null || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY || rowBytes * n > uint.MaxValue || rowBytes * n > weight.Length * 4L
            || x.Length < (long)m * k || y.Length < (long)m * n || format.DigitWords(m, k) > int.MaxValue)
        {
            return false;
        }

        if (DigitsOf(x, m, k, format) is not { } rounded)                 // (or the digits the kernel that wrote x wrote)
        {
            return false;
        }

        var (digits, scales, sums) = rounded;
        try
        {
            Span<byte> bytes = stackalloc byte[16];
            var push = new Push(bytes).I(m).I(n).I(k).U((uint)rowBytes).Bytes;
            if (sums is null)
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [digits, scales, weight, y], push);
            }
            else
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [digits, scales, sums, weight, y], push);
            }

            return true;
        }
        finally
        {
            digits.Release();
            scales.Release();
            sums?.Release();
        }
    }

    // A lane's name, for the proof and the route listing.
    private static string PromptName(int lane, PromptKernels kernels)
    {
        if (lane == PromptRowsLane)
        {
            return "described lane, rows lane in passes of 8 rows (x as it is, the stored values decoded in registers; the formula's group)";
        }

        if (lane == PromptTermLane && kernels.TermForm is { } form)
        {
            string kind = form.Half ? "float16" : "bfloat16";
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, {kind} matrices (W as stored, x as {form.XTerms} {kind} terms{(form.Half ? " in its row's power-of-two scale" : "")}; block sums)");
        }

        if (lane == Coop2TermLane && kernels is { TermForm: { } floats, Coop2TermSpec: { } coop2Terms })
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, cooperative_matrix2 bfloat16 matrices (W as stored, made {floats.WTerms} exact bfloat16 terms in registers by a per-element split, x as {floats.XTerms} bfloat16 terms; block sums of {VulkanKernels.Coop2TermBlock} values; {VulkanKernels.CoopBlock} x {VulkanKernels.CoopBlock}, workgroups of {coop2Terms.Threads})");
        }

        if (lane == S8Lane && kernels.S8Spec is { } s8)
        {
            int digits = kernels.Reader?.Narrow?.Digits ?? 0;
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, int8 matrices (W's codes as stored, x as {digits} int8 digit{(digits == 1 ? "" : "s")} a block of 32; int32 sums a block made float32 through workgroup memory, its factors after in registers; {s8.Shape}, workgroups of {s8.Width})");
        }

        if (lane == Coop2Lane && kernels.Coop2Spec is { } coop2)
        {
            int digits = kernels.Reader?.Narrow?.Digits ?? 0;
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, cooperative_matrix2 int8 matrices (W's codes as int8s in registers by a per-element read, x as {digits} int8 digit{(digits == 1 ? "" : "s")} a block of 32; int32 sums a chunk, its factors after in registers; {VulkanKernels.Coop2Edge} x {VulkanKernels.Coop2Edge}, workgroups of {coop2.Threads})");
        }

        if ((uint)(lane - DotTileLane) < (uint)VulkanKernels.DotTileRows.Length)
        {
            int digits = kernels.Reader?.Narrow?.Digits ?? 0;
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, integer-dot tile (x as {digits} int8 digit{(digits == 1 ? "" : "s")} a block of 32, the codes as int8s in registers, 4x8-bit dot products, factors after; {4 * VulkanKernels.DotTileRows[lane - DotTileLane]} x {VulkanKernels.DecodeTileColumns} tiles)");
        }

        if (lane >= DecodeTileLane)
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, decode tile (x as it is, the stored values decoded in registers by the reader; {4 * VulkanKernels.DecodeTileRows[lane - DecodeTileLane]} x {VulkanKernels.DecodeTileColumns} tiles, sums a chunk)");
        }

        var (rows, columns) = VulkanKernels.PromptTiles[lane - PromptTileLane];
        return string.Create(CultureInfo.InvariantCulture,
            $"described lane, float32 tile (x as it is, the stored values widened in registers; {rows} x {columns} tiles, sums a step of {VulkanKernels.PromptTileDepth})");
    }

    // How a lane takes x.
    private static XRounding PromptRounding(int lane, PromptKernels kernels) =>
        lane is PromptTermLane or Coop2TermLane && kernels.TermForm is { } form ? form.Rounding
        : (lane is S8Lane or Coop2Lane || (uint)(lane - DotTileLane) < (uint)VulkanKernels.DotTileRows.Length) && kernels.Reader?.Narrow is { } narrow ? new XRounding(XForm.Int8Blocks, narrow.Digits)
        : XRounding.Exact;

    // The prompt lanes that take the shape (its measured choice's candidates), for a proof to run each.
    private int PromptWays(TypeDescription description, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        return PromptOf(description) is { Any: true } kernels ? AddPrompt(kernels, k, candidates) : 0;
    }

    // Runs prompt lane `way` of the shape's candidates: its name, or null where none.
    private string? PromptWay(int way, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        if (weight.Description is not { } description || PromptOf(description) is not { Any: true } kernels || way < 0
            || way >= AddPrompt(kernels, k, candidates) || !Fit(x, weight, y))
        {
            return null;
        }

        return RunPrompt(candidates[way], kernels, x, weight, y, m, n, k) ? PromptName(candidates[way], kernels) : null;
    }

    // How prompt lane `way` takes x, or the choice the product takes at the shape (way −1: the measured one, the first lane
    // where nothing is measured): a proof holds it to the type's gate.
    private XRounding? PromptRounding(int way, TypeDescription description, int m, int n, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        if (PromptOf(description) is not { Any: true } kernels)
        {
            return null;
        }

        int count = AddPrompt(kernels, k, candidates, out int offered);
        if (count == 0)
        {
            return null;
        }

        if (way >= 0)
        {
            return way < count ? PromptRounding(candidates[way], kernels) : null;
        }

        int lane = count > 1 && TryTuned(PromptKey(description, m, n, k, count), out int tuned) && PromptOffered(offered, tuned) ? tuned : candidates[0];
        return PromptRounding(lane, kernels);
    }

    /// <summary>
    /// The shape of <paramref name="component"/> operands the products use among those a device reports: float32 sums (or
    /// <paramref name="sums"/>: int32 for int8 operands), subgroup scope, one the kernels tile; of those the most
    /// multiply-adds per operation, ties to the first reported.
    /// </summary>
    internal static VulkanKernels.CoopShape? ChooseMatrixShape(IReadOnlyList<VkCooperativeMatrixProperties> reported, uint component, uint sums = ComponentFloat32)
    {
        VulkanKernels.CoopShape? best = null;
        foreach (var p in reported)
        {
            var shape = new VulkanKernels.CoopShape((int)Math.Min(p.MSize, 1024), (int)Math.Min(p.NSize, 1024), (int)Math.Min(p.KSize, 1024));
            if (p.AType == component && p.BType == component && p.CType == sums && p.ResultType == sums
                && p.Scope == ScopeSubgroup && VulkanKernels.CoopShapeUsable(shape)
                && (best is not { } b || shape.M * shape.N * shape.K > b.M * b.N * b.K))
            {
                best = shape;
            }
        }

        return best;
    }
}
