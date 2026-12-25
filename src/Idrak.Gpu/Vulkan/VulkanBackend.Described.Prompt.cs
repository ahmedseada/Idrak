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
// coop.bf16), W staged as its float32 words and its three exact bfloat16 terms made in registers (a KHR matrix takes its
// operands only from memory, so a KHR lane would stage W's terms in workgroup memory a step; no KHR lane takes a float32
// weight now). Any other type the reader
// reads (VulkanReader: ReaderOf): the decode tile (x exact, the values decoded in
// registers by the reader) in each of its shapes, k a whole number of its pattern blocks; where its codes read as int8s
// the integer lanes take (VulkanReader.Narrow) and the device has integer dot products (IDRAK_VULKAN_HIDE dot), the
// integer-dot tile (VulkanKernels.DotTile.cs: x as the int8 digits its gate asks for) in each of its shapes, or, where its
// codes are their own int8s as stored (VulkanReader.CodeBytes) and the device reports int8 matrices (IDRAK_VULKAN_HIDE
// coop.s8), the int8-matrix lane instead (VulkanKernels.DescribedS8.cs: the same digits); where the device has
// cooperative_matrix2's per-element operations (coop2), the cooperative_matrix2 int8 lane (VulkanKernels.DescribedCoop2.cs:
// the codes read as int8s at run-time positions in registers; codes that are their own int8s as stored too, beside the
// int8-matrix lane: IDRAK_VULKAN_HIDE coop2bytes); where the description has a
// float16 reading (VulkanReader.Half: the codes exact int8s, every scale one number a pattern block, no minimums, x more than
// one int8 digit by its gate) and the device has cooperative_matrix2 and float16, the cooperative_matrix2 float16 lane
// (VulkanKernels.Coop2Half.cs: x as float16 terms, the block's factors once a pattern block; IDRAK_VULKAN_HIDE coop2half). Each
// cooperative_matrix2 int8 and float16 lane is also offered staged ahead (VulkanKernels.Coop2Piped.cs: the same bits, each
// step's loads in flight while the matrices run over the step before; IDRAK_VULKAN_HIDE coop2piped), and the int8 lane
// staged ahead by 16-byte loads (x's digits and W's words read 16 bytes at a time where they start on 16 bytes: the same
// bits; coop2quads). The rows lane of the few-row
// products (VulkanBackend.Described.cs) in passes of 8 rows, x exact, is the last candidate (a fallback). The lanes are
// candidates in that order (the exact lanes first), measured once a shape on the real operands (VulkanTuneOp.ProductRoute
// 6000, keyed by the rows' class, n, k, the candidates' count and the description's key number), the measured choice kept. Each type's kernels are made at once, the first time a backend of
// the device reads the type, and held in the type's plan for the device (VulkanTypePlan, VulkanForm.Prompt): no kernel
// looked up by name.
//
// A weight is kept as stored in device memory, never as a widened copy of the tensor. A tile of it staged or decoded into
// workgroup memory for one step of one kernel (its codes as int8s, its values as float16 or as terms) is on-chip working
// state, as a lane's registers are, not a copy of the weight: any lane may make one where it measures faster.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// A type's prompt kernels on a device (its plan's <see cref="VulkanForm.Prompt"/> slot): a plain float's float tile
    /// shapes and term lane, or another type's decode tile shapes.
    /// </summary>
    internal sealed class PromptKernels(PlainFloat kind, VulkanKernel?[] tiles, VulkanKernel? terms, TermLaneForm? termForm, VulkanReader? reader = null,
        VulkanKernel?[]? decodeTiles = null, TermSpec? termSpec = null, VulkanKernel?[]? dotTiles = null, VulkanKernel? s8 = null, S8Spec? s8Spec = null,
        VulkanKernel? coop2 = null, Coop2Spec? coop2Spec = null, VulkanKernel? coop2Terms = null, Coop2TermSpec? coop2TermSpec = null, VulkanKernel? coop2Tall = null,
        VulkanKernel?[]? termsStaged = null, VulkanKernel? xTerms = null, VulkanKernel? coop2Half = null, Coop2HalfSpec? coop2HalfSpec = null,
        VulkanKernel? coop2Piped = null, VulkanKernel? coop2PipedTall = null, VulkanKernel? coop2HalfPiped = null, VulkanKernel? coop2Quads = null,
        VulkanKernel? coop2QuadsTall = null, VulkanKernel? coop2Cover = null, VulkanKernel? coop2CoverTall = null, VulkanKernel? coop2Wide = null)
    {
        /// <summary>
        /// The int8 lane staged ahead by 16-byte loads in its wide form (VulkanKernels.Coop2Piped.cs, <see cref="Coop2Spec.ColumnTiles"/>
        /// 2: two tiles of x's rows by two of W's, x in one stage; the staged lane's bits); null where <see cref="Coop2QuadsTall"/>
        /// is, or its workgroup memory and the device's reserve for workgroup-scope matrices pass the device's.
        /// </summary>
        public VulkanKernel? Coop2Wide => coop2Wide;

        /// <summary>
        /// The int8 lane staged ahead by 16-byte loads in its covering form over one tile of 64 rows of x (VulkanKernels.Coop2Piped.cs,
        /// <see cref="Coop2Spec.Covering"/>: W's blocks by the 16-byte words that cover them, the staged lane's bits); null where
        /// a pattern block is whole 16-byte words, where <see cref="Coop2Quads"/> is null, or its workgroup memory passes the device's.
        /// </summary>
        public VulkanKernel? Coop2Cover => coop2Cover;

        /// <summary>The same over two tiles of 64 rows of x; null where <see cref="Coop2QuadsTall"/> is, or as <see cref="Coop2Cover"/>.</summary>
        public VulkanKernel? Coop2CoverTall => coop2CoverTall;

        /// <summary>
        /// The cooperative_matrix2 int8 lane staged ahead by 16-byte loads over one tile of 64 rows of x (VulkanKernels.Coop2Piped.cs,
        /// <see cref="Coop2Spec.Quads"/>: the staged lane's bits); null where <see cref="Coop2Piped"/> is, or its workgroup
        /// memory passes the device's.
        /// </summary>
        public VulkanKernel? Coop2Quads => coop2Quads;

        /// <summary>The same over two tiles of 64 rows of x; null where <see cref="Coop2PipedTall"/> is, or its workgroup memory passes the device's.</summary>
        public VulkanKernel? Coop2QuadsTall => coop2QuadsTall;

        /// <summary>
        /// The cooperative_matrix2 int8 lane staged ahead over one tile of 64 rows of x (VulkanKernels.Coop2Piped.cs: the
        /// int8 lane's bits, each step's loads in flight while the matrices run over the step before); null where
        /// <see cref="Coop2"/> is, or its workgroup memory passes the device's.
        /// </summary>
        public VulkanKernel? Coop2Piped => coop2Piped;

        /// <summary>The cooperative_matrix2 int8 lane staged ahead over two tiles of 64 rows of x; null where <see cref="Coop2Tall"/> is, or its workgroup memory passes the device's.</summary>
        public VulkanKernel? Coop2PipedTall => coop2PipedTall;

        /// <summary>The cooperative_matrix2 float16 lane staged ahead (VulkanKernels.Coop2Piped.cs); null where <see cref="Coop2Half"/> is, or its workgroup memory passes the device's.</summary>
        public VulkanKernel? Coop2HalfPiped => coop2HalfPiped;

        /// <summary>
        /// The cooperative_matrix2 float16 lane (VulkanKernels.Coop2Half.cs: B the codes' int8s as float16s, made in registers;
        /// null where the description has no float16 reading, the device reports no workgroup-scope float16 shape that tiles
        /// it, or its workgroup memory passes the device's).
        /// </summary>
        public VulkanKernel? Coop2Half => coop2Half;

        /// <summary>The cooperative_matrix2 float16 lane's spec, or null.</summary>
        public Coop2HalfSpec? Coop2HalfSpec => coop2HalfSpec;

        /// <summary>How the cooperative_matrix2 float16 lane takes x (float16 terms, each row in its power of two), or null where it is not made.</summary>
        public TermLaneForm? HalfForm => coop2Half is not null && reader?.Half is { } half ? new TermLaneForm(PlainFloat.Half, 1, half.XTerms) : null;

        /// <summary>
        /// The KHR term lane staged ahead in each tile of <see cref="VulkanKernels.TermsStagedTiles"/> (VulkanKernels.TermsStaged.cs:
        /// x's terms made once a product, each step's loads in flight while the matrices run over the step before); none
        /// where <see cref="Terms"/> is null, null where the matrix shape does not tile it or its workgroup memory passes the
        /// device's.
        /// </summary>
        public VulkanKernel?[] TermsStaged => termsStaged ?? [];

        /// <summary>
        /// The pass that writes x's terms for <see cref="TermsStaged"/> (a plain float's), or for <see cref="Coop2Half"/> (another
        /// type's: float16 terms in each row's power of two); null where there is none.
        /// </summary>
        public VulkanKernel? XTerms => xTerms;

        /// <summary>
        /// The cooperative_matrix2 int8 lane over two tiles of 64 rows of x a workgroup, both over the same B (W's int8s made
        /// once for 128 rows of x); null where <see cref="Coop2"/> is, or its workgroup memory passes the device's.
        /// </summary>
        public VulkanKernel? Coop2Tall => coop2Tall;

        /// <summary>
        /// The cooperative_matrix2 term lane of a float32 weight (null for other codes, where the device reports no
        /// workgroup-scope bfloat16 shape the lane tiles, or its workgroup memory passes the device's).
        /// </summary>
        public VulkanKernel? Coop2Terms => coop2Terms;

        /// <summary>The cooperative_matrix2 term lane's spec (its grouped variant is made from it), or null.</summary>
        public Coop2TermSpec? Coop2TermSpec => coop2TermSpec;

        /// <summary>
        /// The cooperative_matrix2 int8 lane (null where the reading has no int8 lane, the device reports no workgroup-scope
        /// int8 shape that tiles it, or its workgroup memory passes the device's; over codes that are their own int8s as
        /// stored it runs only where the backend enables coop2bytes).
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
            || coop2 is not null || coop2Terms is not null || TermsStaged.Any(t => t is not null) || coop2Half is not null;

        /// <summary>The float tile in each shape of <see cref="VulkanKernels.PromptTiles"/> (null where its workgroup memory passes the device's).</summary>
        public VulkanKernel?[] Tiles => tiles;

        /// <summary>The KHR term lane of 16-bit codes (null for float32 codes, where the device reports no matrix shape of its kind, or no count of x's terms passes the gate).</summary>
        public VulkanKernel? Terms => terms;

        /// <summary>How the term lane takes the weight and x.</summary>
        public TermLaneForm? TermForm => termForm;
    }

    // The prompt lanes' numbers (apart from the few-row lanes' choices, below 64): the float tile's shapes, the decode
    // tile's, the integer-dot tile's, the KHR term lane, the int8-matrix lane, the cooperative_matrix2 int8 lane, the
    // cooperative_matrix2 term lane, the cooperative_matrix2 int8 lane over two tiles of x's rows, the few-row rows lane in
    // passes of 8 at its formula's group, the cooperative_matrix2 float16 lane (past the staged term lane's, which run to
    // 127), the cooperative_matrix2 lanes staged ahead (the int8 lane over one and two tiles of x's rows, the float16 lane),
    // and the int8 lane staged ahead by 16-byte loads over one and two tiles of x's rows, then its covering form (W's blocks
    // that are not whole 16-byte words by the 16-byte words that cover them) over one and two. The numbers run from
    // PromptTileLane, fewer than 64 apart (AddPrompt's mask of the lanes offered); PromptLanesMost bounds the candidates a
    // shape is offered (the lanes and each split lane's splits of k). The wide form (136) is the lane by 16-byte loads over two
    // tiles of x's rows and two of W's.
    private const int PromptTileLane = 100, DecodeTileLane = 108, DotTileLane = 112, PromptTermLane = 116, S8Lane = 117, Coop2Lane = 118, Coop2TermLane = 119,
        Coop2TallLane = 120, PromptTermStagedLane = 121, PromptRowsLane = 124, Coop2HalfLane = 128, Coop2PipedLane = 129, Coop2PipedTallLane = 130,
        Coop2HalfPipedLane = 131, Coop2QuadsLane = 132, Coop2QuadsTallLane = 133, Coop2CoverLane = 134, Coop2CoverTallLane = 135, Coop2WideLane = 136, PromptLanesMost = 96;

    // The staged term lane's lanes: one a place of VulkanKernels.TermsStagedTiles, from PromptTermStagedLane on, past the
    // few-rows rows lane's number; and the place of a lane (-1 for another lane).
    private static int StagedLane(int tile) => PromptTermStagedLane + tile + (PromptTermStagedLane + tile >= PromptRowsLane ? 1 : 0);

    private static int StagedTileOf(int lane) =>
        lane != PromptRowsLane && lane - PromptTermStagedLane - (lane > PromptRowsLane ? 1 : 0) is var tile && (uint)tile < (uint)VulkanKernels.TermsStagedTiles.Length ? tile : -1;

    // A prompt choice: the lane's number in its low byte, and above it log2 of the splits of k the lane runs in (the int8
    // lanes over x's digits: KSplit, each split's sums a plane of their own, added in the planes' order after; 0 for one).
    // The splits offered are 2, 4, ... up to 2^MostSplitLog, each split at least SplitValues values of k: the measured choice
    // picks, so a product of few workgroups (few rows of W or of x) fills the device with workgroups over parts of k.
    private const int SplitShift = 8, MostSplitLog = 3, SplitValues = 8 * XDigitFormat.Block;

    // A choice's lane and its splits of k.
    private static int LaneOf(int choice) => choice & ((1 << SplitShift) - 1);

    private static int SplitsOf(int choice) => 1 << (choice >> SplitShift);

    // Whether a lane runs over splits of k: the int8 lanes over x's digits (the integer-dot tile, int8-matrix and
    // cooperative_matrix2 lanes) and the cooperative_matrix2 float16 lanes.
    private static bool SplitLane(int lane) => lane is S8Lane or Coop2Lane or Coop2TallLane or Coop2HalfLane or Coop2PipedLane or Coop2PipedTallLane or Coop2HalfPipedLane
        or Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane or Coop2CoverTallLane or Coop2WideLane || (uint)(lane - DotTileLane) < (uint)VulkanKernels.DotTileRows.Length;

    // The largest log2 of the splits of k offered: 2^s splits while each keeps at least SplitValues values, at most MostSplitLog.
    private static int SplitLogs(int k)
    {
        int logs = 0;
        while (logs < MostSplitLog && k / SplitValues >= 2 << logs)
        {
            logs++;
        }

        return logs;
    }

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

            // The cooperative_matrix2 int8 lane for every int8 reading (codes that are their own int8s as stored too, beside
            // the int8-matrix lane), at the workgroup-scope int8 shape of the most invocations that tiles it (it runs only where
            // this backend enables cooperative_matrix2's per-element operations; over codes stored as int8s, also coop2bytes).
            VulkanKernel? coop2 = null, coop2Tall = null, coop2Piped = null, coop2PipedTall = null, coop2Quads = null, coop2QuadsTall = null, coop2Cover = null,
                coop2CoverTall = null, coop2Wide = null;
            Coop2Spec? coop2Spec = null;
            var device = Probe.Value.Devices[_ordinal].Features;
            if (reader is { Narrow.Lanes: true } && Coop2Threads(device) is int threads)
            {
                var spec = new Coop2Spec(threads);
                var spirv = VulkanKernels.Coop2Tile(reader, spec);
                if (spirv.SharedBytes + device.Coop2Limits.ReservedShared <= Limits.SharedBytes)
                {
                    (coop2, coop2Spec) = (Kernel(spirv, defaultSubgroupSize: true), spec);

                    // Two tiles of x's rows over each B made (its own candidate: half the per-element reads of W a row of x).
                    var tall = VulkanKernels.Coop2Tile(reader, spec with { RowTiles = 2 });
                    coop2Tall = tall.SharedBytes + device.Coop2Limits.ReservedShared <= Limits.SharedBytes ? Kernel(tall, defaultSubgroupSize: true) : null;

                    // Both staged ahead (their own candidates: each step's loads in flight while the matrices run over the step
                    // before, one barrier a step).
                    coop2Piped = FitKernel(VulkanKernels.Coop2PipedTile(reader, spec), device);
                    coop2PipedTall = FitKernel(VulkanKernels.Coop2PipedTile(reader, spec with { RowTiles = 2 }), device);

                    // Staged ahead by 16-byte loads (their own candidates: a quarter of the loads).
                    coop2Quads = coop2Piped is null ? null : FitKernel(VulkanKernels.Coop2PipedTile(reader, spec with { Quads = true }), device);
                    coop2QuadsTall = coop2PipedTall is null ? null : FitKernel(VulkanKernels.Coop2PipedTile(reader, spec with { RowTiles = 2, Quads = true }), device);

                    // Two tiles of W's rows over the two of x's, x in one stage (its own candidate: half x's reads an output),
                    // where its workgroup memory and the device's reserve fit.
                    coop2Wide = coop2QuadsTall is null ? null : FitKernel(VulkanKernels.Coop2PipedTile(reader, spec with { RowTiles = 2, Quads = true, ColumnTiles = 2 }), device);

                    // Their covering form where a pattern block is not whole 16-byte words (their own candidates: W's blocks by
                    // the 16-byte words that cover them).
                    if (reader.PatternBytes % 16 != 0)
                    {
                        coop2Cover = coop2Quads is null ? null : FitKernel(VulkanKernels.Coop2PipedTile(reader, spec with { Quads = true, Covering = true }), device);
                        coop2CoverTall = coop2QuadsTall is null ? null
                            : FitKernel(VulkanKernels.Coop2PipedTile(reader, spec with { RowTiles = 2, Quads = true, Covering = true }), device);
                    }
                }
            }

            // The cooperative_matrix2 float16 lane where the description has a float16 reading (VulkanReader.Half), at the
            // workgroup-scope float16 shape of the most invocations that tiles it, with the pass of x's float16 terms (it runs
            // only where this backend enables cooperative_matrix2, float16 and the lane: IDRAK_VULKAN_HIDE coop2half).
            VulkanKernel? coop2Half = null, halfTerms = null, coop2HalfPiped = null;
            Coop2HalfSpec? coop2HalfSpec = null;
            if (reader.Half is { } half && Coop2HalfThreads(device, half.Depth) is int halfThreads)
            {
                var spec = new Coop2HalfSpec(halfThreads);
                var spirv = VulkanKernels.Coop2HalfTile(reader, spec);
                if (spirv.SharedBytes + device.Coop2Limits.ReservedShared <= Limits.SharedBytes)
                {
                    (coop2Half, coop2HalfSpec) = (Kernel(spirv, defaultSubgroupSize: true), spec);
                    halfTerms = Kernel(VulkanKernels.PromptXTerms(new TermLaneForm(PlainFloat.Half, 1, half.XTerms), Width), defaultSubgroupSize: true);
                    coop2HalfPiped = FitKernel(VulkanKernels.Coop2HalfPipedTile(reader, spec), device);   // staged ahead: its own candidate
                }
            }

            return new PromptKernels(kind, [], null, null, reader, decodeTiles, dotTiles: dotTiles, s8: s8, s8Spec: s8Spec, coop2: coop2, coop2Spec: coop2Spec,
                coop2Tall: coop2Tall, xTerms: halfTerms, coop2Half: coop2Half, coop2HalfSpec: coop2HalfSpec, coop2Piped: coop2Piped, coop2PipedTall: coop2PipedTall,
                coop2HalfPiped: coop2HalfPiped, coop2Quads: coop2Quads, coop2QuadsTall: coop2QuadsTall, coop2Cover: coop2Cover, coop2CoverTall: coop2CoverTall, coop2Wide: coop2Wide);
        }

        var tiles = new VulkanKernel?[VulkanKernels.PromptTiles.Length];
        for (int shape = 0; shape < tiles.Length; shape++)
        {
            var spirv = VulkanKernels.PromptTile(kind, shape);
            tiles[shape] = spirv.SharedBytes <= Limits.SharedBytes ? Kernel(spirv, defaultSubgroupSize: false) : null;
        }

        // The KHR term lane of 16-bit codes (W as stored), in the matrix shape the device reports for its kind; and the same
        // lane staged ahead, with the pass that makes x's terms for it, where its workgroup memory fits.
        VulkanKernel? terms = null, xTerms = null;
        VulkanKernel?[]? termsStaged = null;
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

            if (terms is not null)
            {
                var staged = new VulkanKernel?[VulkanKernels.TermsStagedTiles.Length];
                for (int tile = 0; tile < staged.Length; tile++)
                {
                    var (rows, columns, depth) = VulkanKernels.TermsStagedTiles[tile];
                    staged[tile] = VulkanKernels.TermsStagedShapeTiles(shape2, rows, columns) && VulkanKernels.TermsStagedSharedBytes(f, rows, columns, depth) <= Limits.SharedBytes
                        ? Kernel(VulkanKernels.PromptTermsStaged(new TermSpec(f, shape2, CoopWidth, depth), rows, columns), defaultSubgroupSize: true)
                        : null;
                }

                if (staged.Any(s => s is not null))
                {
                    (termsStaged, xTerms) = (staged, Kernel(VulkanKernels.PromptXTerms(f, Width), defaultSubgroupSize: true));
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

        return new PromptKernels(kind, tiles, terms, form, reader, null, termSpec, coop2Terms: coop2Terms, coop2TermSpec: coop2TermSpec, termsStaged: termsStaged,
            xTerms: xTerms);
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
    private int AddPrompt(PromptKernels kernels, int k, Span<int> into, out ulong offered, bool experts = false)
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

            // Staged ahead in each of its tiles (IDRAK_VULKAN_HIDE stagedterms takes it away): W's rows whole 16-byte words;
            // one product's rows.
            for (int tile = 0; !experts && tile < kernels.TermsStaged.Length; tile++)
            {
                if (TermsStagedTakes(kernels, tile, k))
                {
                    Offer(into, ref count, ref offered, StagedLane(tile));
                }
            }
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
            if (!experts && kernels.Coop2Tall is not null)
            {
                Offer(into, ref count, ref offered, Coop2TallLane);
            }

            // Staged ahead (IDRAK_VULKAN_HIDE coop2piped takes them away), then staged ahead by 16-byte loads (coop2quads), then
            // their covering form (coop2cover): one product's rows.
            for (int lane = Coop2PipedLane; !experts && lane <= Coop2PipedTallLane; lane++)
            {
                if (Coop2PipedTakes(kernels, lane, k))
                {
                    Offer(into, ref count, ref offered, lane);
                }
            }

            for (int lane = Coop2QuadsLane; !experts && lane <= Coop2WideLane; lane++)
            {
                if (Coop2PipedTakes(kernels, lane, k))
                {
                    Offer(into, ref count, ref offered, lane);
                }
            }
        }

        if (!experts && Coop2HalfTakes(kernels, k))
        {
            Offer(into, ref count, ref offered, Coop2HalfLane);
            if (Coop2PipedTakes(kernels, Coop2HalfPipedLane, k))
            {
                Offer(into, ref count, ref offered, Coop2HalfPipedLane);
            }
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

        // The int8 lanes again over splits of k (a plain product's: an expert's rows take every block), after every lane
        // over the whole of k.
        int logs = experts ? 0 : SplitLogs(k), lanes = count;
        for (int i = 0; i < lanes && logs > 0; i++)
        {
            if (SplitLane(into[i]))
            {
                for (int s = 1; s <= logs; s++)
                {
                    into[count++] = into[i] | (s << SplitShift);
                }
            }
        }

        return count;

        static void Offer(Span<int> into, ref int count, ref ulong offered, int lane)
        {
            into[count++] = lane;
            offered |= 1UL << (lane - PromptTileLane);
        }
    }

    // Whether `choice` (a stored one) is one AddPrompt offered: its lane's bit in `offered` (the prompt lanes' numbers run
    // from PromptTileLane, fewer than 64 apart), and splits of k only for a lane that runs over them.
    private static bool PromptOffered(ulong offered, int choice)
    {
        int lane = LaneOf(choice), log = choice >> SplitShift;
        return (uint)(lane - PromptTileLane) < 64u && ((offered >> (lane - PromptTileLane)) & 1) != 0 && (log == 0 || log <= MostSplitLog && SplitLane(lane));
    }

    // The stored product by the measured prompt lane; false where no lane reads the weight here (the host's then). A lane
    // whose kernel the driver refuses here (a choice stored where it built: VulkanBackend.Refusals.cs) is withdrawn on this
    // backend and the product's lane chosen again among the rest (measured where it can be), once a lane.
    private bool PromptProduct(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        while (true)
        {
            if (!PromptLane(x, weight, y, m, n, k, out var kernels, out int lane))
            {
                return false;
            }

            try
            {
                return lane < 0 || RunPrompt(lane, kernels, x, weight, y, m, n, k);
            }
            catch (KernelUnavailableException refused) when (OwnRefusal(refused))
            {
                if (!WithdrawPromptLane(kernels, lane))
                {
                    throw;
                }
            }
        }
    }

    // Whether `refused` is this backend's own refusal (the injection's or its driver's), not another backend's.
    private bool OwnRefusal(KernelUnavailableException refused) => refused.Refusal is { } refusal && ReferenceEquals(refusal.Owner, this);

    // The prompt lanes this backend withdrew (a kernel one of them ran was refused here), by the kernels they ran from (a
    // type's prompt kernels, or its experts' kernels: a device's, which its backends share): bit (lane - PromptTileLane) of
    // each. Guarded by _refusing, looked up only once any is (_anyWithdrawn).
    private readonly List<(object Kernels, ulong Lanes)> _withdrawnLanes = [];
    private volatile bool _anyWithdrawn;

    // The lanes of `kernels` this backend withdrew (bits as AddPrompt's `offered`).
    private ulong WithdrawnLanes(object kernels)
    {
        if (!_anyWithdrawn)
        {
            return 0;
        }

        lock (_refusing)
        {
            foreach (var (made, lanes) in _withdrawnLanes)
            {
                if (ReferenceEquals(made, kernels))
                {
                    return lanes;
                }
            }
        }

        return 0;
    }

    // Withdraws `choice`'s lane of `kernels` on this backend; false where it is withdrawn already (or not a prompt lane).
    private bool WithdrawPromptLane(object kernels, int choice)
    {
        int lane = LaneOf(choice);
        if ((uint)(lane - PromptTileLane) >= 64u)
        {
            return false;
        }

        ulong bit = 1UL << (lane - PromptTileLane);
        lock (_refusing)
        {
            _anyWithdrawn = true;
            for (int i = 0; i < _withdrawnLanes.Count; i++)
            {
                if (ReferenceEquals(_withdrawnLanes[i].Kernels, kernels))
                {
                    if ((_withdrawnLanes[i].Lanes & bit) != 0)
                    {
                        return false;
                    }

                    _withdrawnLanes[i] = (kernels, _withdrawnLanes[i].Lanes | bit);
                    return true;
                }
            }

            _withdrawnLanes.Add((kernels, bit));
            return true;
        }
    }

    // Leaves this backend's withdrawn lanes of `kernels` out of `candidates` (AddPrompt's, in their order) and `offered`:
    // the count left.
    private int LeaveWithdrawn(object kernels, Span<int> candidates, ref ulong offered)
    {
        ulong withdrawn = WithdrawnLanes(kernels);
        if (withdrawn == 0)
        {
            return candidates.Length;
        }

        offered &= ~withdrawn;
        int kept = 0;
        foreach (int lane in candidates)
        {
            if (((withdrawn >> (lane - PromptTileLane)) & 1) == 0)
            {
                candidates[kept++] = lane;
            }
        }

        return kept;
    }

    // A product's prompt lane: its measured choice at the shape (measured here the first time, on the real operands, y
    // replaced by scratch), -1 where the product is empty, and the type's prompt kernels; false where no lane reads the
    // weight here. A lane withdrawn on this backend is no candidate, and a stored choice of it is chosen again; the key
    // counts the lanes offered, so the choice stays one key wherever the lane builds and wherever it is refused.
    private bool PromptLane(Storage x, Storage weight, Storage y, int m, int n, int k, out PromptKernels kernels, out int lane)
    {
        (kernels, lane) = (null!, -1);
        if (weight.Description is not { } description || PromptOf(description) is not { Any: true } made || !Fit(x, weight, y))
        {
            return false;
        }

        kernels = made;
        if (m <= 0 || n <= 0)
        {
            return true;
        }

        Span<int> candidates = stackalloc int[PromptLanesMost];
        int offeredCount = AddPrompt(kernels, k, candidates, out ulong offered);
        int count = LeaveWithdrawn(kernels, candidates[..offeredCount], ref offered);
        if (count == 0)
        {
            return false;
        }

        lane = candidates[0];
        if (PinnedRouteForTests is int pinned && pinned < count)
        {
            lane = candidates[pinned];                                     // (tests: a lane pinned, nothing measured)
        }
        else if (count > 1)
        {
            var key = PromptKey(description, m, n, k, offeredCount);
            if (!TryTuned(key, out lane) || !PromptOffered(offered, lane))
            {
                lane = candidates[0];
                if (CanTune)
                {
                    lane = MeasurePrompt(key, candidates[..count].ToArray(), kernels, x, weight, y, m, n, k);
                }
            }

            if (Reported(weight, 0, m, key, out int[]? open))
            {
                string name = $"{PromptName(lane, kernels)} (of {count} lanes)";
                ProductRoutes.Chose(Kind, string.Create(CultureInfo.InvariantCulture,
                    $"described ({description.Values} values in {description.Bytes} bytes) {m}x{k}->{n}"), open is null ? name : OpenSaid(name, open));
            }
        }

        return true;
    }

    // A prompt's group of 2 or 3 products of one x over weights of one description (the queries', keys' and values'; the
    // gate's and the up's: Linear.StoredMany): each product's lane asked first (PromptLane: measured the first time), then
    // x's terms made once where a lane is the staged term lane and x's digits once where a lane takes x as int8 digits
    // (every such lane of the reader takes them in one format), each product run by its lane over them, both released
    // after the last. False before anything runs where a weight is not one the prompt lanes read here (the caller runs each
    // product on its own). Every output is what its own product gives. A lane whose kernel the driver refuses here is
    // withdrawn on this backend (PromptProduct) and every product's lane asked again.
    private bool PromptMany(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        if (products.Length is < 2 or > 3 || products[0].Values.Description is not { } description)
        {
            return false;
        }

        Span<int> lanes = stackalloc int[3];
        while (true)
        {
            PromptKernels? kernels = null;
            for (int p = 0; p < products.Length; p++)
            {
                var (values, output, columns) = products[p];
                if (!Equals(values.Description, description) || !PromptLane(x, values, output, m, columns, k, out kernels, out lanes[p]))
                {
                    return false;
                }
            }

            int running = -1;                                                  // the lane whose terms, digits or product are being made
            try
            {
                return PromptManyRun(x, m, k, products, kernels!, lanes, ref running);
            }
            catch (KernelUnavailableException refused) when (OwnRefusal(refused))
            {
                if (!WithdrawPromptLane(kernels!, running))
                {
                    throw;
                }
            }
        }
    }

    // PromptMany's run of each product by its lane (`lanes`, asked already), x's terms and digits made once over them;
    // `running`: the lane at work, for a refusal.
    private bool PromptManyRun(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, PromptKernels kernels,
        ReadOnlySpan<int> lanes, ref int running)
    {
        MadeTerms? terms = null;
        MadeDigits? digits = null;
        try
        {
            for (int p = 0; p < products.Length; p++)
            {
                running = lanes[p];
                if (terms is null && StagedTileOf(LaneOf(lanes[p])) is >= 0 and var tile && TermsStagedTakes(kernels, tile, k) && kernels.TermForm is { } form)
                {
                    terms = MakeTerms(kernels, form, x, m, k);
                }

                int lane = LaneOf(lanes[p]);
                if (terms is null && (lane == Coop2HalfLane ? Coop2HalfTakes(kernels, k) : lane == Coop2HalfPipedLane && Coop2PipedTakes(kernels, lane, k))
                    && kernels.HalfForm is { } halfForm)
                {
                    terms = MakeTerms(kernels, halfForm, x, m, k);
                }

                if (digits is null && DigitLaneTakes(kernels, LaneOf(lanes[p]), k) && PromptDigitFormat(kernels.Reader!) is var format
                    && format.DigitWords(m, k) <= int.MaxValue && x.Length >= (long)m * k)
                {
                    digits = MakeDigits(x, m, k, format);
                }
            }

            for (int p = 0; p < products.Length; p++)
            {
                var (values, output, columns) = products[p];
                running = lanes[p];
                if (lanes[p] >= 0 && !RunPrompt(lanes[p], kernels, x, values, output, m, columns, k, terms, digits))
                {
                    base.StoredMatMulKernel(x, values, output, m, columns, k);    // as a product alone whose lane did not run
                }
            }

            return true;
        }
        finally
        {
            terms?.Release();
            digits?.Release();
        }
    }

    // The measured choice's key: the shape (a prompt's rows by class), the lanes' count, the description's number.
    /// <summary>
    /// Tests: a stored weight's prompt product at the shape (PromptLane's): its choice's key, its candidates and each one's
    /// line as the product's report names it decided; null where no prompt lane reads the weight here.
    /// </summary>
    internal (VulkanTuneKey Key, int[] Lanes, string[] Lines)? PromptChoiceForTests(Storage weight, int m, int n, int k)
    {
        if (weight.Description is not { } description || PromptOf(description) is not { Any: true } kernels)
        {
            return null;
        }

        Span<int> candidates = stackalloc int[PromptLanesMost];
        int offeredCount = AddPrompt(kernels, k, candidates, out ulong offered);
        int count = LeaveWithdrawn(kernels, candidates[..offeredCount], ref offered);
        int[] lanes = [.. candidates[..count]];
        return (PromptKey(description, m, n, k, offeredCount), lanes, [.. lanes.Select(lane => $"{PromptName(lane, kernels)} (of {count} lanes)")]);
    }

    private static VulkanTuneKey PromptKey(TypeDescription description, int m, int n, int k, int count) =>
        new(VulkanTuneOp.ProductRoute, 6000, m <= 8 ? m : TuneSizes.Class(m), n, k, count, 0, VulkanTypePlan.Of(description).KeyNumber);

    // Measures the lanes on the real operands, y replaced by scratch. Kept apart so the product's usual calls make no closure.
    // A tie of the cold timing is re-timed inside the real pass (Tune's inPass): PromptProduct asks its lane once a
    // product, at its dispatch (StoredProductRounding asks it only from the proof). The clearly slower lanes are left out on
    // parts of x's rows (VulkanParts: the products of x's first rows, a prompt's more than a decoding step's).
    private int MeasurePrompt(VulkanTuneKey key, int[] candidates, PromptKernels kernels, Storage x, Storage weight, Storage y, int m, int n, int k) =>
        TuneWithScratch(key, WithinRoom(key, candidates, kernels, m, n, k), 0, [x, weight, y], 1UL << 2, (lane, s) => RunPrompt(lane, kernels, s[0], s[1], s[2], m, n, k), inPass: true,
            partsOf: s => new VulkanParts(m, "rows", static (_, rows) => rows > DecodeRows, (lane, rows) => RunPrompt(lane, kernels, s[0], s[1], s[2], rows, n, k)));

    // The candidates a prompt measurement times: those that fit the room the device has now (IMemoryReport.ReportAvailableMemory:
    // what the driver's memory budget leaves this process, less the reserve, or the heap less what is in use and the reserve
    // where the budget is not reported), and, where the storages are mapped into the process (UnifiedMemory: an integrated
    // device's system memory, a mapped heap), the room the host has as well (CpuBackend.HostAvailable: the physical memory
    // and the commit the system can still give, less the host's reserve, CpuBackend.HostReserve): a mapped heap's budget can
    // stand far above what the system can commit. A candidate over splits of k needs its partial sums (planes · m · n
    // floats, PartialSums) on top of what the measurement itself holds while it runs (MeasurementHoldings: the scratch
    // output, x's digits or terms, the cold timing's read past the L2); one whose need passes the room could not run in real
    // use either: it is left out of the measurement, reported (Telemetry.DeviceFailed, shown with -v) and logged
    // (IDRAK_TUNE_LOG). The first candidate (the whole of k) always stays; the key and the lanes offered are as they were.
    private int[] WithinRoom(VulkanTuneKey key, int[] candidates, PromptKernels kernels, int m, int n, int k)
    {
        if (((IMemoryReport)this).ReportAvailableMemory() is not { } room)
        {
            return candidates;
        }

        long device = room, host = -1;
        if (UnifiedMemory)
        {
            host = Math.Max(0, Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailable() - Idrak.Abstraction.Devices.Cpu.CpuBackend.HostReserve(MemoryReserve));
            room = Math.Min(room, host);
        }

        long holdings = MeasurementHoldings(m, n, k);
        var (kept, left) = KeepWithinRoom(candidates, choice => PartialSumsBytes(choice, kernels, m, n, k), holdings, room);
        if (left.Length == 0)
        {
            return candidates;
        }

        static string MiB(long bytes) => (bytes / 1048576.0).ToString("F0", CultureInfo.InvariantCulture) + " MiB";
        string sums = string.Join(", ", left.Select(c => MiB(PartialSumsBytes(c, kernels, m, n, k))).Distinct());
        string message = string.Create(CultureInfo.InvariantCulture, $"a prompt product's measurement ({m}x{k}->{n}) leaves out {left.Length} of its splits of k: ")
            + $"their partial sums of {sums} and the measurement's own {MiB(holdings)} pass the room, {MiB(room)} (the device's {MiB(device)}"
            + (host >= 0 ? $", the host's {MiB(host)} after its reserve)" : ")");
        Idrak.Abstraction.Diagnostics.Telemetry.DeviceFailed(new Idrak.Abstraction.Diagnostics.DeviceFailed("vulkan", host >= 0 ? "IDRAK_HOST_MEMORY_RESERVE_MB" : "IDRAK_GPU_MEMORY_RESERVE_MB", message, RetriedOnHost: false,
            Hint: "the splits left out are not timed; the product runs over the lanes that fit"));
        if (LogTuning)
        {
            Console.Error.WriteLine($"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({message}: {string.Join(" ", left)})");
        }

        return kept;
    }

    // What a prompt measurement holds beside a candidate's partial sums while it runs: the scratch output (m · n floats:
    // TuneWithScratch), x's int8 digits or terms (at most m · k floats' worth), and the cold timing's read of twice the L2
    // (MeasureCold's flush).
    internal long MeasurementHoldings(int m, int n, int k) => 4L * m * n + 4L * m * k + 2 * L2Bytes;

    /// <summary>
    /// <paramref name="candidates"/> split by the room: those of no partial sums (<paramref name="bytes"/> 0: the whole of k)
    /// and those whose partial sums with the measurement's <paramref name="holdings"/> fit <paramref name="room"/> kept in
    /// order, the first always, the others left out. Pure, for tests.
    /// </summary>
    internal static (int[] Kept, int[] Left) KeepWithinRoom(int[] candidates, Func<int, long> bytes, long holdings, long room)
    {
        var kept = new List<int>(candidates.Length);
        var left = new List<int>();
        foreach (int choice in candidates)
        {
            long need = bytes(choice);
            (kept.Count == 0 || need == 0 || need + holdings <= room ? kept : left).Add(choice);
        }

        return ([.. kept], [.. left]);
    }

    // The bytes of the partial sums `choice` writes over its splits of k (RunOnDigits' and RunOnHalves' planes · m · n
    // floats), 0 for a choice over the whole of k (or one whose planes the device's limits keep to one).
    private long PartialSumsBytes(int choice, PromptKernels kernels, int m, int n, int k)
    {
        int splits = SplitsOf(choice);
        if (splits <= 1 || !SplitLane(LaneOf(choice)) || kernels.Reader is not { } reader || reader.PatternValues <= 0)
        {
            return 0;
        }

        int blocks = k / reader.PatternValues, span = (blocks + splits - 1) / splits, planes = (blocks + span - 1) / span;
        long values = (long)planes * m * n;
        if (planes <= 1 || values > int.MaxValue || BlockBytes((int)values) > MaxStorageBytes || planes > Limits.MaxGroupsZ)
        {
            return 0;                                                       // run over one plane (RunOnDigits, RunOnHalves)
        }

        return BlockBytes((int)values);
    }

    // One prompt lane's product (a choice: its lane over its splits of k; the staged term lane over `terms` and a lane over
    // x's int8 digits over `digits` where a group of products of x made them, else its own); false where its grid passes
    // the device's workgroup counts.
    private bool RunPrompt(int choice, PromptKernels kernels, Storage x, Storage weight, Storage y, int m, int n, int k, MadeTerms? terms = null,
        MadeDigits? digits = null)
    {
        int lane = LaneOf(choice), splits = SplitsOf(choice);
        if (splits > 1 && !SplitLane(lane))
        {
            return false;
        }

        if (lane == PromptRowsLane)
        {
            return ProductShape(x, weight, y, m, n, k, out var shaped, out long rowBytes, out int blocks)
                && RunProduct(ProductCandidates(shaped, blocks)[0], shaped, x, weight, y, m, n, k, rowBytes, blocks);
        }

        if (StagedTileOf(lane) is >= 0 and var tile)
        {
            return RunTermsStaged(kernels, tile, x, weight, y, m, n, k, terms);
        }

        if ((uint)(lane - DotTileLane) < (uint)kernels.DotTiles.Length)
        {
            return DotTileTakes(kernels, k) && RunOnDigits(kernels.DotTiles[lane - DotTileLane], 4 * VulkanKernels.DotTileRows[lane - DotTileLane], VulkanKernels.DecodeTileColumns,
                kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane == S8Lane)
        {
            return S8Takes(kernels, k) && RunOnDigits(kernels.S8, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock, kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane == Coop2Lane)
        {
            return Coop2Takes(kernels, k) && RunOnDigits(kernels.Coop2, VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge, kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane == Coop2TallLane)
        {
            return Coop2Takes(kernels, k) && kernels.Coop2Tall is not null
                && RunOnDigits(kernels.Coop2Tall, 2 * VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge, kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane == Coop2HalfLane)
        {
            return Coop2HalfTakes(kernels, k) && RunOnHalves(kernels.Coop2Half, kernels, x, weight, y, m, n, k, splits, terms);
        }

        if (lane is Coop2PipedLane or Coop2PipedTallLane)
        {
            return Coop2PipedTakes(kernels, lane, k) && RunOnDigits(lane == Coop2PipedLane ? kernels.Coop2Piped : kernels.Coop2PipedTall,
                (lane == Coop2PipedLane ? 1 : 2) * VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge, kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane is Coop2QuadsLane or Coop2QuadsTallLane)
        {
            return Coop2PipedTakes(kernels, lane, k) && RunOnDigits(lane == Coop2QuadsLane ? kernels.Coop2Quads : kernels.Coop2QuadsTall,
                (lane == Coop2QuadsLane ? 1 : 2) * VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge, kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane == Coop2WideLane)
        {
            return Coop2PipedTakes(kernels, lane, k) && RunOnDigits(kernels.Coop2Wide, 2 * VulkanKernels.Coop2Edge, 2 * VulkanKernels.Coop2Edge, kernels.Reader!, x, weight, y, m, n, k,
                splits, digits);
        }

        if (lane is Coop2CoverLane or Coop2CoverTallLane)
        {
            // Its covering kernel where the n rows' bytes end on a 16-byte word (its last row's last 16-byte word then inside
            // the storage), else the lane by 16-byte loads it covers for, whose bits it has.
            bool whole = (long)n * (k / kernels.Reader!.PatternValues) * kernels.Reader.PatternBytes % 16 == 0;
            var covering = lane == Coop2CoverLane ? whole ? kernels.Coop2Cover : kernels.Coop2Quads : whole ? kernels.Coop2CoverTall : kernels.Coop2QuadsTall;
            return Coop2PipedTakes(kernels, lane, k) && RunOnDigits(covering, (lane == Coop2CoverLane ? 1 : 2) * VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge,
                kernels.Reader!, x, weight, y, m, n, k, splits, digits);
        }

        if (lane == Coop2HalfPipedLane)
        {
            return Coop2PipedTakes(kernels, lane, k) && RunOnHalves(kernels.Coop2HalfPiped, kernels, x, weight, y, m, n, k, splits, terms);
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

        DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [x, weight, y], push.Bytes);
        return true;
    }

    // Whether the staged term lane takes the shape here at tile `tile`: its kernel and x's terms' pass made, the KHR term
    // lane's matrices enabled with subgroups, the lane itself (IDRAK_VULKAN_HIDE stagedterms), and k a multiple of 8 (W's
    // rows whole 16-byte words).
    private bool TermsStagedTakes(PromptKernels kernels, int tile, int k) =>
        (uint)tile < (uint)kernels.TermsStaged.Length && kernels.TermsStaged[tile] is not null && kernels is { XTerms: not null, TermForm: { } form }
        && Has(form.Half ? VulkanFeatures.CoopF16 : VulkanFeatures.CoopBF16) && Has(VulkanFeatures.StagedTerms) && Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupBasic)
        && k > 0 && k % 8 == 0;

    // x [m, k]'s terms for the staged term lane, made by their pass into storages of their own (float16's row scales
    // beside them): by a product for itself, or once by a group of products of x for all of them (PromptMany), released by
    // whoever made them after its last product. Null where they pass a binding.
    internal readonly record struct MadeTerms(Storage Terms, Storage? Scales)
    {
        public void Release()
        {
            Terms.Release();                                                   // reused in queue order
            Scales?.Release();
        }
    }

    private MadeTerms? MakeTerms(PromptKernels kernels, TermLaneForm form, Storage x, int m, int k)
    {
        int rowWords = VulkanKernels.XTermRowWords(k);
        long termWords = (long)form.XTerms * m * rowWords;
        if (kernels.XTerms is null || termWords > int.MaxValue || BlockBytes((int)termWords) > MaxStorageBytes || x.Length < (long)m * k)
        {
            return null;
        }

        var terms = Allocate((int)termWords, zeroed: false);
        var scales = form.Half ? Allocate(m, zeroed: false) : null;
        Span<byte> bytes = stackalloc byte[12];
        var push = new Push(bytes).I(m).I(k).I(rowWords).Bytes;
        uint rows = (uint)Math.Clamp(m, 1, Limits.MaxGroupsX);
        if (scales is null)
        {
            DispatchKernel(kernels.XTerms, rows, 1, 1, [x, terms], push);
        }
        else
        {
            DispatchKernel(kernels.XTerms, rows, 1, 1, [x, terms, scales], push);
        }

        return new MadeTerms(terms, scales);
    }

    // The staged term lane's product at tile `tile` over x's terms: `given` (made for a group of products of x), or made
    // here for this product alone and released after it; false where it does not take the shape or its grid or storages
    // pass the device's.
    private bool RunTermsStaged(PromptKernels kernels, int tile, Storage x, Storage weight, Storage y, int m, int n, int k, MadeTerms? given)
    {
        if (!TermsStagedTakes(kernels, tile, k) || kernels.TermForm is not { } form)
        {
            return false;
        }

        var (rows, columns, _) = VulkanKernels.TermsStagedTiles[tile];
        int rowWords = VulkanKernels.XTermRowWords(k);
        long groupsX = (n + columns - 1L) / columns, groupsY = (m + rows - 1L) / rows;
        if (groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY || (long)n * k > 2L * weight.Length || (long)n * k > 2L * int.MaxValue
            || x.Length < (long)m * k || y.Length < (long)m * n || (given ?? MakeTerms(kernels, form, x, m, k)) is not { } made)
        {
            return false;
        }

        try
        {
            Span<byte> bytes = stackalloc byte[16];
            var push = new Push(bytes).I(m).I(n).I(k).I(rowWords).Bytes;
            var kernel = kernels.TermsStaged[tile]!;
            if (made.Scales is null)
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [made.Terms, weight, y], push);
            }
            else
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [made.Terms, made.Scales, weight, y], push);
            }

            return true;
        }
        finally
        {
            if (given is null)
            {
                made.Release();                                               // made for this product alone
            }
        }
    }
    // Whether prompt lane `lane` (a choice's lane) takes x as int8 digits and takes the shape here: the integer-dot tile,
    // the int8-matrix lane, the cooperative_matrix2 int8 lanes.
    private bool DigitLaneTakes(PromptKernels kernels, int lane, int k) =>
        (uint)(lane - DotTileLane) < (uint)kernels.DotTiles.Length ? DotTileTakes(kernels, k)
        : lane == S8Lane ? S8Takes(kernels, k)
        : lane == Coop2Lane ? Coop2Takes(kernels, k)
        : lane is Coop2PipedLane or Coop2PipedTallLane or Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane or Coop2CoverTallLane or Coop2WideLane ? Coop2PipedTakes(kernels, lane, k)
        : lane == Coop2TallLane && Coop2Takes(kernels, k) && kernels.Coop2Tall is not null;

    // The format the prompt lanes over x's int8 digits take x in for a reader: its narrow reading's digits, the chunk sums
    // where the description has minimums.
    private static XDigitFormat PromptDigitFormat(VulkanReader reader) => new(reader.Narrow!.Digits, reader.MinStep > 0 ? reader.Narrow.Chunk : 0);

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
    // (IDRAK_VULKAN_HIDE coop2) with its per-element operations, 8-bit integers, over codes that are their own int8s as
    // stored the lanes over them enabled (coop2bytes), k a whole number of pattern blocks.
    private bool Coop2Takes(PromptKernels kernels, int k) =>
        kernels.Coop2 is not null && Has(VulkanFeatures.Coop2 | VulkanFeatures.Int8) && (Features.Coop2Parts & Coop2PerElement) != 0 && kernels.Reader is { } reader
        && (reader.CodeBytes is null || Has(VulkanFeatures.Coop2Bytes)) && k > 0 && k % reader.PatternValues == 0;

    // cooperative_matrix2's per-element operations among its reported parts (VulkanFeatureSet.Coop2Parts bit 4).
    private const uint Coop2PerElement = 1u << 4;

    // A cooperative_matrix2 kernel where its workgroup memory and the part the device keeps for workgroup-scope matrices fit
    // the device's, else null.
    private VulkanKernel? FitKernel(SpirvKernel spirv, VulkanFeatureSet device) =>
        spirv.SharedBytes + device.Coop2Limits.ReservedShared <= Limits.SharedBytes ? Kernel(spirv, defaultSubgroupSize: true) : null;

    // Whether a cooperative_matrix2 lane staged ahead takes the shape here: the lane it stages takes it, its own kernel made,
    // and the staged lanes enabled (IDRAK_VULKAN_HIDE coop2piped; those by 16-byte loads also coop2quads; their covering
    // form also coop2cover).
    private bool Coop2PipedTakes(PromptKernels kernels, int lane, int k) => Has(VulkanFeatures.Coop2Piped) && lane switch
    {
        Coop2PipedLane => Coop2Takes(kernels, k) && kernels.Coop2Piped is not null,
        Coop2PipedTallLane => Coop2Takes(kernels, k) && kernels.Coop2PipedTall is not null,
        Coop2QuadsLane => Has(VulkanFeatures.Coop2Quads) && Coop2Takes(kernels, k) && kernels.Coop2Quads is not null,
        Coop2QuadsTallLane => Has(VulkanFeatures.Coop2Quads) && Coop2Takes(kernels, k) && kernels.Coop2QuadsTall is not null,
        Coop2CoverLane => Has(VulkanFeatures.Coop2Quads | VulkanFeatures.Coop2Cover) && Coop2Takes(kernels, k) && kernels.Coop2Cover is not null,
        Coop2CoverTallLane => Has(VulkanFeatures.Coop2Quads | VulkanFeatures.Coop2Cover) && Coop2Takes(kernels, k) && kernels.Coop2CoverTall is not null,
        Coop2WideLane => Has(VulkanFeatures.Coop2Quads | VulkanFeatures.Coop2Wide) && Coop2Takes(kernels, k) && kernels.Coop2Wide is not null,
        Coop2HalfPipedLane => Coop2HalfTakes(kernels, k) && kernels.Coop2HalfPiped is not null,
        _ => false,
    };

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

    // cooperative_matrix2's parts the float16 lane uses (VulkanFeatureSet.Coop2Parts): workgroup scope (bit 0), flexible
    // dimensions (1), per-element operations (4).
    private const uint Coop2HalfParts = 0b10011;

    // Whether the cooperative_matrix2 float16 lane takes the shape here: its kernel made, cooperative_matrix2, float16 and the
    // lane enabled (IDRAK_VULKAN_HIDE coop2, float16, coop2half) with the parts it uses, k a whole number of pattern blocks.
    private bool Coop2HalfTakes(PromptKernels kernels, int k) =>
        kernels is { Coop2Half: not null, XTerms: not null, Reader: { } reader } && Has(VulkanFeatures.Coop2 | VulkanFeatures.Float16 | VulkanFeatures.Coop2Half)
        && (Features.Coop2Parts & Coop2HalfParts) == Coop2HalfParts && k > 0 && k % reader.PatternValues == 0;

    // The workgroup of the cooperative_matrix2 float16 lane at steps of `depth` values of k: of the workgroup-scope shapes of
    // float16 operands and float32 sums the device reports, one whose granularities tile 64 x 64 outputs in steps of `depth`
    // within the device's workgroup limits, the most invocations; null where none.
    private int? Coop2HalfThreads(VulkanFeatureSet device, int depth)
    {
        int? best = null;
        foreach (var f in device.FlexibleShapes)
        {
            int threads = (int)f.WorkgroupInvocations;
            if (f.AType == ComponentFloat16 && f.BType == ComponentFloat16 && f.CType == ComponentFloat32 && f.ResultType == ComponentFloat32 && f.Scope == ScopeWorkgroup
                && threads > 0 && threads <= device.Coop2Limits.MaxWorkgroup && threads <= Limits.MaxInvocations && threads <= Limits.MaxSizeX
                && f.MGranularity > 0 && VulkanKernels.Coop2Edge % f.MGranularity == 0 && f.NGranularity > 0 && VulkanKernels.Coop2Edge % f.NGranularity == 0
                && f.KGranularity > 0 && depth % f.KGranularity == 0 && VulkanKernels.Coop2Edge <= device.Coop2Limits.MaxDimension
                && (best is not { } b || threads > b))
            {
                best = threads;
            }
        }

        return best;
    }

    // A product by the cooperative_matrix2 float16 lane (64 rows of x by 64 of W a workgroup): x's float16 terms (`given`, made
    // for a group of products of x, or made here for this product and released after it), then the kernel over them: over
    // the whole of k, or over `splits` runs of its pattern blocks (KSplit), each run's sums into a plane of a storage of the
    // call, the planes then added into y in their order (one split where the planes would not fit a binding or the device's
    // workgroups). False where its kernel is not made here, its grid passes the device's workgroup counts or a row's bytes
    // pass 32-bit offsets.
    private bool RunOnHalves(VulkanKernel? kernel, PromptKernels kernels, Storage x, Storage weight, Storage y, int m, int n, int k, int splits, MadeTerms? given)
    {
        if (kernels is not { Reader: { } reader, HalfForm: { } form })
        {
            return false;
        }

        int blocks = k / reader.PatternValues, span = (blocks + splits - 1) / splits, planes = (blocks + span - 1) / span;
        long planeValues = (long)m * n;
        if (planes > 1 && (planes * planeValues > int.MaxValue || BlockBytes((int)Math.Min(int.MaxValue, planes * planeValues)) > MaxStorageBytes
            || planes > Limits.MaxGroupsZ))
        {
            (span, planes) = (blocks, 1);
        }

        int rows = VulkanKernels.Coop2Edge, columns = VulkanKernels.Coop2Edge, rowWords = VulkanKernels.XTermRowWords(k);
        long groupsX = (n + (long)columns - 1) / columns, groupsY = (m + (long)rows - 1) / rows;
        long rowBytes = (long)k / reader.Description.UnitValues * reader.Description.UnitBytes;
        if (kernel is null || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY || rowBytes * n > uint.MaxValue || rowBytes * n > weight.Length * 4L
            || x.Length < (long)m * k || y.Length < (long)m * n || (given ?? MakeTerms(kernels, form, x, m, k)) is not { Scales: { } scales } made)
        {
            return false;
        }

        var part = planes > 1 ? PartialSums(planes * planeValues) : null;
        try
        {
            Span<byte> bytes = stackalloc byte[24];
            var push = new Push(bytes).I(m).I(n).I(k).U((uint)rowBytes).I(rowWords).I(span).Bytes;
            DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, (uint)planes, [made.Terms, scales, weight, part ?? y], push);
            if (part is not null)
            {
                SumPlanes(part, y, (int)planeValues, planes);
            }

            return true;
        }
        finally
        {
            part?.Release();                                                  // reused in queue order
            if (given is null)
            {
                made.Release();                                               // made for this product alone
            }
        }
    }

    /// <summary>
    /// Tests: the prompt ways of the shape that are the cooperative_matrix2 float16 lane (their places among
    /// StoredProductWay's ways, in order), each with its splits of k; none where not offered.
    /// </summary>
    internal (int Way, int Splits)[] Coop2HalfWaysForTests(TypeDescription description, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = PromptOf(description) is { Any: true } kernels ? AddPrompt(kernels, k, candidates) : 0;
        var ways = new List<(int, int)>();
        for (int way = 0; way < count; way++)
        {
            if (LaneOf(candidates[way]) is Coop2HalfLane or Coop2HalfPipedLane)
            {
                ways.Add((way, SplitsOf(candidates[way])));
            }
        }

        return [.. ways];
    }

    /// <summary>
    /// Tests: the prompt ways of the shape that are cooperative_matrix2 int8 or float16 lanes, staged ahead or not (their
    /// places among StoredProductWay's ways, in order), each with its form (1: the int8 lane over one tile of x's rows, 2:
    /// over two, 3: the float16 lane), whether it is staged ahead, whether by 16-byte loads, and its splits of k; none
    /// where not offered.
    /// </summary>
    internal string? Coop2WideNameForTests(TypeDescription description) => PromptOf(description)?.Coop2Wide?.Name;

    /// <summary>Tests: the lanes a prompt product of depth <paramref name="k"/> is offered (AddPrompt's, withdrawn ones among them).</summary>
    internal int[] PromptLanesForTests(TypeDescription description, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        return PromptOf(description) is { Any: true } kernels ? candidates[..AddPrompt(kernels, k, candidates)].ToArray() : [];
    }

    // Tests: the key of a prompt product of the shape (every lane offered counted), or null where fewer than two are.
    private VulkanTuneKey? PromptKeyForTests(TypeDescription description, int m, int n, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = PromptOf(description) is { Any: true } kernels ? AddPrompt(kernels, k, candidates) : 0;
        return count > 1 ? PromptKey(description, m, n, k, count) : null;
    }

    /// <summary>Tests: the measured choice of a prompt product of the shape (its lane and splits), or null where none is known.</summary>
    internal int? PromptChoiceForTests(TypeDescription description, int m, int n, int k) =>
        PromptKeyForTests(description, m, n, k) is { } key && TryTuned(key, out int choice) ? choice : null;

    /// <summary>Tests: stores <paramref name="choice"/> as the measured choice of a prompt product of the shape; false where fewer than two lanes are offered.</summary>
    internal bool StorePromptChoiceForTests(TypeDescription description, int m, int n, int k, int choice)
    {
        if (PromptKeyForTests(description, m, n, k) is not { } key)
        {
            return false;
        }

        SetTunedForTests(key, choice);
        return true;
    }

    /// <summary>Tests: the wide lane's number (its choices' low byte), <see cref="Coop2WideLane"/>.</summary>
    internal const int Coop2WideLaneForTests = Coop2WideLane;

    internal (int Way, int Form, bool Piped, bool Quads, bool Cover, bool Wide, int Splits)[] Coop2LanesForTests(TypeDescription description, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = PromptOf(description) is { Any: true } kernels ? AddPrompt(kernels, k, candidates) : 0;
        var ways = new List<(int, int, bool, bool, bool, bool, int)>();
        for (int way = 0; way < count; way++)
        {
            int lane = LaneOf(candidates[way]);
            int form = lane switch
            {
                Coop2Lane or Coop2PipedLane or Coop2QuadsLane or Coop2CoverLane => 1,
                Coop2TallLane or Coop2PipedTallLane or Coop2QuadsTallLane or Coop2CoverTallLane or Coop2WideLane => 2,
                Coop2HalfLane or Coop2HalfPipedLane => 3,
                _ => 0,
            };

            if (form > 0)
            {
                ways.Add((way, form, lane is Coop2PipedLane or Coop2PipedTallLane or Coop2HalfPipedLane or Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane
                    or Coop2CoverTallLane or Coop2WideLane, lane is Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane or Coop2CoverTallLane or Coop2WideLane,
                    lane is Coop2CoverLane or Coop2CoverTallLane, lane == Coop2WideLane, SplitsOf(candidates[way])));
            }
        }

        return [.. ways];
    }

    // A product over x's int8 digits (the integer-dot tile, the int8-matrix lane: `rows` of x by `columns` of W a
    // workgroup): x written in XDigitFormat (the digits the type's gate asks for, the chunk sums where the description has
    // minimums: `given`, made for a group of products of x, or made here for this product and released after it), then
    // the kernel over them: over the whole of k, or
    // over `splits` runs of its pattern blocks (the grid's z, KSplit), each run's sums into a plane of a storage of the
    // call, the planes then added into y in their order (one split where the planes would not fit a binding or the
    // device's workgroups). False where its kernel is not made here, its grid passes the device's workgroup counts or a
    // row's bytes pass 32-bit offsets.
    private bool RunOnDigits(VulkanKernel? kernel, int rows, int columns, VulkanReader reader, Storage x, Storage weight, Storage y, int m, int n, int k,
        int splits = 1, MadeDigits? given = null)
    {
        int blocks = k / reader.PatternValues, span = (blocks + splits - 1) / splits, planes = (blocks + span - 1) / span;
        long planeValues = (long)m * n;
        if (planes > 1 && (planes * planeValues > int.MaxValue || BlockBytes((int)Math.Min(int.MaxValue, planes * planeValues)) > MaxStorageBytes
            || planes > Limits.MaxGroupsZ))
        {
            (span, planes) = (blocks, 1);
        }

        long groupsX = (n + (long)columns - 1) / columns, groupsY = (m + (long)rows - 1) / rows;
        long rowBytes = (long)k / reader.Description.UnitValues * reader.Description.UnitBytes;
        var format = PromptDigitFormat(reader);
        if (kernel is null || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY || rowBytes * n > uint.MaxValue || rowBytes * n > weight.Length * 4L
            || x.Length < (long)m * k || y.Length < (long)m * n || format.DigitWords(m, k) > int.MaxValue)
        {
            return false;
        }

        if (DigitsFor(x, m, k, format, given, out var own) is not { } rounded)
        {
            return false;
        }

        var (digits, scales, sums) = rounded;
        var part = planes > 1 ? PartialSums(planes * planeValues) : null;
        try
        {
            Span<byte> bytes = stackalloc byte[20];
            var push = new Push(bytes).I(m).I(n).I(k).U((uint)rowBytes).I(span).Bytes;
            var target = part ?? y;
            if (sums is null)
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, (uint)planes, [digits, scales, weight, target], push);
            }
            else
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, (uint)planes, [digits, scales, sums, weight, target], push);
            }

            if (part is not null)
            {
                SumPlanes(part, y, (int)planeValues, planes);
            }

            return true;
        }
        finally
        {
            part?.Release();                                                  // reused in queue order
            own?.Release();                                                   // made for this product alone
        }
    }

    // The fixed-order sum of a split product's planes: y [count] = part [0, count] + part [1, count] + ... (`planes` of
    // them, in their order, each sum rounded as it is made: no contraction), an invocation an output over the grid in strides.
    private static VulkanKernel? s_sumPlanes;

    private void SumPlanes(Storage part, Storage y, int count, int planes)
    {
        const int Threads = 64;
        if (Volatile.Read(ref s_sumPlanes) is not { } kernel)
        {
            var k = new KernelBuilder("sum_planes", Threads);
            var (from, into) = (k.Buffer("part"), k.Buffer("y"));
            var (values, planeCount) = (k.PushInt("count"), k.PushInt("planes"));
            k.For(k.GlobalX, values, i =>
            {
                var total = k.Local(from[i]);
                k.For(k.Int(1), planeCount, 1, p => total.V = k.AddRounded(total.V, from[p * values + i]));
                into[i] = total.V;
            }, k.GridStrideX);
            var built = k.Build();
            var made = new VulkanKernel(built) { DefaultSubgroupSize = true };
            kernel = Interlocked.CompareExchange(ref s_sumPlanes, made, null) ?? made;
        }

        Span<byte> b = stackalloc byte[8];
        Dispatch(kernel, (uint)Math.Clamp((count + Threads - 1L) / Threads, 1, Limits.MaxGroupsX), 1, 1, [part, y], new Push(b).I(count).I(planes).Bytes);
    }

    // A choice's name, for the proof and the route listing: its lane's, and its splits of k.
    private static string PromptName(int choice, PromptKernels kernels)
    {
        int lane = LaneOf(choice), splits = SplitsOf(choice);
        return splits > 1
            ? PromptLaneName(lane, kernels) + string.Create(CultureInfo.InvariantCulture, $"; k in {splits} splits, their sums added in order")
            : PromptLaneName(lane, kernels);
    }

    // A lane's name.
    private static string PromptLaneName(int lane, PromptKernels kernels)
    {
        if (lane == PromptRowsLane)
        {
            return "described lane, rows lane in passes of 8 rows (x as it is, the stored values decoded in registers; the formula's group)";
        }

        if ((lane == PromptTermLane || StagedTileOf(lane) >= 0) && kernels.TermForm is { } form)
        {
            string kind = form.Half ? "float16" : "bfloat16";
            string staged = StagedTileOf(lane) is >= 0 and var tile
                ? string.Create(CultureInfo.InvariantCulture, $"; x's terms made once, each step staged ahead, {VulkanKernels.TermsStagedTiles[tile].Rows} x {VulkanKernels.TermsStagedTiles[tile].Columns} tiles, steps of {VulkanKernels.TermsStagedTiles[tile].Depth}")
                : "";
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, {kind} matrices (W as stored, x as {form.XTerms} {kind} terms{(form.Half ? " in its row's power-of-two scale" : "")}; block sums{staged})");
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

        if (lane is Coop2Lane or Coop2TallLane or Coop2PipedLane or Coop2PipedTallLane or Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane or Coop2CoverTallLane
            or Coop2WideLane && kernels.Coop2Spec is { } coop2)
        {
            int digits = kernels.Reader?.Narrow?.Digits ?? 0;
            string staged = lane is Coop2PipedLane or Coop2PipedTallLane ? "; each step staged ahead"
                : lane is Coop2QuadsLane or Coop2QuadsTallLane ? "; each step staged ahead by 16-byte loads"
                : lane is Coop2CoverLane or Coop2CoverTallLane ? "; each step staged ahead by 16-byte loads, W's blocks by the 16-byte words that cover them"
                : lane == Coop2WideLane ? "; each step staged ahead by 16-byte loads, two tiles of W's rows, x in one stage" : "";
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, cooperative_matrix2 int8 matrices (W's codes as int8s in registers by a per-element read, x as {digits} int8 digit{(digits == 1 ? "" : "s")} a block of 32; int32 sums a chunk, its factors after in registers; {(lane is Coop2TallLane or Coop2PipedTallLane or Coop2QuadsTallLane or Coop2CoverTallLane or Coop2WideLane ? 2 : 1) * VulkanKernels.Coop2Edge} x {(lane == Coop2WideLane ? 2 : 1) * VulkanKernels.Coop2Edge}, workgroups of {coop2.Threads}{staged})");
        }

        if (lane is Coop2HalfLane or Coop2HalfPipedLane && kernels is { Coop2HalfSpec: { } halfSpec, Reader.Half: { } half })
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"described lane, cooperative_matrix2 float16 matrices (W's codes as int8s in float16 in registers by a per-element read; x as {half.XTerms} float16 term{(half.XTerms == 1 ? "" : "s")} in its row's power-of-two scale; block sums of a pattern block, its factors after in registers; {VulkanKernels.Coop2Edge} x {VulkanKernels.Coop2Edge}, steps of {half.Depth}, workgroups of {halfSpec.Threads}{(lane == Coop2HalfPipedLane ? "; each step staged ahead" : "")})");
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

    // How a choice takes x (its lane's way: the splits of k do not change it).
    private static XRounding PromptRounding(int choice, PromptKernels kernels) => PromptLaneRounding(LaneOf(choice), kernels);

    private static XRounding PromptLaneRounding(int lane, PromptKernels kernels) =>
        lane is Coop2HalfLane or Coop2HalfPipedLane && kernels.HalfForm is { } halfForm ? halfForm.Rounding
        : (lane is PromptTermLane or Coop2TermLane || StagedTileOf(lane) >= 0) && kernels.TermForm is { } form ? form.Rounding
        : (lane is S8Lane or Coop2Lane or Coop2TallLane or Coop2PipedLane or Coop2PipedTallLane or Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane
           or Coop2CoverTallLane or Coop2WideLane || (uint)(lane - DotTileLane) < (uint)VulkanKernels.DotTileRows.Length)
          && kernels.Reader?.Narrow is { } narrow ? new XRounding(XForm.Int8Blocks, narrow.Digits)
        : XRounding.Exact;

    // The prompt lanes that take the shape (its measured choice's candidates), for a proof to run each.
    private int PromptWays(TypeDescription description, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        return PromptOf(description) is { Any: true } kernels ? AddPrompt(kernels, k, candidates) : 0;
    }

    /// <summary>
    /// Tests: what prompt way <paramref name="way"/> of the shape is (StoredProductWay's), from its lane: whether it runs on
    /// the device's matrix units (the term lanes, staged or not, the int8 matrices' and the cooperative_matrix2 lanes),
    /// whether it is a staged term lane, whether a cooperative_matrix2 lane; null where the shape has no such way.
    /// </summary>
    internal (bool Matrices, bool Staged, bool Coop2)? PromptWayFormForTests(int way, TypeDescription description, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        Span<int> candidates = stackalloc int[PromptLanesMost];
        if (PromptOf(description) is not { Any: true } kernels || way < 0 || way >= AddPrompt(kernels, k, candidates))
        {
            return null;
        }

        int lane = LaneOf(candidates[way]);
        bool staged = StagedTileOf(lane) >= 0, coop2 = lane is Coop2TermLane or Coop2Lane or Coop2TallLane or Coop2HalfLane or Coop2PipedLane or Coop2PipedTallLane or Coop2HalfPipedLane
            or Coop2QuadsLane or Coop2QuadsTallLane or Coop2CoverLane or Coop2CoverTallLane or Coop2WideLane;
        return (lane is PromptTermLane or S8Lane || staged || coop2, staged, coop2);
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

        int offeredCount = AddPrompt(kernels, k, candidates, out ulong offered);
        int count = LeaveWithdrawn(kernels, candidates[..offeredCount], ref offered);
        if (count == 0)
        {
            return null;
        }

        if (way >= 0)
        {
            return way < count ? PromptRounding(candidates[way], kernels) : null;
        }

        int lane = count > 1 && TryTuned(PromptKey(description, m, n, k, offeredCount), out int tuned) && PromptOffered(offered, tuned) ? tuned : candidates[0];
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
