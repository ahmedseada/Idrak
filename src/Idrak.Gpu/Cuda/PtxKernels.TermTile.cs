// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The term tile (prompts of a plain float weight, the plans the float tile reads: DescribedTileReads): y [m, n] = x [m, k] ·
// Wᵀ on the 16-bit tensor cores, every operand carried in terms of the mma's kind in registers, exactly where the 1e-6
// floor asks for it. The kind is the one the stored values fit exactly (TermForm): float16 for float16 codes, else
// bfloat16 (bfloat16 codes as they are; a float32 code split exactly into its three bfloat16 terms, 8 + 8 + 8 bits of its
// 24: hi = the value rounded, mid = the rest rounded, lo = the rest, as the attention's float32-cache prompt lane splits its
// operands). x is staged as float32 as it is and split in registers into the terms of the kind the type's gate asks for
// (ProductPrecision.Terms: float16 2, bfloat16 3), float16's each block of 32 values of a row brought into float16's range
// by a power of two (exact) undone on the block's sums. Nothing of a weight is written anywhere wider than stored: W's
// stage holds its bytes as stored, its terms live in registers only. The term products kept are those of x's terms' own
// levels (W term i by x term j where i + j < x's terms: the dropped ones at most 2^-24 of the largest for bfloat16), each
// block's products (32 values where W's term is its stored value, else 16) into a fresh float32 accumulator (smallest
// first), then added to the output's float32 sum: chaining the tensor cores' sums over all of k is off by 4.7e-6 to
// 1.4e-5 on real shapes, block sums pass the floor (K2: 1.8-3.2e-7).
internal static partial class PtxKernels
{
    /// <summary>
    /// A tile shape of the term product: warps along W's rows and along x's, each warp's 8-row tiles of W (the mma's B, an
    /// even count: two a ldmatrix) and 16-row tiles of x (its A), and the stages of 32 values of k in flight.
    /// </summary>
    internal readonly record struct TermTile(int WarpsW, int WarpsX, int TilesW, int TilesX, int Stages)
    {
        /// <summary>The block's threads.</summary>
        public int Threads => 32 * WarpsW * WarpsX;

        /// <summary>The weight rows a block computes.</summary>
        public int RowsW => 8 * TilesW * WarpsW;

        /// <summary>The rows of x a block computes.</summary>
        public int RowsX => 16 * TilesX * WarpsX;
    }

    /// <summary>
    /// The tile shapes the term product is compiled in, each a measured candidate by its k splits and stream-k: 128 weight
    /// rows by 128 rows of x a block of 8 warps (2 stages), 64 by 128 and 64 by 64 a block of 4 (3 stages). A shape whose
    /// shared memory passes what a block may take here is not compiled.
    /// </summary>
    internal static readonly TermTile[] TermTiles = [new(1, 8, 8, 1, 3), new(1, 4, 8, 1, 3), new(2, 2, 4, 2, 3), new(1, 4, 8, 2, 3)];

    /// <summary>The values of k a stage of the term product takes (a row's float32 x: 8 copies of 16 bytes).</summary>
    internal const int TermStageValues = 32;

    // A staged row of float32 values (x's, a float32 W's): its 32 values, no padding; row r's 16-byte chunk c at chunk
    // c ^ 2 (r & 3), so a half warp's 8-byte reads of rows g = 0 .. 3 at values 2t (+ 8, + 16, + 24) fall in distinct banks.
    private const int TermXRow = TermStageValues * 4;

    // A staged row of W: its 32 values' bytes as stored (16-bit: 80 bytes, an odd count of 16: ldmatrix's eight rows in
    // distinct banks; float32: as x's, swizzled).
    private static int TermWRow(int codeBytes) => codeBytes == 4 ? TermXRow : TermStageValues * codeBytes + 16;

    /// <summary>
    /// How the term product takes a plan (null where it has none: a plan the float tile does not read, or no count of x's
    /// terms within <see cref="ProductPrecision.MostTerms"/> passes the type's gate): the mma's kind (float16 for float16
    /// codes, else bfloat16), W's terms (a 16-bit code as it is: 1; a float32 code split exactly into bfloat16's 8-bit
    /// significands: 3) and x's (the fewest of the kind that pass the gate).
    /// </summary>
    internal static (bool Half, int WTerms, int XTerms)? TermForm(DescribedPlan p)
    {
        if (!DescribedTileReads(p))
        {
            return null;
        }

        bool half = p.CodeRead == DescribedPlan.Read.Half;
        int wTerms = p.CodeRead == DescribedPlan.Read.Float32 ? (p.Description.Code.Mantissa + 1 + 7) / 8 : 1;
        int xTerms = ProductPrecision.Terms(p.Description, half ? XForm.Float16 : XForm.BFloat16);
        return xTerms == 0 ? null : (half, wTerms, xTerms);
    }

    /// <summary>Dynamic shared memory of the term product in tile shape <paramref name="shape"/>: its stages of x and W.</summary>
    internal static int TermShared(DescribedPlan p, int shape) =>
        TermTiles[shape].Stages * (TermTiles[shape].RowsX * TermXRow + TermTiles[shape].RowsW * TermWRow(p.Description.Bytes));

    internal static string TermModuleName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_terms");

    /// <summary>The term product's kernel in tile shape <paramref name="shape"/>, stream-k or split over the grid's z.</summary>
    internal static string TermName(DescribedPlan p, int shape, bool streamed) =>
        string.Create(CultureInfo.InvariantCulture,
            $"described_{p.Code}_terms{TermTiles[shape].RowsW}x{TermTiles[shape].RowsX}w{TermTiles[shape].WarpsW}x{TermTiles[shape].WarpsX}s{TermTiles[shape].Stages}{(streamed ? "_sk" : "")}");

    /// <summary>
    /// The term product's module of <paramref name="p"/> (<see cref="TermForm"/>): each tile shape whose shared memory fits
    /// <paramref name="sharedLimit"/>, split over the grid's z and stream-k ([2 · shape + streamed]); W's 16-bit fragments by
    /// ldmatrix where <paramref name="features"/> has it (else 32-bit loads), its copies cp.async where it has them. Empty
    /// where the device has not the kind's mma.
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) TermModule(PtxHeader header, DescribedPlan p, CudaFeatures features, int sharedLimit)
    {
        if (TermForm(p) is not { } form || (features & (form.Half ? CudaFeatures.MmaHalf : CudaFeatures.MmaBFloat16)) == 0)
        {
            return ([], "");
        }

        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            bool matrix = (features & CudaFeatures.LoadMatrix) != 0;
            var sb = new StringBuilder(string.Create(CultureInfo.InvariantCulture,
                $".version {header.Version("7.0")}\n.target {header.Target(TensorCoreTarget)}\n.address_size 64\n\n.extern .shared .align 16 .b8 terms_smem[];\n\n"));
            var kernels = new List<DescribedKernel>();
            for (int shape = 0; shape < TermTiles.Length; shape++)
            {
                if (TermShared(p, shape) > sharedLimit)
                {
                    continue;
                }

                foreach (bool streamed in (ReadOnlySpan<bool>)[false, true])
                {
                    int start = sb.Length;
                    TermKernel(sb, p, form, shape, streamed, matrix);
                    kernels.Add(Declared(sb, start, TermName(p, shape, streamed), DescribedRole.Terms, 2 * shape + (streamed ? 1 : 0), TermShared(p, shape)));
                }
            }

            return ([.. kernels], sb.ToString());
        }
        finally
        {
            t_asyncCopy = before;
        }
    }

    // The term product in tile shape `shape`: y [m, n] = x [m, k] · Wᵀ, x float32 [m, k] as it is, W n rows of k values as
    // stored (k a multiple of 8: every row 16-byte aligned). A block computes RowsW weight rows by RowsX rows of x, warp
    // (ww, wx) TilesW tiles of 8 weight rows (the mma's B: lane (g, t) holds row g's values 2t, 2t + 1 and 2t + 8, 2t + 9 of
    // a step of 16) by TilesX tiles of 16 rows of x (its A: rows g and g + 8 at the same values), mma.sync m16n8k16 into
    // float32. k in stages of 32 values (Stages in flight, cp.async where the device has it), zeros past k, m and n. Each
    // block of a stage (both its steps of 16 values where W's term is its stored value, else each step): W's fragments
    // (16-bit: by ldmatrix, as stored; float32: its pairs split into 3 bfloat16 terms in registers), then each x tile's
    // fragments split into x's terms (float16: each row's block scaled by the power of two that brings its largest
    // magnitude into [2^14, 2^15), the proof's row form's arithmetic), and for each W tile the kept term products into a
    // fresh accumulator added to the sums (float16: times the block's 1 / scale, exact). Split
    // over the grid's z (p_per stages a split, its sums into plane z of p_y) or, `streamed`, stream-k: the grid's blocks
    // take the (tile, stage) steps in order, a tile split between blocks has each block's sums in plane j of p_parts and the
    // last block to end adds the planes in order (p_counts, zero before and after), as the narrow product's stream-k does.
    private static void TermKernel(StringBuilder sb, DescribedPlan p, (bool Half, int WTerms, int XTerms) form, int shape, bool streamed, bool matrix)
    {
        var tile = TermTiles[shape];
        var (half, wTerms, xTerms) = form;
        int codeBytes = p.Description.Bytes, threads = tile.Threads, rowsW = tile.RowsW, rowsX = tile.RowsX, stages = tile.Stages;
        int wRow = TermWRow(codeBytes), xStage = rowsX * TermXRow, stageBytes = xStage + rowsW * wRow;
        int wChunks = TermStageValues * codeBytes / 16, chunkValues = 16 / codeBytes;
        string kind = half ? "f16" : "bf16";
        bool ldm = matrix && codeBytes == 2;
        var e = new DescribedEmit();

        // The term products kept, smallest first: (W term, x term) with i + j < x's terms.
        var products = new List<(int W, int X)>();
        for (int level = xTerms - 1; level >= 0; level--)
        {
            for (int term = Math.Min(level, wTerms - 1); term >= 0; term--)
            {
                products.Add((term, level - term));
            }
        }

        var (pointers, values) = DescribedParameters(e, ["p_x", "p_w", "p_y", "p_parts", "p_counts"], ["p_m", "p_n", "p_k", "p_per"]);
        var (x, w, y, parts0, counts) = (pointers[0], pointers[1], pointers[2], pointers[3], pointers[4]);
        var (m, n, k, per) = (values[0], values[1], values[2], values[3]);
        string tid = e.B(), lane = e.B(), warp = e.B(), g = e.B(), t = e.B(), ww = e.B(), wx = e.B(), n0 = e.B(), m0 = e.B(), z = e.B(), smem = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"shr.u32 {g}, {lane}, 2;");
        e.L($"and.b32 {t}, {lane}, 3;");
        e.L($"rem.u32 {ww}, {warp}, {tile.WarpsW};");
        e.L($"div.u32 {wx}, {warp}, {tile.WarpsW};");
        e.L($"mov.u32 {smem}, terms_smem;");
        string all = e.B(), sp0 = e.B(), sp1 = e.B(), lastRow = e.B(), lastX = e.B();
        e.L($"add.u32 {all}, {k}, {TermStageValues - 1};");
        e.L($"shr.u32 {all}, {all}, 5;");
        e.L($"sub.u32 {lastRow}, {n}, 1;");
        e.L($"sub.u32 {lastX}, {m}, 1;");

        // The lane's places in a stage: its x rows' (16 · TilesX · wx + g) values 2t of the stage's four groups of 8 (the
        // two steps' values 2t and 8 + 2t: [2h + q]), swizzled (TermXRow); its W rows' (for ldmatrix: lane l gives row 8 ·
        // (q >> 1) + (l & 7) of a pair of W tiles at byte 16 · (q & 1), q = l >> 3; else row g at 2t, a float32 W's as x's).
        string swizzle = e.B(), xRowAt = e.B(), bLane = e.B(), tmp = e.B();
        e.L($"and.b32 {swizzle}, {g}, 3;");
        e.L($"shl.b32 {swizzle}, {swizzle}, 2;");
        e.L($"mul.lo.u32 {xRowAt}, {wx}, {16 * tile.TilesX};");
        e.L($"add.u32 {xRowAt}, {xRowAt}, {g};");
        e.L($"mul.lo.u32 {xRowAt}, {xRowAt}, {TermXRow};");
        e.L($"mad.lo.u32 {xRowAt}, {t}, 8, {xRowAt};");
        string[] SwizzledLanes(string rowAt)
        {
            var lanes = new string[4];
            for (int part = 0; part < 4; part++)
            {
                lanes[part] = e.B();
                e.L($"xor.b32 {lanes[part]}, {swizzle}, {4 * part};");
                e.L($"mad.lo.u32 {lanes[part]}, {lanes[part]}, 8, {rowAt};");
            }

            return lanes;
        }

        var xLanes = SwizzledLanes(xRowAt);
        string[]? wLanes = null;
        e.L($"mul.lo.u32 {bLane}, {ww}, {8 * tile.TilesW};");
        if (ldm)
        {
            string q = e.B();
            e.L($"shr.u32 {q}, {lane}, 3;");
            e.L($"shr.u32 {tmp}, {q}, 1;");
            e.L($"mad.lo.u32 {bLane}, {tmp}, 8, {bLane};");
            e.L($"and.b32 {tmp}, {lane}, 7;");
            e.L($"add.u32 {bLane}, {bLane}, {tmp};");
            e.L($"mul.lo.u32 {bLane}, {bLane}, {wRow};");
            e.L($"and.b32 {tmp}, {q}, 1;");
            e.L($"mad.lo.u32 {bLane}, {tmp}, 16, {bLane};");
        }
        else
        {
            e.L($"add.u32 {bLane}, {bLane}, {g};");
            e.L($"mul.lo.u32 {bLane}, {bLane}, {wRow};");
            e.L($"mad.lo.u32 {bLane}, {t}, {(codeBytes == 4 ? 8 : 4)}, {bLane};");
            if (codeBytes == 4)
            {
                string wRowAt = e.B();
                e.L($"mul.lo.u32 {wRowAt}, {ww}, {8 * tile.TilesW};");
                e.L($"add.u32 {wRowAt}, {wRowAt}, {g};");
                e.L($"mul.lo.u32 {wRowAt}, {wRowAt}, {wRow};");
                e.L($"add.u32 {wRowAt}, {wRowAt}, {xStage};");
                e.L($"mad.lo.u32 {wRowAt}, {t}, 8, {wRowAt};");
                wLanes = SwizzledLanes(wRowAt);
            }
        }

        // Four zeros: the first product's accumulator of every step.
        string[] zero = [e.F(), e.F(), e.F(), e.F()];
        foreach (string r in zero)
        {
            e.L($"mov.f32 {r}, 0f00000000;");
        }

        string? tileIndex = null, unitLoop = null, unitsDone = null, it = null, itEnd = null, total = null, blocksG = null, blockB = null, tilesN = null;
        if (streamed)
        {
            // Stream-k: the steps total = tiles · all (tiles of RowsW weight rows by RowsX rows of x, the weight rows' tiles
            // first), block b of G its run [total · b / G, total · (b + 1) / G); each unit of the run a tile's stages.
            string tilesM = e.B(), wideAll = e.W(), wideB = e.W(), wideG = e.W();
            (tilesN, total, blocksG, blockB, it, itEnd, tileIndex) = (e.B(), e.W(), e.B(), e.B(), e.W(), e.W(), e.B());
            e.L($"add.u32 {tilesN}, {n}, {rowsW - 1};");
            e.L($"div.u32 {tilesN}, {tilesN}, {rowsW};");
            e.L($"add.u32 {tilesM}, {m}, {rowsX - 1};");
            e.L($"div.u32 {tilesM}, {tilesM}, {rowsX};");
            e.L($"mul.wide.u32 {total}, {tilesN}, {tilesM};");
            e.L($"cvt.u64.u32 {wideAll}, {all};");
            e.L($"mul.lo.u64 {total}, {total}, {wideAll};");
            e.L($"mov.u32 {blockB}, %ctaid.x;");
            e.L($"mov.u32 {blocksG}, %nctaid.x;");
            e.L($"cvt.u64.u32 {wideB}, {blockB};");
            e.L($"cvt.u64.u32 {wideG}, {blocksG};");
            e.L($"mul.lo.u64 {it}, {total}, {wideB};");
            e.L($"div.u64 {it}, {it}, {wideG};");
            e.L($"add.u64 {itEnd}, {wideB}, 1;");
            e.L($"mul.lo.u64 {itEnd}, {itEnd}, {total};");
            e.L($"div.u64 {itEnd}, {itEnd}, {wideG};");
            (unitLoop, unitsDone) = (e.Label("UNIT"), e.Label("UNITS_DONE"));
            e.Mark(unitLoop);
            string over = e.P(), wideTile = e.W(), first = e.W(), left = e.W(), wideSp1 = e.W(), wideSp0 = e.W(), tm = e.B(), tn = e.B();
            e.L($"setp.ge.u64 {over}, {it}, {itEnd};");
            e.L($"@{over} bra {unitsDone};");
            e.L($"div.u64 {wideTile}, {it}, {wideAll};");
            e.L($"mul.lo.u64 {first}, {wideTile}, {wideAll};");
            e.L($"sub.u64 {wideSp0}, {it}, {first};");
            e.L($"sub.u64 {left}, {itEnd}, {it};");
            e.L($"add.u64 {wideSp1}, {wideSp0}, {left};");
            e.L($"min.u64 {wideSp1}, {wideSp1}, {wideAll};");
            e.L($"cvt.u32.u64 {sp0}, {wideSp0};");
            e.L($"cvt.u32.u64 {sp1}, {wideSp1};");
            e.L($"add.u64 {it}, {first}, {wideSp1};");
            e.L($"cvt.u32.u64 {tileIndex}, {wideTile};");
            e.L($"rem.u32 {tn}, {tileIndex}, {tilesN};");
            e.L($"div.u32 {tm}, {tileIndex}, {tilesN};");
            e.L($"mul.lo.u32 {n0}, {tn}, {rowsW};");
            e.L($"mul.lo.u32 {m0}, {tm}, {rowsX};");
            e.L($"mov.u32 {z}, 0;");
        }
        else
        {
            e.L($"mov.u32 {n0}, %ctaid.x;");
            e.L($"mul.lo.u32 {n0}, {n0}, {rowsW};");
            e.L($"mov.u32 {m0}, %ctaid.y;");
            e.L($"mul.lo.u32 {m0}, {m0}, {rowsX};");
            e.L($"mov.u32 {z}, %ctaid.z;");
            e.L($"mul.lo.u32 {sp0}, {z}, {per};");
            e.L($"add.u32 {sp1}, {sp0}, {per};");
            e.L($"min.u32 {sp1}, {sp1}, {all};");
        }

        // The copies of a stage: x's rowsX rows of 8 chunks and W's rowsW rows of wChunks chunks of 16 bytes, copy index
        // tid + threads · j; each its row's first byte (rows clamped inside), whether the row is inside, its first value of
        // the stage and its place in a stage (`at0`: the stage's part it lies in).
        (string At, string Inside, string Value, string Dst)[] Copies(int rows, int chunks, string rowFirst, string count, string last, string matrixBase, int rowBytes, int stride, int at0)
        {
            var copies = new (string, string, string, string)[rows * chunks / threads];
            for (int j = 0; j < copies.Length; j++)
            {
                string index = e.B(), rr = e.B(), cc = e.B(), r = e.B(), inside = e.P(), at = e.W(), wide = e.W(), dst = e.B(), value = e.B();
                e.L($"add.u32 {index}, {tid}, {threads * j};");
                e.L($"div.u32 {rr}, {index}, {chunks};");
                e.L($"rem.u32 {cc}, {index}, {chunks};");
                e.L($"add.u32 {r}, {rowFirst}, {rr};");
                e.L($"setp.lt.u32 {inside}, {r}, {count};");
                e.L($"min.u32 {r}, {r}, {last};");
                e.L($"mul.wide.u32 {at}, {r}, {k};");
                e.L($"mul.lo.u32 {value}, {cc}, {16 / rowBytes};");
                e.L($"cvt.u64.u32 {wide}, {value};");
                e.L($"add.u64 {at}, {at}, {wide};");
                e.L($"mul.lo.u64 {at}, {at}, {rowBytes};");
                e.L($"add.u64 {at}, {at}, {matrixBase};");
                e.L($"mul.lo.u32 {dst}, {rr}, {stride};");
                if (rowBytes == 4)
                {
                    // A float32 row's chunk c at c ^ 2 (r & 3) (TermXRow).
                    string moved = e.B();
                    e.L($"and.b32 {moved}, {rr}, 3;");
                    e.L($"shl.b32 {moved}, {moved}, 1;");
                    e.L($"xor.b32 {cc}, {cc}, {moved};");
                }

                e.L($"mad.lo.u32 {dst}, {cc}, 16, {dst};");
                if (at0 != 0)
                {
                    e.L($"add.u32 {dst}, {dst}, {at0};");
                }

                copies[j] = (at, inside, value, dst);
            }

            return copies;
        }

        var xCopies = Copies(rowsX, 8, m0, m, lastX, x, 4, TermXRow, 0);
        var wCopies = Copies(rowsW, wChunks, n0, n, lastRow, w, codeBytes, wRow, xStage);

        // Stage `which`'s copies (k from which · 32) into the stage at byte `slot` of the stages.
        void Issue((string At, string Inside, string Value, string Dst)[] copies, int codeSize, string which, string slot)
        {
            string kAt = e.B(), kBytes = e.W(), base0 = e.B();
            e.L($"shl.b32 {kAt}, {which}, 5;");
            e.L($"mul.wide.u32 {kBytes}, {kAt}, {codeSize};");
            e.L($"add.u32 {base0}, {smem}, {slot};");
            foreach (var (at, inside, value, dst) in copies)
            {
                string src = e.W(), to = e.B(), first = e.B(), valid = e.P(), size = e.B();
                e.L($"add.u64 {src}, {at}, {kBytes};");
                e.L($"add.u32 {first}, {kAt}, {value};");
                e.L($"setp.lt.u32 {valid}, {first}, {k};");
                e.L($"and.pred {valid}, {valid}, {inside};");
                e.L($"selp.u32 {size}, 16, 0, {valid};");
                e.L($"add.u32 {to}, {base0}, {dst};");
                e.Copy(null, to, src, 16, size);
            }
        }

        // The sums: [x tile][W tile][4] (C's c0, c1 at x row g, weight rows 2t, 2t + 1; c2, c3 at x row g + 8).
        var acc = new string[tile.TilesX * tile.TilesW * 4];
        for (int c = 0; c < acc.Length; c++)
        {
            acc[c] = e.F();
            e.L($"mov.f32 {acc[c]}, 0f00000000;");
        }

        // The pipeline: the first Stages - 1 stages' weights (which no kernel writes) on their way before the wait for the
        // kernels before (x is theirs), then their x; each stage one group.
        string i = e.B(), readSlot = e.B(), issueSlot = e.B(), any = e.P();
        for (int st = 0; st < stages - 1; st++)
        {
            string j = e.B(), skip = e.Label("NO_W");
            e.L($"add.u32 {j}, {sp0}, {st};");
            e.L($"setp.ge.u32 {any}, {j}, {sp1};");
            e.L($"@{any} bra {skip};");
            Issue(wCopies, codeBytes, j, (st * stageBytes).ToString(CultureInfo.InvariantCulture));
            e.Mark(skip);
        }

        e.Wait();
        for (int st = 0; st < stages - 1; st++)
        {
            string j = e.B(), skip = e.Label("NO_X");
            e.L($"add.u32 {j}, {sp0}, {st};");
            e.L($"setp.ge.u32 {any}, {j}, {sp1};");
            e.L($"@{any} bra {skip};");
            Issue(xCopies, 4, j, (st * stageBytes).ToString(CultureInfo.InvariantCulture));
            e.Mark(skip);
            e.Commit();
        }

        string stageLoop = e.Label("STAGE"), stagesDone = e.Label("STAGES_DONE");
        e.L($"mov.u32 {i}, {sp0};");
        e.L($"mov.u32 {readSlot}, 0;");
        e.L($"mov.u32 {issueSlot}, {(stages - 1) * stageBytes};");
        e.Mark(stageLoop);
        e.L($"setp.ge.u32 {any}, {i}, {sp1};");
        e.L($"@{any} bra {stagesDone};");
        e.WaitGroup(stages - 2);
        e.L($"bar.sync 0;");
        {
            string j = e.B(), skip = e.Label("NO_NEXT"), wrap = e.P();
            e.L($"add.u32 {j}, {i}, {stages - 1};");
            e.L($"setp.ge.u32 {any}, {j}, {sp1};");
            e.L($"@{any} bra {skip};");
            Issue(wCopies, codeBytes, j, issueSlot);
            Issue(xCopies, 4, j, issueSlot);
            e.Mark(skip);
            e.Commit();
            e.L($"add.u32 {issueSlot}, {issueSlot}, {stageBytes};");
            e.L($"setp.ge.u32 {wrap}, {issueSlot}, {stages * stageBytes};");
            e.L($"@{wrap} mov.u32 {issueSlot}, 0;");
        }

        // The stage's places of the lane: x's (and a float32 W's) values of each group of 8 [2h + q], W's 16-bit fragments.
        string slotAt = e.B(), wBase = e.B();
        e.L($"add.u32 {slotAt}, {smem}, {readSlot};");
        e.L($"add.u32 {wBase}, {slotAt}, {xStage};");
        e.L($"add.u32 {wBase}, {wBase}, {bLane};");
        var xBase = new string[4];
        var wBases = new string[4];
        for (int part = 0; part < 4; part++)
        {
            xBase[part] = e.B();
            e.L($"add.u32 {xBase[part]}, {slotAt}, {xLanes[part]};");
            if (wLanes is not null)
            {
                wBases[part] = e.B();
                e.L($"add.u32 {wBases[part]}, {slotAt}, {wLanes[part]};");
            }
        }
        // The stage's steps of 16 values in groups sharing a fresh accumulator (and float16's scale): both steps where W's
        // term is its stored value (W's fragments of both held), else one at a time (a float32 code's terms: 3 a fragment).
        int steps = TermStageValues / 16, group = wTerms == 1 ? steps : 1;
        for (int h0 = 0; h0 < steps; h0 += group)
        {
            // W's fragments of the group's steps: [step][W tile][term][b0, b1].
            var b = new string[group, tile.TilesW, wTerms, 2];
            for (int hh = 0; hh < group; hh++)
            {
                int h = h0 + hh;
                for (int wt = 0; wt < tile.TilesW; wt++)
                {
                    if (ldm && wt % 2 == 0)
                    {
                        string[] r = [e.B(), e.B(), e.B(), e.B()];
                        e.L($"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{wBase}+{wt * 8 * wRow + 32 * h}];");
                        (b[hh, wt, 0, 0], b[hh, wt, 0, 1], b[hh, wt + 1, 0, 0], b[hh, wt + 1, 0, 1]) = (r[0], r[1], r[2], r[3]);
                    }
                    else if (codeBytes == 2 && !ldm)
                    {
                        (b[hh, wt, 0, 0], b[hh, wt, 0, 1]) = (e.B(), e.B());
                        e.L($"ld.shared.b32 {b[hh, wt, 0, 0]}, [{wBase}+{wt * 8 * wRow + 32 * h}];");
                        e.L($"ld.shared.b32 {b[hh, wt, 0, 1]}, [{wBase}+{wt * 8 * wRow + 32 * h + 16}];");
                    }
                    else if (codeBytes == 4)
                    {
                        string[] f = [e.F(), e.F(), e.F(), e.F()];
                        e.L($"ld.shared.v2.f32 {{{f[0]}, {f[1]}}}, [{wBases[2 * h]}+{wt * 8 * wRow}];");
                        e.L($"ld.shared.v2.f32 {{{f[2]}, {f[3]}}}, [{wBases[2 * h + 1]}+{wt * 8 * wRow}];");
                        for (int reg = 0; reg < 2; reg++)
                        {
                            var terms = TermSplit(e, f[2 * reg], f[2 * reg + 1], wTerms, half: false);
                            for (int term = 0; term < wTerms; term++)
                            {
                                b[hh, wt, term, reg] = terms[term];
                            }
                        }
                    }
                }
            }

            for (int jx = 0; jx < tile.TilesX; jx++)
            {
                // x's values of the tile's rows g (a0: 2t, 2t + 1; a2: 2t + 8, 2t + 9) and g + 8 (a1, a3), each step's.
                var f = new string[group, 8];
                for (int hh = 0; hh < group; hh++)
                {
                    for (int v = 0; v < 8; v++)
                    {
                        f[hh, v] = e.F();
                    }

                    int at = jx * 16 * TermXRow, h = h0 + hh;
                    e.L($"ld.shared.v2.f32 {{{f[hh, 0]}, {f[hh, 1]}}}, [{xBase[2 * h]}+{at}];");
                    e.L($"ld.shared.v2.f32 {{{f[hh, 2]}, {f[hh, 3]}}}, [{xBase[2 * h]}+{at + 8 * TermXRow}];");
                    e.L($"ld.shared.v2.f32 {{{f[hh, 4]}, {f[hh, 5]}}}, [{xBase[2 * h + 1]}+{at}];");
                    e.L($"ld.shared.v2.f32 {{{f[hh, 6]}, {f[hh, 7]}}}, [{xBase[2 * h + 1]}+{at + 8 * TermXRow}];");
                }

                string[]? inverse = null;
                if (half)
                {
                    // Each row's values of the group: its largest magnitude over the four lanes of the row, the power of two s
                    // bringing it into [2^14, 2^15) (1 for zeros, subnormals and non-finite numbers), the values times s.
                    inverse = new string[2];
                    for (int row = 0; row < 2; row++)
                    {
                        var mine = new List<string>();
                        for (int hh = 0; hh < group; hh++)
                        {
                            mine.AddRange([f[hh, row * 2], f[hh, row * 2 + 1], f[hh, row * 2 + 4], f[hh, row * 2 + 5]]);
                        }

                        string other = e.F(), bits = e.B(), field = e.B(), special = e.P(), top = e.P(), s = e.F();
                        var level = new List<string>();
                        foreach (string v in mine)
                        {
                            string a = e.F();
                            e.L($"abs.f32 {a}, {v};");
                            level.Add(a);
                        }

                        // The largest by a tree (its depth, not its count, on the way to the products).
                        while (level.Count > 1)
                        {
                            var next = new List<string>();
                            for (int v = 0; v + 1 < level.Count; v += 2)
                            {
                                string larger = e.F();
                                e.L($"max.f32 {larger}, {level[v]}, {level[v + 1]};");
                                next.Add(larger);
                            }

                            if (level.Count % 2 == 1)
                            {
                                next.Add(level[^1]);
                            }

                            level = next;
                        }

                        string most = level[0];
                        e.L($"shfl.sync.bfly.b32 {other}, {most}, 1, 31, -1;");
                        e.L($"max.f32 {most}, {most}, {other};");
                        e.L($"shfl.sync.bfly.b32 {other}, {most}, 2, 31, -1;");
                        e.L($"max.f32 {most}, {most}, {other};");
                        e.L($"mov.b32 {bits}, {most};");
                        e.L($"shr.u32 {bits}, {bits}, 23;");
                        e.L($"setp.eq.u32 {special}, {bits}, 0;");
                        e.L($"setp.eq.u32 {top}, {bits}, 255;");
                        e.L($"or.pred {special}, {special}, {top};");
                        e.L($"mov.u32 {field}, 268;");
                        e.L($"sub.u32 {field}, {field}, {bits};");
                        e.L($"min.u32 {field}, {field}, 254;");
                        e.L($"@{special} mov.u32 {field}, 127;");
                        e.L($"shl.b32 {field}, {field}, 23;");
                        e.L($"mov.b32 {s}, {field};");
                        inverse[row] = e.F();
                        e.L($"rcp.rn.f32 {inverse[row]}, {s};");
                        foreach (string v in mine)
                        {
                            e.L($"mul.rn.f32 {v}, {v}, {s};");
                        }
                    }
                }

                // x's terms: [step][term][a0 .. a3].
                var a2 = new string[group, xTerms, 4];
                for (int hh = 0; hh < group; hh++)
                {
                    for (int reg = 0; reg < 4; reg++)
                    {
                        var terms = TermSplit(e, f[hh, 2 * reg], f[hh, 2 * reg + 1], xTerms, half);
                        for (int term = 0; term < xTerms; term++)
                        {
                            a2[hh, term, reg] = terms[term];
                        }
                    }
                }

                for (int wt = 0; wt < tile.TilesW; wt++)
                {
                    string[] part = [e.F(), e.F(), e.F(), e.F()];
                    for (int hh = 0; hh < group; hh++)
                    {
                        for (int pi = 0; pi < products.Count; pi++)
                        {
                            var (iw, ix) = products[pi];
                            string c = hh == 0 && pi == 0 ? $"{{{zero[0]}, {zero[1]}, {zero[2]}, {zero[3]}}}" : $"{{{part[0]}, {part[1]}, {part[2]}, {part[3]}}}";
                            e.L($"mma.sync.aligned.m16n8k16.row.col.f32.{kind}.{kind}.f32 {{{part[0]}, {part[1]}, {part[2]}, {part[3]}}}, {{{a2[hh, ix, 0]}, {a2[hh, ix, 1]}, {a2[hh, ix, 2]}, {a2[hh, ix, 3]}}}, {{{b[hh, wt, iw, 0]}, {b[hh, wt, iw, 1]}}}, {c};");
                        }
                    }

                    for (int c = 0; c < 4; c++)
                    {
                        string sum = acc[(jx * tile.TilesW + wt) * 4 + c];
                        if (inverse is not null)
                        {
                            e.L($"fma.rn.f32 {sum}, {part[c]}, {inverse[c / 2]}, {sum};");
                        }
                        else
                        {
                            e.L($"add.rn.f32 {sum}, {sum}, {part[c]};");
                        }
                    }
                }
            }
        }

        {
            string wrap = e.P();
            e.L($"add.u32 {readSlot}, {readSlot}, {stageBytes};");
            e.L($"setp.ge.u32 {wrap}, {readSlot}, {stages * stageBytes};");
            e.L($"@{wrap} mov.u32 {readSlot}, 0;");
        }

        e.L($"add.u32 {i}, {i}, 1;");
        e.L($"bra {stageLoop};");
        e.Mark(stagesDone);
        e.WaitGroup(0);

        // The outputs: (x tile jx, W tile wt)'s value c at x row m0 + 16 · TilesX · wx + 16 jx + g + 8 (c >> 1), weight row
        // n0 + 8 · TilesW · ww + 8 wt + 2t + (c & 1); `each(index, inside, offset)` for each (its sum, whether inside y, its
        // byte offset in a plane of y).
        void Outputs(Action<int, string, string> each)
        {
            for (int jx = 0; jx < tile.TilesX; jx++)
            {
                for (int hi = 0; hi < 2; hi++)
                {
                    string rowX = e.B(), inX = e.P(), rowAt = e.W();
                    e.L($"mad.lo.u32 {rowX}, {wx}, {16 * tile.TilesX}, {m0};");
                    e.L($"add.u32 {rowX}, {rowX}, {g};");
                    e.L($"add.u32 {rowX}, {rowX}, {16 * jx + 8 * hi};");
                    e.L($"setp.lt.u32 {inX}, {rowX}, {m};");
                    e.L($"mul.wide.u32 {rowAt}, {rowX}, {n};");
                    for (int wt = 0; wt < tile.TilesW; wt++)
                    {
                        for (int cw = 0; cw < 2; cw++)
                        {
                            string colW = e.B(), inside = e.P(), at = e.W(), colWide = e.W();
                            e.L($"mad.lo.u32 {colW}, {ww}, {8 * tile.TilesW}, {n0};");
                            e.L($"mad.lo.u32 {colW}, {t}, 2, {colW};");
                            e.L($"add.u32 {colW}, {colW}, {8 * wt + cw};");
                            e.L($"setp.lt.u32 {inside}, {colW}, {n};");
                            e.L($"and.pred {inside}, {inside}, {inX};");
                            e.L($"cvt.u64.u32 {colWide}, {colW};");
                            e.L($"add.u64 {at}, {rowAt}, {colWide};");
                            e.L($"shl.b64 {at}, {at}, 2;");
                            each((jx * tile.TilesW + wt) * 4 + 2 * hi + cw, inside, at);
                        }
                    }
                }
            }
        }

        string yPlane = e.W(), target = e.W();
        e.L($"mul.wide.u32 {yPlane}, {m}, {n};");
        e.L($"shl.b64 {yPlane}, {yPlane}, 2;");
        if (!streamed)
        {
            string zWide = e.W();
            e.L($"cvt.u64.u32 {zWide}, {z};");
            e.L($"mul.lo.u64 {target}, {yPlane}, {zWide};");
            e.L($"add.u64 {target}, {target}, {y};");
            Outputs((index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {target};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
        }
        else
        {
            // A tile's blocks: the first is the block of step tile · all, the last the block of step tile · all + all - 1
            // (step i's block: ((i + 1) · G - 1) / total); this block's place among them, their count.
            string tileWide = e.W(), firstStep = e.W(), wideAll = e.W(), wideG = e.W(), firstBlock = e.W(), lastBlock = e.W();
            string place = e.B(), blocks = e.B(), whole = e.P(), split = e.Label("SPLIT_TILE"), unitDone = e.Label("UNIT_DONE");
            e.L($"cvt.u64.u32 {tileWide}, {tileIndex};");
            e.L($"cvt.u64.u32 {wideAll}, {all};");
            e.L($"cvt.u64.u32 {wideG}, {blocksG};");
            e.L($"mul.lo.u64 {firstStep}, {tileWide}, {wideAll};");
            e.L($"add.u64 {firstBlock}, {firstStep}, 1;");
            e.L($"mul.lo.u64 {firstBlock}, {firstBlock}, {wideG};");
            e.L($"sub.u64 {firstBlock}, {firstBlock}, 1;");
            e.L($"div.u64 {firstBlock}, {firstBlock}, {total};");
            e.L($"add.u64 {lastBlock}, {firstStep}, {wideAll};");
            e.L($"mul.lo.u64 {lastBlock}, {lastBlock}, {wideG};");
            e.L($"sub.u64 {lastBlock}, {lastBlock}, 1;");
            e.L($"div.u64 {lastBlock}, {lastBlock}, {total};");
            e.L($"sub.u64 {lastBlock}, {lastBlock}, {firstBlock};");
            e.L($"cvt.u32.u64 {blocks}, {lastBlock};");
            e.L($"cvt.u32.u64 {place}, {firstBlock};");
            e.L($"sub.u32 {place}, {blockB}, {place};");
            e.L($"setp.ne.u32 {whole}, {blocks}, 0;");
            e.L($"@{whole} bra {split};");
            Outputs((index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {y};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
            e.L($"bra {unitDone};");

            // A split tile: this block's sums into its slot of p_parts ([place][tile][index][thread], so every thread's sums
            // lie at fixed offsets from one place and a warp's stores and loads are whole lines); seen before its count; the
            // last block adds slot 0, 1, ... of the tile in order.
            e.Mark(split);
            int perThread = acc.Length, slotBytes = threads * perThread * 4;
            string mine = e.W(), wideTid = e.W(), ownSlot = e.W(), tilesAll = e.W(), slotStride = e.W();
            e.L($"cvt.u64.u32 {wideTid}, {tid};");
            e.L($"shl.b64 {wideTid}, {wideTid}, 2;");
            e.L($"div.u64 {tilesAll}, {total}, {wideAll};");
            e.L($"mul.lo.u64 {slotStride}, {tilesAll}, {slotBytes};");
            e.L($"cvt.u64.u32 {ownSlot}, {place};");
            e.L($"mul.lo.u64 {ownSlot}, {ownSlot}, {tilesAll};");
            e.L($"add.u64 {ownSlot}, {ownSlot}, {tileWide};");
            e.L($"mul.lo.u64 {ownSlot}, {ownSlot}, {slotBytes};");
            e.L($"add.u64 {mine}, {parts0}, {wideTid};");
            e.L($"add.u64 {ownSlot}, {ownSlot}, {mine};");
            for (int c = 0; c < perThread; c++)
            {
                e.L($"st.global.f32 [{ownSlot}+{c * threads * 4}], {acc[c]};");
            }

            string isFirst = e.P(), lastOne = e.P(), lastAll = e.P(), counter = e.W(), old = e.B(), notCounted = e.Label("NOT_COUNTED"), offset = e.W();
            e.L($"membar.gl;");
            e.L($"bar.sync 0;");
            e.L($"setp.ne.u32 {lastOne}, 0, 0;");
            e.L($"setp.eq.u32 {isFirst}, {tid}, 0;");
            e.L($"mul.wide.u32 {offset}, {tileIndex}, 4;");
            e.L($"add.u64 {counter}, {counts}, {offset};");
            e.L($"@!{isFirst} bra {notCounted};");
            e.L($"atom.global.add.u32 {old}, [{counter}], 1;");
            e.L($"setp.eq.u32 {lastOne}, {old}, {blocks};");
            e.Mark(notCounted);
            e.L($"bar.red.or.pred {lastAll}, 0, {lastOne};");
            e.L($"@!{lastAll} bra {unitDone};");
            e.L($"membar.gl;");
            string jp = e.B(), planeLoop = e.Label("PLANE"), planesDone = e.Label("PLANES_DONE"), more = e.P(), from = e.W();
            e.L($"mul.lo.u64 {from}, {tileWide}, {slotBytes};");
            e.L($"add.u64 {from}, {from}, {mine};");
            for (int c = 0; c < perThread; c++)
            {
                e.L($"ld.global.cg.f32 {acc[c]}, [{from}+{c * threads * 4}];");
            }

            e.L($"mov.u32 {jp}, 1;");
            e.Mark(planeLoop);
            e.L($"setp.gt.u32 {more}, {jp}, {blocks};");
            e.L($"@{more} bra {planesDone};");
            e.L($"add.u64 {from}, {from}, {slotStride};");
            for (int c = 0; c < perThread; c++)
            {
                string value = e.F();
                e.L($"ld.global.cg.f32 {value}, [{from}+{c * threads * 4}];");
                e.L($"add.rn.f32 {acc[c]}, {acc[c]}, {value};");
            }

            e.L($"add.u32 {jp}, {jp}, 1;");
            e.L($"bra {planeLoop};");
            e.Mark(planesDone);
            Outputs((index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {y};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
            e.L($"@{isFirst} st.global.u32 [{counter}], 0;");                 // the count zero again for the next launch
            e.Mark(unitDone);
            e.L($"bar.sync 0;");                                                  // every warp past the unit's stages
            e.L($"bra {unitLoop};");
            e.Mark(unitsDone!);
        }

        e.L($"ret;");
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{TermName(p, shape, streamed)}}(
                .param .u64 p_x, .param .u64 p_w, .param .u64 p_y, .param .u64 p_parts, .param .u64 p_counts,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_per
            )
            .maxntid {{threads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    // x0, x1 (float32 registers, x0 the lower k) as `terms` terms of the kind, each a 32-bit pair (x0's in its low half):
    // each term the rest rounded to nearest even, the rest less the term exactly (float16: SplitHalf's arithmetic, bfloat16:
    // SplitBrain's; three bfloat16 terms hold a float32 exactly).
    private static string[] TermSplit(DescribedEmit e, string x0, string x1, int terms, bool half)
    {
        var made = new string[terms];
        string r0 = x0, r1 = x1;
        for (int term = 0; term < terms; term++)
        {
            made[term] = e.B();
            e.L($"cvt.rn.{(half ? "f16x2" : "bf16x2")}.f32 {made[term]}, {r1}, {r0};");
            if (term == terms - 1)
            {
                break;
            }

            string v0 = e.F(), v1 = e.F(), n0 = e.F(), n1 = e.F();
            if (half)
            {
                string h0 = e.H(), h1 = e.H();
                e.L($"mov.b32 {{{h0}, {h1}}}, {made[term]};");
                e.L($"cvt.f32.f16 {v0}, {h0};");
                e.L($"cvt.f32.f16 {v1}, {h1};");
            }
            else
            {
                string lo = e.B(), hi = e.B();
                e.L($"shl.b32 {lo}, {made[term]}, 16;");
                e.L($"and.b32 {hi}, {made[term]}, 0xFFFF0000;");
                e.L($"mov.b32 {v0}, {lo};");
                e.L($"mov.b32 {v1}, {hi};");
            }

            e.L($"sub.rn.f32 {n0}, {r0}, {v0};");
            e.L($"sub.rn.f32 {n1}, {r1}, {v1};");
            (r0, r1) = (n0, n1);
        }

        return made;
    }
}
