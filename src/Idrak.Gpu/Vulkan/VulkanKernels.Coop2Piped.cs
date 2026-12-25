// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The cooperative_matrix2 prompt lanes staged ahead (VulkanBackend.Described.Prompt.cs' Coop2PipedLane, Coop2PipedTallLane and
// Coop2HalfPipedLane; by 16-byte loads, Coop2QuadsLane and Coop2QuadsTallLane): the int8 lane's products
// (VulkanKernels.DescribedCoop2.cs) and the float16 lane's (VulkanKernels.Coop2Half.cs), the same operations in the same
// order (the same bits), each step's loads in flight while the matrices run over the step before (VulkanKernels.Coop2Staged.cs'
// way). Per step of k (32 values of x's digits, or the
// float16 lane's step) every invocation loads its words of the next step into registers (x's digits and its rows' factors,
// or x's float16 terms; W's next pattern block where the next step starts one, its bytes joined into words as the lanes
// stage them), the matrices run over the current step, then the registers are stored as the next step: x in two stages, one
// barrier a step. W's pattern block is staged once a block: in two stages where a pattern block is one step (its words then
// stored beside x's, under the same barrier), else in one, stored after the barrier that ends the block's last reads and
// followed by a second barrier (once a pattern block). The stages' halves are chosen at run time and passed to the
// per-element functions as an operand. After the last step the same workgroup words hold each tile's sums on their way to
// y. Rows past m and n are zeros, staged so: nothing is read past a storage.
//
// Workgroup words: two stages of x (the int8 lane's [digit][row][8 words + padding], then its rows' scales, then with
// minimums its rows' chunk sums; the float16 lane's [term][row][step words + padding]), then W's one or two stages
// ([row][the block's words + 1]).
//
// The int8 lane staged ahead by 16-byte loads (Coop2Spec.Quads): x's digits and W's words read 16 bytes at a time where
// their words start on 16 bytes (x's always: a step is 32 bytes of a row of whole steps; W's where a pattern block is whole
// 16-byte words, its rows of whole blocks then too), a quarter of the loads; staged as the lane stages them otherwise. The
// same words in the same places: the lane's bits. Its covering form (Coop2Spec.Covering, Coop2CoverLane and
// Coop2CoverTallLane, for a pattern block that is not whole 16-byte words: Q8_0's 34 bytes, Q4_0's 18, Q6_K's 210) reads
// each of W's blocks by the aligned 16-byte words that cover it, two for each 16-byte word of the block's staged words, and
// joins each staged word in registers from the two of them it straddles, as the word-a-slot load joins it from two 32-bit
// loads: the same words in the same places, so the same bits, a third of the loads and none of them dependent. Its last
// row's last 16-byte word lies inside the storage only where the n rows' bytes end on a 16-byte word, so only such a product
// runs it (the backend runs the lane by 16-byte loads, of the same bits, in its place elsewhere).
internal static partial class VulkanKernels
{
    /// <summary>The cooperative_matrix2 int8 lane staged ahead's kernel name.</summary>
    internal static string Coop2PipedTileName(VulkanReader reader, Coop2Spec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2p_s8_{reader.Description.KeyNumber:x8}_{Coop2Edge * spec.RowTiles}x{Coop2Edge * spec.ColumnTiles}_t{spec.Threads}_d{reader.Narrow?.Digits ?? 0}{(spec.Quads ? spec.Covering ? "_qc" : "_q" : "")}");

    /// <summary>The cooperative_matrix2 float16 lane staged ahead's kernel name.</summary>
    internal static string Coop2HalfPipedTileName(VulkanReader reader, Coop2HalfSpec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2p_h_{reader.Description.KeyNumber:x8}_{Coop2Edge}x{Coop2Edge}_t{spec.Threads}_x{reader.Half?.XTerms ?? 0}_d{reader.Half?.Depth ?? 0}");

    /// <summary>
    /// The cooperative_matrix2 int8 lane staged ahead (one product's rows; one or two tiles of 64 rows of x; with
    /// <see cref="Coop2Spec.Quads"/>, by 16-byte loads): the bindings and push constants of <see cref="Coop2Tile"/>, its
    /// products' bits.
    /// </summary>
    internal static SpirvKernel Coop2PipedTile(VulkanReader reader, Coop2Spec spec)
    {
        var narrow = reader.Narrow is { Lanes: true } lanes ? lanes : throw new ArgumentException("No integer lane: " + (reader.NarrowReason ?? "its chunks, vectors or digits"), nameof(reader));
        if (spec.RowTiles is < 1 or > 2 || spec.Grouped || spec.ColumnTiles is < 1 or > 2 || spec.ColumnTiles == 2 && (!spec.Quads || spec.Covering || spec.RowTiles != 2))
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "One or two tiles of 64 rows of x, of one product's rows; two tiles of W's rows only over two of x's, by 16-byte loads.");
        }

        bool mins = reader.MinStep > 0;
        int digits = narrow.Digits, chunk = narrow.Chunk, parts = XDigitFormat.Block / chunk, runs = reader.PatternValues / XDigitFormat.Block;
        int chunks = runs * parts, threads = spec.Threads, pattern = reader.PatternValues, patternBytes = reader.PatternBytes;
        int blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1, tiles = spec.RowTiles, rows = Coop2Edge * tiles;
        // The wide form (two tiles of W's rows over the two of x's): x in one stage, two barriers a step (its stores between them);
        // W in one stage, stored with x's under the same barriers.
        int wTiles = spec.ColumnTiles, cols = Coop2Edge * wTiles;
        bool wide = wTiles == 2;
        const int Edge = Coop2Edge, BlockWords = XDigitFormat.Block / 4, Stride = BlockWords + CoopPadWords, Depth = XDigitFormat.Block;
        int scaleAt = digits * rows * Stride, sumAt = scaleAt + rows, xStage = sumAt + (mins ? rows * parts : 0);
        bool quads = spec.Quads, wQuads = quads && patternBytes % 16 == 0, cover = spec.Covering;
        if (cover && (!quads || wQuads))
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "The covering form reads by 16-byte loads a pattern block that is not whole 16-byte words.");
        }

        int wStages = runs == 1 && !wide ? 2 : 1, wAt = (wide ? 1 : 2) * xStage, wWords = cols * wStride;
        int xTotal = digits * rows * BlockWords, wTotal = cols * blockWords;
        const int StepQuads = BlockWords / 4;                                  // a row's 16-byte words of a step
        int xQuadTotal = digits * rows * StepQuads, blockQuads = patternBytes / 16, wQuadTotal = cols * blockQuads;
        int coverQuads = (blockWords + 3) / 4, coverTotal = cols * coverQuads;    // the covering form's 16-byte words of a block's staged words

        // W's factors staged a pattern block at a time where it is several steps (one stage of W, the lanes by 16-byte
        // loads) and reading them is work (a scale product of several factors, as a block's scale times a sub-block's, or a
        // minimum): each column's scale product and minimum product of every chunk decoded once a block, from W's stage into
        // the words after it ([scales: column][chunk], then [minimums: column][chunk]), each output reading its two there
        // in place of decoding them a step. A scale of one factor a block is read in place as before.
        bool hasScales = reader.ScaleStep > 0, stagedFactors = quads && wStages == 1 && (hasScales && reader.ScaleCount > 1 || mins);
        int factorAt = wAt + wStages * wWords, minAt = factorAt + (hasScales ? cols * chunks : 0);
        int factorWords = stagedFactors ? cols * chunks * ((hasScales ? 1 : 0) + (mins ? 1 : 0)) : 0;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2PipedTileName(reader, spec), threads);
        var (xDigits, xScales) = (k.Buffer("digits"), k.Buffer("scales"));
        var xSums = mins ? k.Buffer("sums") : null;
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, false);
        var split = KSplit.Of(k, depth / pattern, false);
        var stages = k.SharedWords("stages", Math.Max(wAt + wStages * wWords + factorWords, Edge * Edge));
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, Depth, MatrixUse.A, MatrixComponent.SByte, scope), bType = k.MatrixType(Depth, Edge, MatrixUse.B, MatrixComponent.SByte, scope);
        uint intType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Int, scope), floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -narrow.Shift) / (digits == 2 ? 254f : 1f);

        // The per-element functions, Coop2Tile's over the staged words of the current stages (W's first word, and x's
        // stage for the factors, passed as operands).
        ScalarKind[] byteElement = [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.SByte, ScalarKind.Int];
        ScalarKind[] floatElement = [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float, ScalarKind.Int, ScalarKind.Int];
        var decode = new uint[runs];
        for (int s = 0; s < runs; s++)
        {
            int run = s;
            decode[s] = k.Function(ScalarKind.SByte, byteElement, p =>
            {
                var block = new DescribedBlock(reader, new DescribedWords(k, i => stages[i], (p[1] * wStride).AsInt() + p[3]), tables, places);
                return k.Convert(block.Int8InRun(p[0], Depth * run, Depth)!.Value.Code, ScalarKind.SByte);
            });
        }

        var halves = new uint[parts > 1 ? parts : 0];
        for (int part = 0; part < halves.Length; part++)
        {
            int half = part;
            halves[part] = k.Function(ScalarKind.SByte, [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.SByte], p => k.Select((p[0] / chunk).Eq(half), p[2], k.Constant(ScalarKind.SByte, 0L)));
        }

        var apply = new uint[tiles, chunks];
        for (int t = 0; t < tiles; t++)
        {
            for (int c = 0; c < chunks; c++)
            {
                int at = c, part = c % parts, first = t * Edge;
                apply[t, c] = k.Function(ScalarKind.Float, floatElement, p =>
                {
                    var (row, column) = ((first == 0 ? p[0] : p[0] + first).AsInt(), p[1]);
                    var block = new DescribedBlock(reader, new DescribedWords(k, i => stages[i], (column * wStride).AsInt() + p[3]), tables);
                    var term = k.MulRounded(p[2], stages[p[4] + scaleAt + row].AsFloat());
                    // A staged factor's column across the W tiles: the tile from its first word's place in the one W stage.
                    var tile = wTiles == 1 ? k.Int(0) : (p[3] - wAt) / (Edge * wStride);
                    var columnAt = (column.AsInt() + tile * Edge) * chunks;
                    Val? scaled = stagedFactors ? hasScales ? stages[columnAt + (factorAt + at)].AsFloat() : null : block.ScaleProduct(at * chunk);
                    if (scaled is { } scale)
                    {
                        term = k.MulRounded(term, scale);
                    }

                    if (mins)
                    {
                        var minimum = stagedFactors ? stages[columnAt + (minAt + at)].AsFloat() : block.MinProduct(at * chunk)!.Value;
                        var shifted = k.MulRounded(minimum, stages[p[4] + sumAt + row * parts + part].AsFloat());
                        term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
                    }

                    return term;
                });
            }
        }

        uint zero = k.MatrixFilled(intType, k.Int(0)), zeroB = k.MatrixFilled(bType, k.Constant(ScalarKind.SByte, 0L));
        uint radix = digits > 1 ? k.MatrixFilled(intType, k.Int(254)) : 0;
        var sums = new uint[tiles, wTiles];
        for (int t = 0; t < tiles; t++)
        {
            for (int wt = 0; wt < wTiles; wt++)
            {
                sums[t, wt] = k.MatrixLocal(floatType);
                k.MatrixSet(sums[t, wt], k.MatrixFilled(floatType, k.Float(0f)));
            }
        }

        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * rows, k.GroupX * cols);
        var xRegs = Registers(k, quads ? 4 * ((xQuadTotal + threads - 1) / threads) : (xTotal + threads - 1) / threads, k.UInt(0));
        // x's factors a pattern block at a time (by 16-byte loads) where it is several steps: each row's scales of the block's
        // steps are consecutive words (and its chunk sums), from a whole multiple of the steps, since k is whole blocks.
        bool blockFactors = quads && runs > 1 && runs % 4 == 0 && runs * parts % 4 == 0;
        int factorSlots = (rows + threads - 1) / threads, factorSteps = blockFactors ? runs : 1;
        var scaleRegs = Registers(k, factorSlots * factorSteps, k.Float(0f));
        var sumRegs = Registers(k, mins ? factorSlots * factorSteps * parts : 0, k.Float(0f));
        var wRegs = Registers(k, wQuads ? 4 * ((wQuadTotal + threads - 1) / threads) : cover ? 4 * ((coverTotal + threads - 1) / threads)
            : (wTotal + threads - 1) / threads, k.UInt(0));

        // x's digits of the step at value `at` of k and its rows' scales (and chunk sums) into the registers (zeros past m):
        // a word a slot, or (quads) a 16-byte word a slot ([digit][row][the step's two]). With blockFactors the factors of
        // every step of the block are loaded at its first step (`step` 0), by 16-byte loads ([slot][step]).
        void LoadX(Val at, int step)
        {
            for (int p = 0; !quads && p < xRegs.Length; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (d, r, j) = (l / (rows * BlockWords), (l / BlockWords) % rows, l % BlockWords);
                xRegs[p].V = k.UInt(0);
                k.If(Inside(k, tid, p, threads, xTotal) & (m0 + r < rowsOf.Count), () => xRegs[pp].V = xDigits.UInt(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 4 + j));
            }

            for (int p = 0; quads && p < xRegs.Length / 4; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (d, r, h) = (l / (rows * StepQuads), (l / StepQuads) % rows, l % StepQuads);
                for (int i = 0; i < 4; i++)
                {
                    xRegs[4 * p + i].V = k.UInt(0);
                }

                k.If(Inside(k, tid, p, threads, xQuadTotal) & (m0 + r < rowsOf.Count), () =>
                {
                    var (x0, x1, x2, x3) = xDigits.UInt4(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 16 + h);
                    (xRegs[4 * pp].V, xRegs[4 * pp + 1].V, xRegs[4 * pp + 2].V, xRegs[4 * pp + 3].V) = (x0, x1, x2, x3);
                });
            }

            for (int p = 0; !blockFactors && p < factorSlots; p++)
            {
                int pp = p;
                var r = tid + p * threads;
                scaleRegs[p].V = k.Float(0f);
                for (int part = 0; part < (mins ? parts : 0); part++)
                {
                    sumRegs[p * parts + part].V = k.Float(0f);
                }

                k.If(Inside(k, tid, p, threads, rows) & (m0 + r < rowsOf.Count), () =>
                {
                    var row = rowsOf.Row(m0 + r);
                    scaleRegs[pp].V = xScales[row * (depth / Depth) + at / Depth];
                    for (int part = 0; part < (mins ? parts : 0); part++)
                    {
                        sumRegs[pp * parts + part].V = xSums![row * (depth / chunk) + at / chunk + part];
                    }
                });
            }

            for (int p = 0; blockFactors && step == 0 && p < factorSlots; p++)
            {
                int pp = p;
                var r = tid + p * threads;
                for (int i = 0; i < runs; i++)
                {
                    scaleRegs[p * runs + i].V = k.Float(0f);
                }

                for (int i = 0; i < (mins ? runs * parts : 0); i++)
                {
                    sumRegs[p * runs * parts + i].V = k.Float(0f);
                }

                k.If(Inside(k, tid, p, threads, rows) & (m0 + r < rowsOf.Count), () =>
                {
                    var row = rowsOf.Row(m0 + r);
                    var first = (row * (depth / Depth) + at / Depth).ToUInt() >> 2;      // the block's first scale's 16-byte word
                    for (int q = 0; q < runs / 4; q++)
                    {
                        var (a, b, c, d) = xScales.UInt4(first + k.UInt((uint)q));
                        (scaleRegs[pp * runs + 4 * q].V, scaleRegs[pp * runs + 4 * q + 1].V, scaleRegs[pp * runs + 4 * q + 2].V, scaleRegs[pp * runs + 4 * q + 3].V)
                            = (a.AsFloat(), b.AsFloat(), c.AsFloat(), d.AsFloat());
                    }

                    var firstSum = (row * (depth / chunk) + at / chunk).ToUInt() >> 2;
                    for (int q = 0; q < (mins ? runs * parts / 4 : 0); q++)
                    {
                        var (a, b, c, d) = xSums!.UInt4(firstSum + k.UInt((uint)q));
                        int at4 = pp * runs * parts + 4 * q;
                        (sumRegs[at4].V, sumRegs[at4 + 1].V, sumRegs[at4 + 2].V, sumRegs[at4 + 3].V) = (a.AsFloat(), b.AsFloat(), c.AsFloat(), d.AsFloat());
                    }
                });
            }
        }

        // The registers into x's stage at word `stage`: the digits as loaded, each row's scale times the unshift, and with
        // minimums its scale times each chunk sum (with blockFactors those of step `step` of the block).
        void StoreX(Val stage, int step)
        {
            for (int p = 0; !quads && p < xRegs.Length; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (d, r, j) = (l / (rows * BlockWords), (l / BlockWords) % rows, l % BlockWords);
                k.If(Inside(k, tid, p, threads, xTotal), () => stages[stage + (d * rows + r) * Stride + j] = xRegs[pp].V);
            }

            for (int p = 0; quads && p < xRegs.Length / 4; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (d, r, h) = (l / (rows * StepQuads), (l / StepQuads) % rows, l % StepQuads);
                k.If(Inside(k, tid, p, threads, xQuadTotal), () =>
                {
                    for (int i = 0; i < 4; i++)
                    {
                        stages[stage + (d * rows + r) * Stride + 4 * h + i] = xRegs[4 * pp + i].V;
                    }
                });
            }

            for (int p = 0; p < factorSlots; p++)
            {
                int pp = p, at = blockFactors ? p * runs + step : p;           // the slot's scale of the step
                var r = tid + p * threads;
                k.If(Inside(k, tid, p, threads, rows), () =>
                {
                    stages[stage + scaleAt + r] = k.MulRounded(scaleRegs[at].V, k.Float(unshift));
                    for (int part = 0; part < (mins ? parts : 0); part++)
                    {
                        stages[stage + sumAt + r * parts + part] = k.MulRounded(scaleRegs[at].V, sumRegs[at * parts + part].V);
                    }
                });
            }
        }

        void LoadW(Val block)
        {
            if (wQuads)
            {
                LoadBlockQuads(k, wRegs, tid, threads, blockQuads, n0, n, rowBytes, block, patternBytes, w, cols);
            }
            else if (cover)
            {
                LoadBlockCovering(k, wRegs, tid, threads, coverQuads, n0, n, rowBytes, block, patternBytes, w, cols);
            }
            else
            {
                LoadBlocks(k, wRegs, tid, threads, blockWords, n0, n, rowBytes, block, patternBytes, w, cols);
            }
        }

        // W's factors of the block in W's stage into their words (stagedFactors): each column's scale and minimum products of
        // every chunk, by the reader's reads at a run-time position (the same numbers as at each compile-time one).
        void StoreFactors()
        {
            int total = cols * chunks;
            for (int p = 0; p < (total + threads - 1) / threads; p++)
            {
                var l = tid + p * threads;
                k.If(Inside(k, tid, p, threads, total), () =>
                {
                    var (column, c) = (l / chunks, l % chunks);
                    var block = new DescribedBlock(reader, new DescribedWords(k, i => stages[i], column * wStride + wAt), tables);
                    if (block.ScaleProductAt(c * chunk) is { } scale)
                    {
                        stages[column * chunks + c + factorAt] = scale;
                    }

                    if (mins)
                    {
                        stages[column * chunks + c + minAt] = block.MinProductAt(c * chunk)!.Value;
                    }
                });
            }
        }

        void StoreW(Val stage)
        {
            if (wQuads)
            {
                StoreBlockQuads(k, wRegs, tid, threads, blockQuads, wStride, stage, stages, cols);
            }
            else if (cover)
            {
                StoreBlockCovering(k, wRegs, tid, threads, coverQuads, blockWords, wStride, stage, stages, cols);
            }
            else
            {
                StoreBlocks(k, wRegs, tid, threads, blockWords, wStride, stage, stages, cols);
            }
        }

        // The matrices over the step of run `s` of a pattern block: x's stage at word `xStage0`, W's at `wStage0` (each tile
        // of W's rows its B, made once for every tile of x's, at its first row's words).
        void Products(Val xStage0, Val wStage0, int s)
        {
            var wBase = new Val[wTiles];
            var b = new uint[wTiles];
            for (int wt = 0; wt < wTiles; wt++)
            {
                wBase[wt] = wt == 0 ? wStage0 : wStage0 + wt * Edge * wStride;
                b[wt] = k.MatrixPerElement(bType, zeroB, decode[s], wBase[wt].Id);
            }

            for (int t = 0; t < tiles; t++)
            {
                var a = new uint[digits];
                for (int d = 0; d < digits; d++)
                {
                    a[d] = k.MatrixLoad(aType, stages, xStage0 + (d * rows + t * Edge) * Stride, Stride);
                }

                for (int wt = 0; wt < wTiles; wt++)
                {
                    for (int part = 0; part < parts; part++)
                    {
                        uint bPart = parts > 1 ? k.MatrixPerElement(bType, b[wt], halves[part]) : b[wt];
                        uint? joined = null;
                        for (int d = 0; d < digits; d++)
                        {
                            uint product = k.MatrixProduct(intType, a[d], bPart, zero, signedComponents: true);
                            joined = joined is { } high ? k.MatrixSum(intType, k.MatrixTimes(intType, high, radix, integer: true), product, integer: true) : product;
                        }

                        uint floats = k.MatrixConvert(floatType, joined!.Value, ScalarKind.Int, ScalarKind.Float);
                        uint scaled = k.MatrixPerElement(floatType, floats, apply[t, s * parts + part], wBase[wt].Id, xStage0.Id);
                        k.MatrixSet(sums[t, wt], k.MatrixSum(floatType, k.MatrixValue(sums[t, wt], floatType), scaled));
                    }
                }
            }
        }

        rowsOf.Body(m0, () =>
        {
            k.If(split.First < split.Last, () =>
            {
                LoadX(split.First * pattern, 0);
                LoadW(split.First);
                StoreX(k.Int(0), 0);
                StoreW(k.Int(wAt));
                k.Barrier();
                if (stagedFactors)
                {
                    StoreFactors();
                    k.Barrier();
                }
            });

            k.For(split.First, split.Last, 1, block =>
            {
                var index = block - split.First;
                var wStage0 = wStages == 2 ? (index & 1) * wWords + wAt : k.Int(wAt);
                var more = block + 1 < split.Last;
                for (int s = 0; wide && s < runs; s++)
                {
                    // The wide form's step: the next step's (or block's) loads in flight, the products over the stages, a barrier
                    // that ends their reads, the stages stored, a barrier that shows them.
                    int step = s;
                    bool last = s == runs - 1;
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            LoadX((block + 1) * pattern, 0);
                            LoadW(block + 1);
                        });
                    }
                    else
                    {
                        LoadX(block * pattern + Depth * (s + 1), s + 1);
                    }

                    Products(k.Int(0), wStage0, s);
                    k.Barrier();
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            StoreX(k.Int(0), 0);
                            StoreW(k.Int(wAt));
                        });
                    }
                    else
                    {
                        StoreX(k.Int(0), step + 1);
                    }

                    k.Barrier();
                    if (last && stagedFactors)
                    {
                        k.If(more, () =>
                        {
                            StoreFactors();                                // the next block's, after the products' last reads of these
                            k.Barrier();
                        });
                    }
                }

                for (int s = 0; !wide && s < runs; s++)
                {
                    var half = (index * runs + s) & 1;
                    bool last = s == runs - 1;
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            LoadX((block + 1) * pattern, 0);
                            LoadW(block + 1);
                        });
                    }
                    else
                    {
                        LoadX(block * pattern + Depth * (s + 1), s + 1);
                    }

                    Products(half * xStage, wStage0, s);
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            StoreX((half ^ 1) * xStage, 0);
                            if (wStages == 2)
                            {
                                StoreW(((index + 1) & 1) * wWords + wAt);
                            }
                        });
                    }
                    else
                    {
                        StoreX((half ^ 1) * xStage, s + 1);
                    }

                    k.Barrier();
                    if (last && wStages == 1)
                    {
                        k.If(more, () =>
                        {
                            StoreW(k.Int(wAt));                            // after the block's last reads of W
                            k.Barrier();
                            if (stagedFactors)
                            {
                                StoreFactors();                            // after the block's last reads of its factors
                                k.Barrier();
                            }
                        });
                    }
                }
            });

            // Each tile's sums through the same workgroup words, consecutive invocations along a row.
            for (int t = 0; t < tiles; t++)
            {
                for (int wt = 0; wt < wTiles; wt++)
                {
                    if (t > 0 || wt > 0)
                    {
                        k.Barrier();                                          // the tile before is written out first
                    }

                    int first = t * Edge, firstColumn = wt * Edge;
                    k.MatrixStore(sums[t, wt], floatType, stages, k.Int(0), Edge);
                    k.Barrier();
                    k.For(tid, k.Int(Edge * Edge), threads, l =>
                    {
                        var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                        if (first > 0)
                        {
                            r = r + first;
                        }

                        if (firstColumn > 0)
                        {
                            c = c + firstColumn;
                        }

                        k.If((r < rowsOf.Count) & (c < n), () => y[split.Row(rowsOf.Row(r), m) * n + c] = stages[l].AsFloat());
                    });
                }
            }
        });

        return k.Build();
    }

    /// <summary>
    /// The cooperative_matrix2 float16 lane staged ahead: the bindings and push constants of <see cref="Coop2HalfTile"/>, its
    /// products' bits.
    /// </summary>
    internal static SpirvKernel Coop2HalfPipedTile(VulkanReader reader, Coop2HalfSpec spec)
    {
        var half = reader.Half ?? throw new ArgumentException("No float16 reading of the description.", nameof(reader));
        int step = half.Depth, steps = reader.PatternValues / step, terms = half.XTerms, threads = spec.Threads, pattern = reader.PatternValues;
        int patternBytes = reader.PatternBytes, blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1;
        int stepWords = step / 2, xStride = stepWords + CoopPadWords;
        const int Edge = Coop2Edge;
        int xStage = terms * Edge * xStride, wStages = steps == 1 ? 2 : 1, wAt = 2 * xStage, wWords = Edge * wStride;
        int xTotal = terms * Edge * stepWords, wTotal = Edge * blockWords;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2HalfPipedTileName(reader, spec), threads);
        var (xTerms, xScales) = (k.Buffer("terms"), k.Buffer("scales"));
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowWords = k.PushInt("row_words");
        var rowsOf = ProductRows.Of(k, m, false);
        var split = KSplit.Of(k, depth / pattern, false);
        var stages = k.SharedWords("stages", Math.Max(wAt + wStages * wWords, Edge * Edge));
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, step, MatrixUse.A, MatrixComponent.Half, scope), bType = k.MatrixType(step, Edge, MatrixUse.B, MatrixComponent.Half, scope);
        uint floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -reader.Narrow!.Shift);

        // The per-element functions, Coop2HalfTile's over the current stage of W (its first word passed as an operand).
        var decode = new uint[steps];
        for (int s = 0; s < steps; s++)
        {
            int at = s * step;
            decode[s] = k.Function(ScalarKind.Half, [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Half, ScalarKind.Int], p =>
            {
                var block = new DescribedBlock(reader, new DescribedWords(k, i => stages[i], (p[1] * wStride).AsInt() + p[3]), tables, places);
                return k.Convert(block.Int8InRun(p[0], at, step)!.Value.Code, ScalarKind.Half);
            });
        }

        uint apply = k.Function(ScalarKind.Float, [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float, ScalarKind.Int], p =>
        {
            var block = new DescribedBlock(reader, new DescribedWords(k, i => stages[i], (p[1] * wStride).AsInt() + p[3]), tables);
            return k.MulRounded(p[2], k.MulRounded(block.ScaleProduct(0)!.Value, k.Float(unshift)));
        });

        uint zero = k.MatrixFilled(floatType, k.Float(0f)), zeroB = k.MatrixFilled(bType, k.Constant(ScalarKind.Half, 0.0));
        uint sums = k.MatrixLocal(floatType), blockSums = k.MatrixLocal(floatType);
        k.MatrixSet(sums, zero);
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);
        var xRegs = Registers(k, (xTotal + threads - 1) / threads, k.UInt(0));
        var wRegs = Registers(k, (wTotal + threads - 1) / threads, k.UInt(0));

        // x's terms of the step at value `at` of k into the registers (zeros past m).
        void LoadX(Val at)
        {
            for (int p = 0; p < xRegs.Length; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (q, r, j) = (l / (Edge * stepWords), (l / stepWords) % Edge, l % stepWords);
                xRegs[p].V = k.UInt(0);
                k.If(Inside(k, tid, p, threads, xTotal) & (m0 + r < rowsOf.Count), () => xRegs[pp].V = xTerms.UInt((q * m + rowsOf.Row(m0 + r)) * rowWords + at / 2 + j));
            }
        }

        void StoreX(Val stage)
        {
            for (int p = 0; p < xRegs.Length; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (q, r, j) = (l / (Edge * stepWords), (l / stepWords) % Edge, l % stepWords);
                k.If(Inside(k, tid, p, threads, xTotal), () => stages[stage + (q * Edge + r) * xStride + j] = xRegs[pp].V);
            }
        }

        void LoadW(Val block) => LoadBlocks(k, wRegs, tid, threads, blockWords, n0, n, rowBytes, block, patternBytes, w);

        void StoreW(Val stage) => StoreBlocks(k, wRegs, tid, threads, blockWords, wStride, stage, stages);

        // The matrices over step `s` of a pattern block (x's stage at word `xStage0`, W's at `wStage0`): the block sum from
        // zero at its first step, the block's scales applied once at its last and added to the sums.
        void Products(Val xStage0, Val wStage0, int s)
        {
            if (s == 0)
            {
                k.MatrixSet(blockSums, zero);
            }

            uint b = k.MatrixPerElement(bType, zeroB, decode[s], wStage0.Id);
            for (int q = terms - 1; q >= 0; q--)                              // the smallest term first
            {
                uint a = k.MatrixLoad(aType, stages, xStage0 + q * Edge * xStride, xStride);
                k.MatrixSet(blockSums, k.MatrixProduct(floatType, a, b, k.MatrixValue(blockSums, floatType)));
            }

            if (s == steps - 1)
            {
                uint scaled = k.MatrixPerElement(floatType, k.MatrixValue(blockSums, floatType), apply, wStage0.Id);
                k.MatrixSet(sums, k.MatrixSum(floatType, k.MatrixValue(sums, floatType), scaled));
            }
        }

        rowsOf.Body(m0, () =>
        {
            k.If(split.First < split.Last, () =>
            {
                LoadX(split.First * pattern);
                LoadW(split.First);
                StoreX(k.Int(0));
                StoreW(k.Int(wAt));
                k.Barrier();
            });

            k.For(split.First, split.Last, 1, block =>
            {
                var index = block - split.First;
                var wStage0 = wStages == 2 ? (index & 1) * wWords + wAt : k.Int(wAt);
                var more = block + 1 < split.Last;
                for (int s = 0; s < steps; s++)
                {
                    var stageHalf = (index * steps + s) & 1;
                    bool last = s == steps - 1;
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            LoadX((block + 1) * pattern);
                            LoadW(block + 1);
                        });
                    }
                    else
                    {
                        LoadX(block * pattern + step * (s + 1));
                    }

                    Products(stageHalf * xStage, wStage0, s);
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            StoreX((stageHalf ^ 1) * xStage);
                            if (wStages == 2)
                            {
                                StoreW(((index + 1) & 1) * wWords + wAt);
                            }
                        });
                    }
                    else
                    {
                        StoreX((stageHalf ^ 1) * xStage);
                    }

                    k.Barrier();
                    if (last && wStages == 1)
                    {
                        k.If(more, () =>
                        {
                            StoreW(k.Int(wAt));                            // after the block's last reads of W
                            k.Barrier();
                        });
                    }
                }
            });

            // The sums through the same workgroup words, consecutive invocations along a row, each row's power of two undone.
            k.MatrixStore(sums, floatType, stages, k.Int(0), Edge);
            k.Barrier();
            k.For(tid, k.Int(Edge * Edge), threads, l =>
            {
                var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                k.If((r < rowsOf.Count) & (c < n), () =>
                {
                    var row = rowsOf.Row(r);
                    y[split.Row(row, m) * n + c] = stages[l].AsFloat() / xScales[row];
                });
            });
        });

        return k.Build();
    }

    // `count` registers of the invocation, each starting at `initial`.
    private static Var[] Registers(KernelBuilder k, int count, Val initial)
    {
        var registers = new Var[count];
        for (int i = 0; i < count; i++)
        {
            registers[i] = k.Local(initial);
        }

        return registers;
    }

    // Whether slot `p` of the invocation (its element tid + p · threads) is among `total` (constant true where every
    // invocation's slot is).
    private static Val Inside(KernelBuilder k, Val tid, int p, int threads, int total) =>
        (p + 1) * threads <= total ? k.Bool(true) : tid + p * threads < total;

    // W's pattern block `block` of the workgroup's 64 rows (from row n0) into the registers, a word a slot ([row][word]): each
    // word joined from the storage's two where the block does not start on one (as the lanes stage it), zeros past n.
    private static void LoadBlocks(KernelBuilder k, Var[] registers, Val tid, int threads, int blockWords, Val n0, Val n, Val rowBytes, Val block,
        int patternBytes, Buf w, int wRows = Coop2Edge)
    {
        int total = wRows * blockWords;
        for (int p = 0; p < registers.Length; p++)
        {
            int pp = p;
            var l = tid + p * threads;
            var (c, j) = (l / blockWords, l % blockWords);
            var row = n0 + c;
            registers[p].V = k.UInt(0);
            k.If(Inside(k, tid, p, threads, total) & (row < n), () =>
            {
                var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                var (first, last) = (start >> 2, (start + k.UInt((uint)(patternBytes - 1))) >> 2);
                var shift = (start & k.UInt(3u)) << 3;
                var low = w.UInt(first + j.ToUInt()).ShiftRight(shift);
                var high = (w.UInt(k.Min(first + j.ToUInt() + k.UInt(1), last)) << 1).ShiftLeft(k.UInt(31) - shift);
                registers[pp].V = low | high;
            });
        }
    }

    // W's pattern block `block` of the workgroup's 64 rows (from row n0) into the registers, a 16-byte word a slot (four
    // registers, [row][16-byte word]): the block whole 16-byte words from a 16-byte boundary (its pattern's bytes a multiple
    // of 16, so every row's blocks too), zeros past n.
    private static void LoadBlockQuads(KernelBuilder k, Var[] registers, Val tid, int threads, int blockQuads, Val n0, Val n, Val rowBytes, Val block,
        int patternBytes, Buf w, int wRows = Coop2Edge)
    {
        int total = wRows * blockQuads;
        for (int p = 0; p < registers.Length / 4; p++)
        {
            int pp = p;
            var l = tid + p * threads;
            var (c, q) = (l / blockQuads, l % blockQuads);
            var row = n0 + c;
            for (int i = 0; i < 4; i++)
            {
                registers[4 * p + i].V = k.UInt(0);
            }

            k.If(Inside(k, tid, p, threads, total) & (row < n), () =>
            {
                var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                var (w0, w1, w2, w3) = w.UInt4((start >> 4) + q.ToUInt());
                (registers[4 * pp].V, registers[4 * pp + 1].V, registers[4 * pp + 2].V, registers[4 * pp + 3].V) = (w0, w1, w2, w3);
            });
        }
    }

    // W's pattern block `block` of the workgroup's 64 rows (from row n0) into the registers by the 16-byte words that cover
    // it, a 16-byte word of its staged words a slot (four registers, [row][its 16-byte word q: staged words 4q to 4q + 3]):
    // staged word j is LoadBlocks' join of the storage's words first + j and min(first + j + 1, last), the block's first and
    // last words; the five words a slot joins from (first + 4q on, each clamped to last) lie in the two 16-byte words from
    // (first + 4q) / 4 (the second no further than last's), each picked from the eight by its place. Zeros past n.
    private static void LoadBlockCovering(KernelBuilder k, Var[] registers, Val tid, int threads, int coverQuads, Val n0, Val n, Val rowBytes, Val block,
        int patternBytes, Buf w, int wRows = Coop2Edge)
    {
        int total = wRows * coverQuads;
        for (int p = 0; p < registers.Length / 4; p++)
        {
            int pp = p;
            var l = tid + p * threads;
            var (c, q) = (l / coverQuads, l % coverQuads);
            var row = n0 + c;
            for (int i = 0; i < 4; i++)
            {
                registers[4 * p + i].V = k.UInt(0);
            }

            k.If(Inside(k, tid, p, threads, total) & (row < n), () =>
            {
                var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                var (first, last) = (start >> 2, (start + k.UInt((uint)(patternBytes - 1))) >> 2);
                var shift = (start & k.UInt(3u)) << 3;
                var from = first + (q * 4).ToUInt();
                var quad = from >> 2;
                var (a0, a1, a2, a3) = w.UInt4(quad);
                var (b0, b1, b2, b3) = w.UInt4(k.Min(quad + k.UInt(1), last >> 2));
                Val[] eight = [a0, a1, a2, a3, b0, b1, b2, b3];
                var words = new Val[5];
                for (int i = 0; i < 5; i++)
                {
                    var place = k.Min(from + k.UInt((uint)i), last) - (quad << 2);   // 0 to 7: its word among the eight
                    words[i] = Pick(k, eight, place);
                }

                for (int i = 0; i < 4; i++)
                {
                    var low = words[i].ShiftRight(shift);
                    var high = (words[i + 1] << 1).ShiftLeft(k.UInt(31) - shift);
                    registers[4 * pp + i].V = low | high;
                }
            });
        }
    }

    // values[place] of eight registers, by place's three bits (a select tree: no indexing of registers).
    private static Val Pick(KernelBuilder k, Val[] values, Val place)
    {
        var (bit0, bit1, bit2) = ((place & k.UInt(1u)).Ne(k.UInt(0u)), (place & k.UInt(2u)).Ne(k.UInt(0u)), (place & k.UInt(4u)).Ne(k.UInt(0u)));
        var low = k.Select(bit1, k.Select(bit0, values[3], values[2]), k.Select(bit0, values[1], values[0]));
        var high = k.Select(bit1, k.Select(bit0, values[7], values[6]), k.Select(bit0, values[5], values[4]));
        return k.Select(bit2, high, low);
    }

    // The registers LoadBlockCovering filled into W's stage at word `stage` ([row][the block's words + 1]): the block's words
    // alone (a slot's words past them are not stored).
    private static void StoreBlockCovering(KernelBuilder k, Var[] registers, Val tid, int threads, int coverQuads, int blockWords, int wStride, Val stage,
        SharedWords stages, int wRows = Coop2Edge)
    {
        int total = wRows * coverQuads;
        for (int p = 0; p < registers.Length / 4; p++)
        {
            int pp = p;
            var l = tid + p * threads;
            var (c, q) = (l / coverQuads, l % coverQuads);
            k.If(Inside(k, tid, p, threads, total), () =>
            {
                for (int i = 0; i < 4; i++)
                {
                    int ii = i;
                    var word = q * 4 + i;
                    k.If(word < blockWords, () => stages[stage + c * wStride + word] = registers[4 * pp + ii].V);
                }
            });
        }
    }

    // The registers LoadBlockQuads filled into W's stage at word `stage` ([row][the block's words + 1]).
    private static void StoreBlockQuads(KernelBuilder k, Var[] registers, Val tid, int threads, int blockQuads, int wStride, Val stage, SharedWords stages,
        int wRows = Coop2Edge)
    {
        int total = wRows * blockQuads;
        for (int p = 0; p < registers.Length / 4; p++)
        {
            int pp = p;
            var l = tid + p * threads;
            var (c, q) = (l / blockQuads, l % blockQuads);
            k.If(Inside(k, tid, p, threads, total), () =>
            {
                for (int i = 0; i < 4; i++)
                {
                    stages[stage + c * wStride + 4 * q + i] = registers[4 * pp + i].V;
                }
            });
        }
    }

    // The registers LoadBlocks filled into W's stage at word `stage` ([row][the block's words + 1]).
    private static void StoreBlocks(KernelBuilder k, Var[] registers, Val tid, int threads, int blockWords, int wStride, Val stage, SharedWords stages,
        int wRows = Coop2Edge)
    {
        int total = wRows * blockWords;
        for (int p = 0; p < registers.Length; p++)
        {
            int pp = p;
            var l = tid + p * threads;
            var (c, j) = (l / blockWords, l % blockWords);
            k.If(Inside(k, tid, p, threads, total), () => stages[stage + c * wStride + j] = registers[pp].V);
        }
    }
}
