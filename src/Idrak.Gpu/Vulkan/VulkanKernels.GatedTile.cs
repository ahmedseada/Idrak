// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// A prompt's gate/up pair in one tile (VulkanBackend.PromptGated.cs): hidden [m, n] = act(x · Gᵀ) · up(x · Uᵀ) for a gate
// weight G and an up weight U of one type and shape, each tile the products' own prompt lane over both weights: x staged
// once a step for both, each weight's rows staged and read as that lane reads them, two sets of sums, and the activation
// in the epilogue (gated_activation's instructions: Activation, UpSide, then value · up). Each sum is the lane's own (the
// same instructions in the same order), so hidden is the composition's bit for bit: the two products by that lane, then
// gated_activation. Neither product is written to memory.
// - described_tile_g_{key}_{rows}x64: the decode tile's pair (DecodeTile: 4 · TM rows of x by 64 outputs a workgroup of 256,
//   invocation (tx, ty) output tx's sums at x rows ty · TM on, both weights' 64 pattern blocks staged as stored, x's chunk
//   staged once, each invocation decoding its gate row's and its up row's values of the chunk in registers).
// - prompt_coop2p_g_s8_{key}_...: the cooperative_matrix2 int8 lane staged ahead's pair (Coop2PipedTile, one or two tiles of
//   64 rows of x; its copy here, kept to that kernel's instructions): x's digits and factors staged once a step and its A
//   matrices loaded once for both weights, each weight's pattern block staged as the lane stages it and its B made by the
//   lane's per-element read, two sets of sums; after the last step each tile's gate sums and up sums through workgroup
//   memory into act(gate) · up. The lane's word-a-slot loads (Coop2Spec.Quads off); its form by 16-byte loads
//   (Coop2QuadsLane, Coop2QuadsTallLane) has no pair here: a product settled there takes the composition.
// - prompt_coop2p_g_h_{key}_...: the cooperative_matrix2 float16 lane staged ahead's pair (Coop2HalfPipedTile, its copy here):
//   x's float16 terms staged once a step and each term's A loaded once for both weights, two block sums and two sums; after
//   the last step each output's gate and up (each row's power of two undone, as the lane's own epilogue does) into
//   act(gate) · up.
internal static partial class VulkanKernels
{
    /// <summary>Workgroup memory of the decode tile's pair in shape <paramref name="shape"/> (bytes): x's chunk, both weights' pattern blocks, the reader's tables.</summary>
    internal static int DecodePairShared(VulkanReader reader, int shape) =>
        4 * (DecodeChunk(reader) * (4 * DecodeTileRows[shape] + 1) + 2 * DecodeTileColumns * DecodeStride(reader) + reader.TableWords.Length);

    /// <summary>The decode tile's pair's kernel name in shape <paramref name="shape"/>.</summary>
    internal static string DecodePairName(VulkanReader reader, int shape) =>
        string.Create(CultureInfo.InvariantCulture, $"described_tile_g_{reader.Description.KeyNumber:x8}_{4 * DecodeTileRows[shape]}x{DecodeTileColumns}");

    /// <summary>
    /// The decode tile's pair (see the file's header): bindings x, the gate's weight, the up's weight and hidden; push
    /// constants m, n, k, row_bytes (a weight row's bytes) and kind (gated_activation's: 0 SiLU, 1 GELU tanh, 3 tanh ·
    /// sigmoid, else ReLU). Grid: x = ⌈n / 64⌉, y = ⌈m / (4 · TM)⌉, as the decode tile's over one weight.
    /// </summary>
    internal static SpirvKernel DecodePair(VulkanReader reader, int shape)
    {
        int tm = DecodeTileRows[shape], rows = 4 * tm, chunk = DecodeChunk(reader), stride = DecodeStride(reader);
        int pattern = reader.PatternValues, patternBytes = reader.PatternBytes, blockWords = (patternBytes + 3) / 4, xStride = rows + 1;
        const int Columns = DecodeTileColumns, Threads = 256;
        var kind = reader.Wide ? ScalarKind.Double : ScalarKind.Float;
        var k = new KernelBuilder(DecodePairName(reader, shape), Threads);
        var (x, gate, up, y) = (k.Buffer("x"), k.Buffer("gate"), k.Buffer("up"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var activation = k.PushInt("kind");
        var rowsOf = ProductRows.Of(k, m, false);
        var xs = k.Shared("xs", chunk * xStride);
        var gs = k.SharedWords("gs", Columns * stride);
        var us = k.SharedWords("us", Columns * stride);
        var tables = reader.Tables(k, k.LocalX, Threads);
        var tid = k.LocalX;
        var (tx, ty) = (tid & (Columns - 1), tid >> 6);
        var (m0, n0) = (k.GroupY * rows, k.GroupX * Columns);
        var (gateSums, gateParts, upSums, upParts) = (new Var[tm], new Var[tm], new Var[tm], new Var[tm]);
        for (int i = 0; i < tm; i++)
        {
            (gateSums[i], gateParts[i]) = (k.Local(k.Constant(kind, 0L)), k.Local(kind));
            (upSums[i], upParts[i]) = (k.Local(k.Constant(kind, 0L)), k.Local(kind));
        }

        // A weight's 64 pattern blocks of `block` as stored (DecodeTile's staging): consecutive invocations along a block's words.
        void Stage(Buf w, SharedWords staged, Val block) => k.For(tid, k.Int(Columns * blockWords), Threads, l =>
        {
            var (c, j) = (l / blockWords, l % blockWords);
            var row = n0 + c;
            var word = k.Local(k.UInt(0));
            k.If(row < n, () =>
            {
                var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                var (first, last) = (start >> 2, (start + k.UInt((uint)(patternBytes - 1))) >> 2);
                var shift = (start & k.UInt(3u)) << 3;
                var low = w.UInt(first + j.ToUInt()).ShiftRight(shift);
                var high = (w.UInt(k.Min(first + j.ToUInt() + k.UInt(1), last)) << 1).ShiftLeft(k.UInt(31) - shift);
                word.V = low | high;
            });
            staged[c * stride + j] = word.V;
        });

        rowsOf.Body(m0, () =>
        {
            k.For(k.Int(0), depth / pattern, 1, block =>
            {
                Stage(gate, gs, block);
                Stage(up, us, block);
                for (int s = 0; s < pattern / chunk; s++)
                {
                    int at = s * chunk;
                    k.For(tid, k.Int(rows * chunk), Threads, l =>
                    {
                        var (r, kk) = (l / chunk, l % chunk);
                        var value = k.Local(0f);
                        k.If(m0 + r < rowsOf.Count, () => value.V = x[rowsOf.Row(m0 + r) * depth + block * pattern + at + kk]);
                        xs[kk * xStride + r] = value.V;
                    });
                    k.Barrier();
                    for (int i = 0; i < tm; i++)
                    {
                        gateParts[i].V = k.Constant(kind, 0L);
                        upParts[i].V = k.Constant(kind, 0L);
                    }

                    var gateBlock = new DescribedBlock(reader, new DescribedWords(k, i => gs[i], tx * stride), tables);
                    var upBlock = new DescribedBlock(reader, new DescribedWords(k, i => us[i], tx * stride), tables);
                    for (int u = at; u < at + chunk; u++)
                    {
                        var (vg, vu) = (gateBlock.Value(u), upBlock.Value(u));
                        var first = (u - at) * xStride + ty * tm;
                        for (int i = 0; i < tm; i++)
                        {
                            var a = xs[first + i];
                            var wide = kind == ScalarKind.Float ? a : k.Convert(a, kind);
                            gateParts[i].V = k.Fma(wide, vg, gateParts[i].V);
                            upParts[i].V = k.Fma(wide, vu, upParts[i].V);
                        }
                    }

                    for (int i = 0; i < tm; i++)
                    {
                        gateSums[i].V = k.AddRounded(gateSums[i].V, gateParts[i].V);
                        upSums[i].V = k.AddRounded(upSums[i].V, upParts[i].V);
                    }

                    k.Barrier();                                              // the chunk is read before the next is staged
                }
            });

            // Each output's act(gate) · up, gated_activation's instructions on the two sums as the products would store them.
            for (int i = 0; i < tm; i++)
            {
                var (r, c) = (m0 + ty * tm + i, n0 + tx);
                var (gateSum, upSum) = (gateSums[i], upSums[i]);
                k.If((r < rowsOf.Count) & (c < n), () =>
                {
                    var g = kind == ScalarKind.Float ? gateSum.V : k.Convert(gateSum.V, ScalarKind.Float);
                    var v = kind == ScalarKind.Float ? upSum.V : k.Convert(upSum.V, ScalarKind.Float);
                    var (value, _) = Activation(k, g, activation, slope: false);
                    var (upValue, _) = UpSide(k, v, activation, slope: false);
                    y[rowsOf.Row(r) * n + c] = value.V * upValue.V;
                });
            }
        });

        return k.Build();
    }

    /// <summary>The cooperative_matrix2 int8 lane staged ahead's pair's kernel name.</summary>
    internal static string Coop2PipedPairName(VulkanReader reader, Coop2Spec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2p_g_s8_{reader.Description.KeyNumber:x8}_{Coop2Edge * spec.RowTiles}x{Coop2Edge}_t{spec.Threads}_d{reader.Narrow?.Digits ?? 0}");

    /// <summary>
    /// The cooperative_matrix2 int8 lane staged ahead's pair (see the file's header; one product's rows, one or two tiles of 64
    /// rows of x): Coop2PipedTile's bindings with the up's weight after the gate's (digits, scales, the sums where the type
    /// has minimums, the gate's weight, the up's weight, hidden) and its push constants with kind (gated_activation's) last.
    /// </summary>
    internal static SpirvKernel Coop2PipedPair(VulkanReader reader, Coop2Spec spec)
    {
        var narrow = reader.Narrow is { Lanes: true } lanes ? lanes : throw new ArgumentException("No integer lane: " + (reader.NarrowReason ?? "its chunks, vectors or digits"), nameof(reader));
        if (spec.RowTiles is < 1 or > 2 || spec.Grouped)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "One or two tiles of 64 rows of x, of one product's rows.");
        }

        bool mins = reader.MinStep > 0;
        int digits = narrow.Digits, chunk = narrow.Chunk, parts = XDigitFormat.Block / chunk, runs = reader.PatternValues / XDigitFormat.Block;
        int chunks = runs * parts, threads = spec.Threads, pattern = reader.PatternValues, patternBytes = reader.PatternBytes;
        int blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1, tiles = spec.RowTiles, rows = Coop2Edge * tiles;
        const int Edge = Coop2Edge, BlockWords = XDigitFormat.Block / 4, Stride = BlockWords + CoopPadWords, Depth = XDigitFormat.Block;
        int scaleAt = digits * rows * Stride, sumAt = scaleAt + rows, xStage = sumAt + (mins ? rows * parts : 0);
        int wStages = runs == 1 ? 2 : 1, wAt = 2 * xStage, wWords = Edge * wStride, uAt = wAt + wStages * wWords;
        int xTotal = digits * rows * BlockWords, wTotal = Edge * blockWords;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2PipedPairName(reader, spec), threads);
        var (xDigits, xScales) = (k.Buffer("digits"), k.Buffer("scales"));
        var xSums = mins ? k.Buffer("sums") : null;
        var (w, wu, y) = (k.Buffer("gate"), k.Buffer("up"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, false);
        var split = KSplit.Of(k, depth / pattern, false);
        var activation = k.PushInt("kind");
        var stages = k.SharedWords("stages", Math.Max(uAt + wStages * wWords, 2 * Edge * Edge));
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, Depth, MatrixUse.A, MatrixComponent.SByte, scope), bType = k.MatrixType(Depth, Edge, MatrixUse.B, MatrixComponent.SByte, scope);
        uint intType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Int, scope), floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -narrow.Shift) / (digits == 2 ? 254f : 1f);

        // The per-element functions, Coop2PipedTile's over the staged words of the current stages (a weight's stage, and x's
        // stage for the factors, passed as operands: the gate's and the up's stages read by the same functions).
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
                    if (block.ScaleProduct(at * chunk) is { } scale)
                    {
                        term = k.MulRounded(term, scale);
                    }

                    if (mins)
                    {
                        var shifted = k.MulRounded(block.MinProduct(at * chunk)!.Value, stages[p[4] + sumAt + row * parts + part].AsFloat());
                        term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
                    }

                    return term;
                });
            }
        }

        uint zero = k.MatrixFilled(intType, k.Int(0)), zeroB = k.MatrixFilled(bType, k.Constant(ScalarKind.SByte, 0L));
        uint radix = digits > 1 ? k.MatrixFilled(intType, k.Int(254)) : 0;
        var (gateSums, upSums) = (new uint[tiles], new uint[tiles]);
        for (int t = 0; t < tiles; t++)
        {
            gateSums[t] = k.MatrixLocal(floatType);
            k.MatrixSet(gateSums[t], k.MatrixFilled(floatType, k.Float(0f)));
            upSums[t] = k.MatrixLocal(floatType);
            k.MatrixSet(upSums[t], k.MatrixFilled(floatType, k.Float(0f)));
        }

        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * rows, k.GroupX * Edge);
        var xRegs = Registers(k, (xTotal + threads - 1) / threads, k.UInt(0));
        var scaleRegs = Registers(k, (rows + threads - 1) / threads, k.Float(0f));
        var sumRegs = Registers(k, mins ? scaleRegs.Length * parts : 0, k.Float(0f));
        var wRegs = Registers(k, (wTotal + threads - 1) / threads, k.UInt(0));
        var uRegs = Registers(k, (wTotal + threads - 1) / threads, k.UInt(0));

        // x's digits of the step at value `at` of k and its rows' scales (and chunk sums) into the registers (zeros past m).
        void LoadX(Val at)
        {
            for (int p = 0; p < xRegs.Length; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (d, r, j) = (l / (rows * BlockWords), (l / BlockWords) % rows, l % BlockWords);
                xRegs[p].V = k.UInt(0);
                k.If(Inside(k, tid, p, threads, xTotal) & (m0 + r < rowsOf.Count), () => xRegs[pp].V = xDigits.UInt(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 4 + j));
            }

            for (int p = 0; p < scaleRegs.Length; p++)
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
        }

        // The registers into x's stage at word `stage`: the digits as loaded, each row's scale times the unshift, and with
        // minimums its scale times each chunk sum.
        void StoreX(Val stage)
        {
            for (int p = 0; p < xRegs.Length; p++)
            {
                int pp = p;
                var l = tid + p * threads;
                var (d, r, j) = (l / (rows * BlockWords), (l / BlockWords) % rows, l % BlockWords);
                k.If(Inside(k, tid, p, threads, xTotal), () => stages[stage + (d * rows + r) * Stride + j] = xRegs[pp].V);
            }

            for (int p = 0; p < scaleRegs.Length; p++)
            {
                int pp = p;
                var r = tid + p * threads;
                k.If(Inside(k, tid, p, threads, rows), () =>
                {
                    stages[stage + scaleAt + r] = k.MulRounded(scaleRegs[pp].V, k.Float(unshift));
                    for (int part = 0; part < (mins ? parts : 0); part++)
                    {
                        stages[stage + sumAt + r * parts + part] = k.MulRounded(scaleRegs[pp].V, sumRegs[pp * parts + part].V);
                    }
                });
            }
        }

        void LoadW(Val block)
        {
            LoadBlocks(k, wRegs, tid, threads, blockWords, n0, n, rowBytes, block, patternBytes, w);
            LoadBlocks(k, uRegs, tid, threads, blockWords, n0, n, rowBytes, block, patternBytes, wu);
        }

        // Both weights' registers into their stages (the gate's at `stage`, the up's as far past uAt).
        void StoreW(Val stage)
        {
            StoreBlocks(k, wRegs, tid, threads, blockWords, wStride, stage, stages);
            StoreBlocks(k, uRegs, tid, threads, blockWords, wStride, stage + (uAt - wAt), stages);
        }

        // The matrices over the step of run `s` of a pattern block: x's stage at word `xStage0`, the gate's at `wStage0` (the
        // up's as far past uAt); A loaded once for both weights, each sum as Coop2PipedTile adds it.
        void Products(Val xStage0, Val wStage0, int s)
        {
            var uStage0 = wStage0 + (uAt - wAt);
            uint bGate = k.MatrixPerElement(bType, zeroB, decode[s], wStage0.Id), bUp = k.MatrixPerElement(bType, zeroB, decode[s], uStage0.Id);
            for (int t = 0; t < tiles; t++)
            {
                var a = new uint[digits];
                for (int d = 0; d < digits; d++)
                {
                    a[d] = k.MatrixLoad(aType, stages, xStage0 + (d * rows + t * Edge) * Stride, Stride);
                }

                foreach (var (b, sums, at) in new[] { (bGate, gateSums, wStage0), (bUp, upSums, uStage0) })
                {
                    for (int part = 0; part < parts; part++)
                    {
                        uint bPart = parts > 1 ? k.MatrixPerElement(bType, b, halves[part]) : b;
                        uint? joined = null;
                        for (int d = 0; d < digits; d++)
                        {
                            uint product = k.MatrixProduct(intType, a[d], bPart, zero, signedComponents: true);
                            joined = joined is { } high ? k.MatrixSum(intType, k.MatrixTimes(intType, high, radix, integer: true), product, integer: true) : product;
                        }

                        uint floats = k.MatrixConvert(floatType, joined!.Value, ScalarKind.Int, ScalarKind.Float);
                        uint scaled = k.MatrixPerElement(floatType, floats, apply[t, s * parts + part], at.Id, xStage0.Id);
                        k.MatrixSet(sums[t], k.MatrixSum(floatType, k.MatrixValue(sums[t], floatType), scaled));
                    }
                }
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
                for (int s = 0; s < runs; s++)
                {
                    var half = (index * runs + s) & 1;
                    bool last = s == runs - 1;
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
                        LoadX(block * pattern + Depth * (s + 1));
                    }

                    Products(half * xStage, wStage0, s);
                    if (last)
                    {
                        k.If(more, () =>
                        {
                            StoreX((half ^ 1) * xStage);
                            if (wStages == 2)
                            {
                                StoreW(((index + 1) & 1) * wWords + wAt);
                            }
                        });
                    }
                    else
                    {
                        StoreX((half ^ 1) * xStage);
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

            // Each tile's gate sums and up sums through the same workgroup words (the up's Edge² words on), then each output's
            // act(gate) · up by gated_activation's instructions, consecutive invocations along a row.
            for (int t = 0; t < tiles; t++)
            {
                if (t > 0)
                {
                    k.Barrier();                                              // the tile before is written out first
                }

                int first = t * Edge;
                k.MatrixStore(gateSums[t], floatType, stages, k.Int(0), Edge);
                k.MatrixStore(upSums[t], floatType, stages, k.Int(Edge * Edge), Edge);
                k.Barrier();
                k.For(tid, k.Int(Edge * Edge), threads, l =>
                {
                    var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                    if (first > 0)
                    {
                        r = r + first;
                    }

                    k.If((r < rowsOf.Count) & (c < n), () =>
                    {
                        var (value, _) = Activation(k, stages[l].AsFloat(), activation, slope: false);
                        var (upValue, _) = UpSide(k, stages[l + Edge * Edge].AsFloat(), activation, slope: false);
                        y[split.Row(rowsOf.Row(r), m) * n + c] = value.V * upValue.V;
                    });
                });
            }
        });

        return k.Build();
    }

    /// <summary>The cooperative_matrix2 float16 lane staged ahead's pair's kernel name.</summary>
    internal static string Coop2HalfPipedPairName(VulkanReader reader, Coop2HalfSpec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2p_g_h_{reader.Description.KeyNumber:x8}_{Coop2Edge}x{Coop2Edge}_t{spec.Threads}_x{reader.Half?.XTerms ?? 0}_d{reader.Half?.Depth ?? 0}");

    /// <summary>
    /// The cooperative_matrix2 float16 lane staged ahead's pair (see the file's header): Coop2HalfPipedTile's bindings with the
    /// up's weight after the gate's (terms, scales, the gate's weight, the up's weight, hidden) and its push constants with
    /// kind (gated_activation's) last.
    /// </summary>
    internal static SpirvKernel Coop2HalfPipedPair(VulkanReader reader, Coop2HalfSpec spec)
    {
        var half = reader.Half ?? throw new ArgumentException("No float16 reading of the description.", nameof(reader));
        int step = half.Depth, steps = reader.PatternValues / step, terms = half.XTerms, threads = spec.Threads, pattern = reader.PatternValues;
        int patternBytes = reader.PatternBytes, blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1;
        int stepWords = step / 2, xStride = stepWords + CoopPadWords;
        const int Edge = Coop2Edge;
        int xStage = terms * Edge * xStride, wStages = steps == 1 ? 2 : 1, wAt = 2 * xStage, wWords = Edge * wStride, uAt = wAt + wStages * wWords;
        int xTotal = terms * Edge * stepWords, wTotal = Edge * blockWords;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2HalfPipedPairName(reader, spec), threads);
        var (xTerms, xScales) = (k.Buffer("terms"), k.Buffer("scales"));
        var (w, wu, y) = (k.Buffer("gate"), k.Buffer("up"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowWords = k.PushInt("row_words");
        var rowsOf = ProductRows.Of(k, m, false);
        var split = KSplit.Of(k, depth / pattern, false);
        var activation = k.PushInt("kind");
        var stages = k.SharedWords("stages", Math.Max(uAt + wStages * wWords, 2 * Edge * Edge));
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, step, MatrixUse.A, MatrixComponent.Half, scope), bType = k.MatrixType(step, Edge, MatrixUse.B, MatrixComponent.Half, scope);
        uint floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -reader.Narrow!.Shift);

        // The per-element functions, Coop2HalfPipedTile's over a weight's current stage (its first word passed as an operand).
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
        uint gateSums = k.MatrixLocal(floatType), gateBlock = k.MatrixLocal(floatType), upSums = k.MatrixLocal(floatType), upBlock = k.MatrixLocal(floatType);
        k.MatrixSet(gateSums, zero);
        k.MatrixSet(upSums, zero);
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);
        var xRegs = Registers(k, (xTotal + threads - 1) / threads, k.UInt(0));
        var wRegs = Registers(k, (wTotal + threads - 1) / threads, k.UInt(0));
        var uRegs = Registers(k, (wTotal + threads - 1) / threads, k.UInt(0));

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

        void LoadW(Val block)
        {
            LoadBlocks(k, wRegs, tid, threads, blockWords, n0, n, rowBytes, block, patternBytes, w);
            LoadBlocks(k, uRegs, tid, threads, blockWords, n0, n, rowBytes, block, patternBytes, wu);
        }

        // Both weights' registers into their stages (the gate's at `stage`, the up's as far past uAt).
        void StoreW(Val stage)
        {
            StoreBlocks(k, wRegs, tid, threads, blockWords, wStride, stage, stages);
            StoreBlocks(k, uRegs, tid, threads, blockWords, wStride, stage + (uAt - wAt), stages);
        }

        // The matrices over step `s` of a pattern block (x's stage at word `xStage0`, the gate's at `wStage0`, the up's as far
        // past uAt): each term's A loaded once for both weights, each block sum and sum as Coop2HalfPipedTile adds it.
        void Products(Val xStage0, Val wStage0, int s)
        {
            var uStage0 = wStage0 + (uAt - wAt);
            if (s == 0)
            {
                k.MatrixSet(gateBlock, zero);
                k.MatrixSet(upBlock, zero);
            }

            uint bGate = k.MatrixPerElement(bType, zeroB, decode[s], wStage0.Id), bUp = k.MatrixPerElement(bType, zeroB, decode[s], uStage0.Id);
            for (int q = terms - 1; q >= 0; q--)                              // the smallest term first
            {
                uint a = k.MatrixLoad(aType, stages, xStage0 + q * Edge * xStride, xStride);
                k.MatrixSet(gateBlock, k.MatrixProduct(floatType, a, bGate, k.MatrixValue(gateBlock, floatType)));
                k.MatrixSet(upBlock, k.MatrixProduct(floatType, a, bUp, k.MatrixValue(upBlock, floatType)));
            }

            if (s == steps - 1)
            {
                uint scaledGate = k.MatrixPerElement(floatType, k.MatrixValue(gateBlock, floatType), apply, wStage0.Id);
                k.MatrixSet(gateSums, k.MatrixSum(floatType, k.MatrixValue(gateSums, floatType), scaledGate));
                uint scaledUp = k.MatrixPerElement(floatType, k.MatrixValue(upBlock, floatType), apply, uStage0.Id);
                k.MatrixSet(upSums, k.MatrixSum(floatType, k.MatrixValue(upSums, floatType), scaledUp));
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

            // Both sums through the same workgroup words (the up's Edge² words on), each row's power of two undone as the lane's
            // epilogue undoes it, then act(gate) · up by gated_activation's instructions, consecutive invocations along a row.
            k.MatrixStore(gateSums, floatType, stages, k.Int(0), Edge);
            k.MatrixStore(upSums, floatType, stages, k.Int(Edge * Edge), Edge);
            k.Barrier();
            k.For(tid, k.Int(Edge * Edge), threads, l =>
            {
                var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                k.If((r < rowsOf.Count) & (c < n), () =>
                {
                    var row = rowsOf.Row(r);
                    var (value, _) = Activation(k, stages[l].AsFloat() / xScales[row], activation, slope: false);
                    var (upValue, _) = UpSide(k, stages[l + Edge * Edge].AsFloat() / xScales[row], activation, slope: false);
                    y[split.Row(row, m) * n + c] = value.V * upValue.V;
                });
            });
        });

        return k.Build();
    }
}
