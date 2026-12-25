// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A cooperative_matrix2 int8 lane's kernel (<see cref="VulkanKernels.Coop2Tile"/>): the workgroup's invocations (the
/// reported flexible int8 shape's), whether it computes one expert's rows (<see cref="VulkanKernels.ProductRows"/>), its
/// tiles of 64 rows of x (each with its own sums, every one over the same B: W's int8s made once for all of them), (the
/// lane staged ahead only, <see cref="VulkanKernels.Coop2PipedTile"/>) whether it reads x's digits and W's words 16 bytes at
/// a time where their words start on 16 bytes, and (with Quads, for a pattern block that is not whole 16-byte words)
/// whether it reads W's blocks by the 16-byte words that cover each, its words realigned in registers, and (with Quads over two
/// tiles of x's rows) its tiles of 64 rows of W: two, the wide form (x in one stage, two barriers a step).
/// </summary>
internal readonly record struct Coop2Spec(int Threads, bool Grouped = false, int RowTiles = 1, bool Quads = false, bool Covering = false, int ColumnTiles = 1);

// The cooperative_matrix2 int8 lane of the prompt products (VulkanBackend.Described.Prompt.cs), on the device's matrix
// units at workgroup scope (NV cooperative_matrix2: the workgroup holds each matrix, signed 8-bit operands and int32 sums),
// for a type whose codes read as int8s the integer lanes take (VulkanReader.Narrow { Lanes: true }; codes that are their own
// int8s as stored too, a candidate beside the int8-matrix lane): y [m, n] = x [m, k] · Wᵀ, x as the int8 digits its gate asks for
// (XDigitFormat, written once a call by the digit kernel). A workgroup computes 64 rows of x by 64 rows of W, or (RowTiles
// 2) two tiles of 64 rows of x by the same 64 rows of W. k a pattern block a step: W's 64 blocks staged as stored (as the
// decode tile stages them), then a block of 32 values
// of x at a time (its digits as written, A, a tile's at a time; its rows' scales and chunk sums). B (32 values of k by W's
// 64 rows) is made in registers by a per-element function, once a block of 32 for every tile of x: element (r, c) the
// int8 of value r of the block's run of 32 in W row c, read from the staged words at that run-time position
// (DescribedBlock.Int8At: B never staged); where the factors change every 16 values each half of B is kept apart
// (the other half zeros; each code's field read where the description places it, DescribedBlock.Int8InRun: one word a value
// where a run's fields are affine within words). Each digit's products into an int32 matrix, the digits joined 254 · s₁ + s₂, made float32, and a
// per-element function multiplies each element by its row's x scale (over 254 for two digits) and its column's scales'
// product (less, or plus where the minimums are added, its minimums' product times x's scale and chunk sum), added into
// the tile's float32 sums: W's factors read from the column's staged block and made float32 in registers by that function
// (DescribedBlock.ScaleProduct, MinProduct over the staged words), none staged decoded. Rows past m and n are zeros, staged
// so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>Rows of x and of W a cooperative_matrix2 int8 tile computes.</summary>
    internal const int Coop2Edge = 64;

    /// <summary>The cooperative_matrix2 int8 lane's kernel name.</summary>
    internal static string Coop2TileName(VulkanReader reader, Coop2Spec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2_s8_{reader.Description.KeyNumber:x8}_{Coop2Edge * spec.RowTiles}x{Coop2Edge}_t{spec.Threads}_d{reader.Narrow?.Digits ?? 0}{(spec.Grouped ? "_experts" : "")}");

    /// <summary>
    /// The cooperative_matrix2 int8 lane of a reader with an int8 reading the integer lanes take. Bindings digits, scales
    /// (sums where the description has minimums), w, y (offsets grouped); push constants m (grouped: x's rows, its digits'
    /// planes), n, k, the row's bytes, then the pattern blocks a split of k takes (KSplit: the grid's z, y a plane a split;
    /// grouped: the expert instead).
    /// </summary>
    internal static SpirvKernel Coop2Tile(VulkanReader reader, Coop2Spec spec)
    {
        var narrow = reader.Narrow is { Lanes: true } lanes ? lanes : throw new ArgumentException("No integer lane: " + (reader.NarrowReason ?? "its chunks, vectors or digits"), nameof(reader));
        if (spec.RowTiles is < 1 or > 2)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "One or two tiles of 64 rows of x.");
        }

        bool mins = reader.MinStep > 0;
        int digits = narrow.Digits, chunk = narrow.Chunk, parts = XDigitFormat.Block / chunk, runs = reader.PatternValues / XDigitFormat.Block;
        int chunks = runs * parts, threads = spec.Threads, pattern = reader.PatternValues, patternBytes = reader.PatternBytes;
        int blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1, tiles = spec.RowTiles, rows = Coop2Edge * tiles;
        const int Edge = Coop2Edge, BlockWords = XDigitFormat.Block / 4, Stride = BlockWords + CoopPadWords, Depth = XDigitFormat.Block;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2TileName(reader, spec), threads);
        var (xDigits, xScales) = (k.Buffer("digits"), k.Buffer("scales"));
        var xSums = mins ? k.Buffer("sums") : null;
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, spec.Grouped);
        var split = KSplit.Of(k, depth / pattern, spec.Grouped);
        var xd = k.SharedWords("xd", digits * rows * Stride);
        var ws = k.SharedWords("ws", Edge * wStride);
        var staged = k.Shared("staged", Edge * Edge);
        var xsc = k.Shared("xsc", rows);
        var xsum = mins ? k.Shared("xsum", rows * parts) : null;
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, Depth, MatrixUse.A, MatrixComponent.SByte, scope), bType = k.MatrixType(Depth, Edge, MatrixUse.B, MatrixComponent.SByte, scope);
        uint intType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Int, scope), floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -narrow.Shift) / (digits == 2 ? 254f : 1f);

        // The per-element functions: B's int8s of each run (read at the run-time position), each half of B where the factors
        // change every 16 values, and each chunk's factors applied to a tile's float32 products (W's read from the column's
        // staged block in registers; the tile's rows' x factors at its place).
        ScalarKind[] byteElement = [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.SByte], floatElement = [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float];
        var decode = new uint[runs];
        for (int s = 0; s < runs; s++)
        {
            int run = s;
            decode[s] = k.Function(ScalarKind.SByte, byteElement, p =>
            {
                var block = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], (p[1] * wStride).AsInt()), tables, places);
                return k.Convert(block.Int8InRun(p[0], Depth * run, Depth)!.Value.Code, ScalarKind.SByte);
            });
        }

        var halves = new uint[parts > 1 ? parts : 0];
        for (int part = 0; part < halves.Length; part++)
        {
            int half = part;
            halves[part] = k.Function(ScalarKind.SByte, byteElement, p => k.Select((p[0] / chunk).Eq(half), p[2], k.Constant(ScalarKind.SByte, 0L)));
        }

        var apply = new uint[tiles, chunks];
        for (int t = 0; t < tiles; t++)
        {
            for (int c = 0; c < chunks; c++)
            {
                int at = c, part = c % parts, first = t * Edge;
                apply[t, c] = k.Function(ScalarKind.Float, floatElement, p =>
                {
                    var (row, column) = (first == 0 ? p[0] : p[0] + first, p[1]);
                    var block = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], (column * wStride).AsInt()), tables);
                    var term = k.MulRounded(p[2], xsc[row]);
                    if (block.ScaleProduct(at * chunk) is { } scale)
                    {
                        term = k.MulRounded(term, scale);
                    }

                    if (xsum is not null)
                    {
                        var shifted = k.MulRounded(block.MinProduct(at * chunk)!.Value, xsum[row * parts + part]);
                        term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
                    }

                    return term;
                });
            }
        }

        uint zero = k.MatrixFilled(intType, k.Int(0)), zeroB = k.MatrixFilled(bType, k.Constant(ScalarKind.SByte, 0L));
        uint radix = digits > 1 ? k.MatrixFilled(intType, k.Int(254)) : 0;
        var sums = new uint[tiles];
        for (int t = 0; t < tiles; t++)
        {
            sums[t] = k.MatrixLocal(floatType);
            k.MatrixSet(sums[t], k.MatrixFilled(floatType, k.Float(0f)));
        }

        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * rows, k.GroupX * Edge);

        rowsOf.Body(m0, () =>
        {
            k.For(split.First, split.Last, 1, block =>
            {
                // W's 64 pattern blocks as stored.
                k.For(tid, k.Int(Edge * blockWords), threads, l =>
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
                    ws[c * wStride + j] = word.V;
                });
                for (int s = 0; s < runs; s++)
                {
                    var at = block * pattern + Depth * s;

                    // x's digits of the run (A: [digit][row][8 words], every tile's rows), its rows' scales (and scale
                    // times chunk sum).
                    k.For(tid, k.Int(digits * rows * BlockWords), threads, l =>
                    {
                        var (d, r, j) = (l / (rows * BlockWords), (l / BlockWords) % rows, l % BlockWords);
                        var value = k.Local(k.UInt(0));
                        k.If(m0 + r < rowsOf.Count, () => value.V = xDigits.UInt(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 4 + j));
                        xd[(d * rows + r) * Stride + j] = value.V;
                    });
                    k.For(tid, k.Int(rows), threads, r =>
                    {
                        var scale = k.Local(0f);
                        var sum = new Var[xsum is null ? 0 : parts];
                        for (int part = 0; part < sum.Length; part++)
                        {
                            sum[part] = k.Local(0f);
                        }

                        k.If(m0 + r < rowsOf.Count, () =>
                        {
                            var row = rowsOf.Row(m0 + r);
                            scale.V = xScales[row * (depth / Depth) + at / Depth];
                            for (int part = 0; part < sum.Length; part++)
                            {
                                sum[part].V = xSums![row * (depth / chunk) + at / chunk + part];
                            }
                        });
                        xsc[r] = k.MulRounded(scale.V, k.Float(unshift));
                        for (int part = 0; part < sum.Length; part++)
                        {
                            xsum![r * parts + part] = k.MulRounded(scale.V, sum[part].V);
                        }
                    });
                    k.Barrier();

                    uint b = k.MatrixPerElement(bType, zeroB, decode[s]);
                    for (int t = 0; t < tiles; t++)
                    {
                        var a = new uint[digits];
                        for (int d = 0; d < digits; d++)
                        {
                            a[d] = k.MatrixLoad(aType, xd, k.Int((d * rows + t * Edge) * Stride), Stride);
                        }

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
                            uint scaled = k.MatrixPerElement(floatType, floats, apply[t, s * parts + part]);
                            k.MatrixSet(sums[t], k.MatrixSum(floatType, k.MatrixValue(sums[t], floatType), scaled));
                        }
                    }

                    k.Barrier();                                              // the run is read before the next is staged
                }
            });

            // Each tile's outputs through workgroup memory, consecutive invocations along a row.
            for (int t = 0; t < tiles; t++)
            {
                if (t > 0)
                {
                    k.Barrier();                                              // the tile before is written out first
                }

                int first = t * Edge;
                k.MatrixStoreValue(k.MatrixValue(sums[t], floatType), staged, k.Int(0), Edge);
                k.Barrier();
                k.For(tid, k.Int(Edge * Edge), threads, l =>
                {
                    var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                    if (first > 0)
                    {
                        r = r + first;
                    }

                    k.If((r < rowsOf.Count) & (c < n), () => y[split.Row(rowsOf.Row(r), m) * n + c] = staged[l]);
                });
            }
        });

        return k.Build();
    }
}
