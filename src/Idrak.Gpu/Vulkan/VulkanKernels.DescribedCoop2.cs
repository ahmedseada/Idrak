// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A cooperative_matrix2 int8 lane's kernel (<see cref="VulkanKernels.Coop2Tile"/>): the workgroup's invocations (the
/// reported flexible int8 shape's), and whether it computes one expert's rows (<see cref="VulkanKernels.ProductRows"/>).
/// </summary>
internal readonly record struct Coop2Spec(int Threads, bool Grouped = false);

// The cooperative_matrix2 int8 lane of the prompt products (VulkanBackend.Described.Prompt.cs), on the device's matrix
// units at workgroup scope (NV cooperative_matrix2: the workgroup holds each matrix, signed 8-bit operands and int32 sums),
// for a type whose codes read as int8s the integer lanes take (VulkanReader.Narrow { Lanes: true }) but are not their own
// int8s as stored (those take the int8-matrix lane): y [m, n] = x [m, k] · Wᵀ, x as the int8 digits its gate asks for
// (XDigitFormat, written once a call by the digit kernel). A workgroup computes 64 rows of x by 64 rows of W. k a pattern
// block a step: W's 64 blocks staged as stored (as the decode tile stages them: no wider copy of a weight anywhere) with
// each row's factors of every chunk beside them (read from its stored block in registers), then a block of 32 values of x
// at a time (its digits as written, A; its rows' scales and chunk sums). B (32 values of k by W's 64 rows) is made in
// registers by a per-element function: element (r, c) the int8 of value r of the block's run of 32 in W row c, read from
// the staged words at that run-time position (DescribedBlock.Int8At: nothing widened in memory); where the factors change
// every 16 values each half of B is kept apart (the other half zeros). Each digit's products into an int32 matrix, the
// digits joined 254 · s₁ + s₂, made float32, and a per-element function multiplies each element by its row's x scale
// (over 254 for two digits) and its column's scales' product (less, or plus where the minimums are added, its minimums'
// product times x's scale and chunk sum), added into the float32 sums: the factors applied in registers, no round trip
// through workgroup memory. Rows past m and n are zeros, staged so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>Rows of x and of W a cooperative_matrix2 int8 workgroup computes.</summary>
    internal const int Coop2Edge = 64;

    /// <summary>The cooperative_matrix2 int8 lane's kernel name.</summary>
    internal static string Coop2TileName(VulkanReader reader, Coop2Spec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2_s8_{reader.Description.KeyNumber:x8}_{Coop2Edge}x{Coop2Edge}_t{spec.Threads}_d{reader.Narrow?.Digits ?? 0}{(spec.Grouped ? "_experts" : "")}");

    /// <summary>
    /// The cooperative_matrix2 int8 lane of a reader with an int8 reading the integer lanes take. Bindings digits, scales
    /// (sums where the description has minimums), w, y (offsets grouped); push constants m (grouped: x's rows, its digits'
    /// planes), n, k, the row's bytes (grouped: the expert).
    /// </summary>
    internal static SpirvKernel Coop2Tile(VulkanReader reader, Coop2Spec spec)
    {
        var narrow = reader.Narrow is { Lanes: true } lanes ? lanes : throw new ArgumentException("No integer lane: " + (reader.NarrowReason ?? "its chunks, vectors or digits"), nameof(reader));
        bool mins = reader.MinStep > 0;
        int digits = narrow.Digits, chunk = narrow.Chunk, parts = XDigitFormat.Block / chunk, runs = reader.PatternValues / XDigitFormat.Block;
        int chunks = runs * parts, threads = spec.Threads, pattern = reader.PatternValues, patternBytes = reader.PatternBytes;
        int blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1;
        const int Edge = Coop2Edge, BlockWords = XDigitFormat.Block / 4, Stride = BlockWords + CoopPadWords, Depth = XDigitFormat.Block;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2TileName(reader, spec), threads);
        var (xDigits, xScales) = (k.Buffer("digits"), k.Buffer("scales"));
        var xSums = mins ? k.Buffer("sums") : null;
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, spec.Grouped);
        var xd = k.SharedWords("xd", digits * Edge * Stride);
        var ws = k.SharedWords("ws", Edge * wStride);
        var staged = k.Shared("staged", Edge * Edge);
        var xsc = k.Shared("xsc", Edge);
        var wsc = k.Shared("wsc", Edge * chunks);
        var xsum = mins ? k.Shared("xsum", Edge * parts) : null;
        var wmin = mins ? k.Shared("wmin", Edge * chunks) : null;
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, Depth, MatrixUse.A, MatrixComponent.SByte, scope), bType = k.MatrixType(Depth, Edge, MatrixUse.B, MatrixComponent.SByte, scope);
        uint intType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Int, scope), floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -narrow.Shift) / (digits == 2 ? 254f : 1f);

        // The per-element functions: B's int8s of each run (read at the run-time position), each half of B where the factors
        // change every 16 values, and each chunk's factors applied to its float32 products.
        ScalarKind[] byteElement = [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.SByte], floatElement = [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float];
        var decode = new uint[runs];
        for (int s = 0; s < runs; s++)
        {
            int run = s;
            decode[s] = k.Function(ScalarKind.SByte, byteElement, p =>
            {
                var block = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], (p[1] * wStride).AsInt()), tables, places);
                return k.Convert(block.Int8At(p[0] + Depth * run)!.Value.Code, ScalarKind.SByte);
            });
        }

        var halves = new uint[parts > 1 ? parts : 0];
        for (int part = 0; part < halves.Length; part++)
        {
            int half = part;
            halves[part] = k.Function(ScalarKind.SByte, byteElement, p => k.Select((p[0] / chunk).Eq(half), p[2], k.Constant(ScalarKind.SByte, 0L)));
        }

        var apply = new uint[chunks];
        for (int c = 0; c < chunks; c++)
        {
            int at = c, part = c % parts;
            apply[c] = k.Function(ScalarKind.Float, floatElement, p =>
            {
                var (row, column) = (p[0], p[1]);
                var term = k.MulRounded(k.MulRounded(p[2], xsc[row]), wsc[column * chunks + at]);
                if (wmin is not null)
                {
                    var shifted = k.MulRounded(wmin[column * chunks + at], xsum![row * parts + part]);
                    term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
                }

                return term;
            });
        }

        uint zero = k.MatrixFilled(intType, k.Int(0)), zeroB = k.MatrixFilled(bType, k.Constant(ScalarKind.SByte, 0L));
        uint radix = digits > 1 ? k.MatrixFilled(intType, k.Int(254)) : 0;
        uint sums = k.MatrixLocal(floatType);
        k.MatrixSet(sums, k.MatrixFilled(floatType, k.Float(0f)));
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);

        rowsOf.Body(m0, () =>
        {
            k.For(k.Int(0), depth / pattern, 1, block =>
            {
                // W's 64 pattern blocks as stored, and each row's factors of every chunk read from its stored block.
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
                k.For(tid, k.Int(Edge), threads, c =>
                {
                    var row = n0 + c;
                    var scale = new Var[chunks];
                    var min = new Var[mins ? chunks : 0];
                    for (int q = 0; q < chunks; q++)
                    {
                        scale[q] = k.Local(0f);
                        if (mins)
                        {
                            min[q] = k.Local(0f);
                        }
                    }

                    k.If(row < n, () =>
                    {
                        var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                        var words = new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(patternBytes - 1))) >> 2).AsInt());
                        var decoded = new DescribedBlock(reader, words, tables);
                        for (int q = 0; q < chunks; q++)
                        {
                            scale[q].V = decoded.ScaleProduct(q * chunk) ?? k.Float(1f);
                            if (mins)
                            {
                                min[q].V = decoded.MinProduct(q * chunk)!.Value;
                            }
                        }
                    });
                    for (int q = 0; q < chunks; q++)
                    {
                        wsc[c * chunks + q] = scale[q].V;
                        if (wmin is not null)
                        {
                            wmin[c * chunks + q] = min[q].V;
                        }
                    }
                });

                for (int s = 0; s < runs; s++)
                {
                    var at = block * pattern + Depth * s;

                    // x's digits of the run (A: [digit][row][8 words]), its rows' scales (and scale times chunk sum).
                    k.For(tid, k.Int(digits * Edge * BlockWords), threads, l =>
                    {
                        var (d, r, j) = (l / (Edge * BlockWords), (l / BlockWords) % Edge, l % BlockWords);
                        var value = k.Local(k.UInt(0));
                        k.If(m0 + r < rowsOf.Count, () => value.V = xDigits.UInt(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 4 + j));
                        xd[(d * Edge + r) * Stride + j] = value.V;
                    });
                    k.For(tid, k.Int(Edge), threads, r =>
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

                    var a = new uint[digits];
                    for (int d = 0; d < digits; d++)
                    {
                        a[d] = k.MatrixLoad(aType, xd, k.Int(d * Edge * Stride), Stride);
                    }

                    uint b = k.MatrixPerElement(bType, zeroB, decode[s]);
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
                        uint scaled = k.MatrixPerElement(floatType, floats, apply[s * parts + part]);
                        k.MatrixSet(sums, k.MatrixSum(floatType, k.MatrixValue(sums, floatType), scaled));
                    }

                    k.Barrier();                                              // the run is read before the next is staged
                }
            });

            // The outputs through workgroup memory, consecutive invocations along a row.
            k.MatrixStoreValue(k.MatrixValue(sums, floatType), staged, k.Int(0), Edge);
            k.Barrier();
            k.For(tid, k.Int(Edge * Edge), threads, l =>
            {
                var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                k.If((r < rowsOf.Count) & (c < n), () => y[rowsOf.Row(r) * n + c] = staged[l]);
            });
        });

        return k.Build();
    }
}
