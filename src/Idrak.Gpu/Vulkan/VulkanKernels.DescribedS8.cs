// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// An int8-matrix lane's kernel (<see cref="VulkanKernels.S8Tile"/>): the reported int8 matrix shape (int32 sums), the
/// workgroup width, and whether it computes one expert's rows (<see cref="VulkanKernels.ProductRows"/>).
/// </summary>
internal readonly record struct S8Spec(VulkanKernels.CoopShape Shape, int Width, bool Grouped = false);

// The int8-matrix lane of the prompt products (VulkanBackend.Described.Prompt.cs), on the device's matrix units (KHR
// cooperative matrices of signed 8-bit operands and int32 sums, subgroup scope), for a type whose codes are their own int8s
// as stored (VulkanReader.CodeBytes: the int8 reading's identity map at Shift 0, each run of 32 values' codes 32 bytes in a
// row) and whose factors hold over each block of 32 values (NarrowReading.Chunk 32): y [m, n] = x [m, k] · Wᵀ, x as the int8
// digits its gate asks for (XDigitFormat, written once a call by the digit kernel). A workgroup computes 64 rows of x by 64
// rows of W as four 32 × 32 subgroup blocks (any number of subgroups takes them in rounds). k a block of 32 values a step:
// x's digits staged as they are written (A, row-major), W's 32 code bytes of each row staged as stored (B, a row of W a
// column: no wider copy of a weight anywhere), each row of x's factors staged beside them (its block scale; with minimums,
// its scale times its chunk sum); each digit's products into an int32 matrix of its own, the digits joined as
// 254 · s₁ + s₂ (int32), the join made float32 and stored to workgroup memory, where each output adds it times x's block
// scale (over 254 for two digits) and W's scales' product (less, or plus where the minimums are added, W's minimums'
// product times x's scale and chunk sum) into its float32 sum in registers. W's factors are never held in memory: each
// invocation reads its outputs' columns' (one, or two where the workgroup is narrower than 64) from their stored blocks
// and makes them float32 in registers (DescribedBlock.ScaleProduct, MinProduct), as the products of the block are made.
// Rows past m and n are zeros, staged so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>The int8-matrix lane's kernel name.</summary>
    internal static string S8TileName(VulkanReader reader, S8Spec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_s8_{reader.Description.KeyNumber:x8}_m{spec.Shape.M}n{spec.Shape.N}k{spec.Shape.K}_w{spec.Width}_d{reader.Narrow?.Digits ?? 0}{(spec.Grouped ? "_experts" : "")}");

    /// <summary>
    /// The int8-matrix lane of a reader whose codes are their own int8s as stored (<see cref="VulkanReader.CodeBytes"/>) and
    /// whose factors hold over each block of 32 values. Bindings digits, scales (sums where the description has minimums), w,
    /// y (offsets grouped); push constants m (grouped: x's rows, its digits' planes), n, k, the row's bytes, then the pattern
    /// blocks a split of k takes (KSplit: the grid's z, y a plane a split; grouped: the expert instead).
    /// </summary>
    internal static SpirvKernel S8Tile(VulkanReader reader, S8Spec spec)
    {
        var narrow = reader.Narrow is { Lanes: true, Chunk: XDigitFormat.Block } lanes && reader.CodeBytes is not null ? lanes
            : throw new ArgumentException("Not codes that are their own int8s as stored, with factors over blocks of 32.", nameof(reader));
        var (M, N, K) = (spec.Shape.M, spec.Shape.N, spec.Shape.K);
        if (!CoopShapeUsable(spec.Shape) || spec.Width < 32 || (spec.Width & (spec.Width - 1)) != 0 || spec.Width > CoopBlock * CoopBlock)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "A usable shape and a power-of-two width of at least 32.");
        }

        var codeBytes = reader.CodeBytes!;
        bool mins = reader.MinStep > 0;
        int digits = narrow.Digits, tm = 32 / M, tn = 32 / N, width = spec.Width, pattern = reader.PatternValues, patternBytes = reader.PatternBytes;
        const int Edge = CoopBlock, BlockWords = XDigitFormat.Block / 4, Stride = BlockWords + CoopPadWords;
        int each = Edge * Edge / width;
        var k = new KernelBuilder(S8TileName(reader, spec), width);
        var (xDigits, xScales) = (k.Buffer("digits"), k.Buffer("scales"));
        var xSums = mins ? k.Buffer("sums") : null;
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, spec.Grouped);
        var split = KSplit.Of(k, depth / pattern, spec.Grouped);
        var xd = k.SharedWords("xd", digits * Edge * Stride);
        var ws = k.SharedWords("ws", Edge * Stride);
        var staged = k.Shared("staged", Edge * Edge);
        var xsc = k.Shared("xsc", Edge);
        var xsum = mins ? k.Shared("xsum", Edge) : null;
        var tables = reader.Tables(k, k.LocalX, width);
        uint aType = k.MatrixType(M, K, MatrixUse.A, MatrixComponent.SByte), bType = k.MatrixType(K, N, MatrixUse.B, MatrixComponent.SByte);
        uint intType = k.MatrixType(M, N, MatrixUse.Accumulator, MatrixComponent.Int), floatType = k.MatrixType(M, N, MatrixUse.Accumulator, MatrixComponent.Float);
        uint zero = k.MatrixFilled(intType, k.Int(0)), radix = digits > 1 ? k.MatrixFilled(intType, k.Int(254)) : 0;
        float unshift = digits == 2 ? 1f / 254f : 1f;
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);
        var outs = new Var[each];
        for (int e = 0; e < each; e++)
        {
            outs[e] = k.Local(0f);
        }

        // The columns of W an invocation's outputs fall in (output e's: e modulo their count), each W's factors in registers.
        int columns = Math.Max(1, Edge / width);
        var (wScale, wMin) = (new Var[columns], new Var[mins ? columns : 0]);
        for (int j = 0; j < columns; j++)
        {
            wScale[j] = k.Local(0f);
            if (mins)
            {
                wMin[j] = k.Local(0f);
            }
        }

        rowsOf.Body(m0, () =>
        {
            k.For(split.First, split.Last, 1, block =>
            {
                for (int s = 0; s < pattern / XDigitFormat.Block; s++)
                {
                    int run = s;
                    var at = block * pattern + XDigitFormat.Block * s;

                    // x's digits of the block (A: [digit][row][8 words]), its rows' scales (and scale times chunk sum).
                    k.For(tid, k.Int(digits * Edge * BlockWords), width, l =>
                    {
                        var (d, r, j) = (l / (Edge * BlockWords), (l / BlockWords) % Edge, l % BlockWords);
                        var value = k.Local(k.UInt(0));
                        k.If(m0 + r < rowsOf.Count, () => value.V = xDigits.UInt(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 4 + j));
                        xd[(d * Edge + r) * Stride + j] = value.V;
                    });
                    k.For(tid, k.Int(Edge), width, r =>
                    {
                        var (scale, sum) = (k.Local(0f), k.Local(0f));
                        k.If(m0 + r < rowsOf.Count, () =>
                        {
                            var at32 = rowsOf.Row(m0 + r) * (depth / XDigitFormat.Block) + at / XDigitFormat.Block;
                            scale.V = xScales[at32];
                            if (xSums is not null)
                            {
                                sum.V = xSums[at32];
                            }
                        });
                        xsc[r] = k.MulRounded(scale.V, k.Float(unshift));
                        if (xsum is not null)
                        {
                            xsum[r] = k.MulRounded(scale.V, sum.V);
                        }
                    });

                    // W's 32 code bytes of each row as stored (B: a row of W a column), joined from the storage's words.
                    k.For(tid, k.Int(Edge * BlockWords), width, l =>
                    {
                        var (c, j) = (l / BlockWords, l % BlockWords);
                        var row = n0 + c;
                        var word = k.Local(k.UInt(0));
                        k.If(row < n, () =>
                        {
                            var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes) + k.UInt((uint)codeBytes[run]);
                            var (first, last) = (start >> 2, (start + k.UInt(XDigitFormat.Block - 1)) >> 2);
                            var shift = (start & k.UInt(3u)) << 3;
                            var low = w.UInt(first + j.ToUInt()).ShiftRight(shift);
                            var high = (w.UInt(k.Min(first + j.ToUInt() + k.UInt(1), last)) << 1).ShiftLeft(k.UInt(31) - shift);
                            word.V = low | high;
                        });
                        ws[c * Stride + j] = word.V;
                    });

                    // W's factors of the block for this invocation's columns, each read from its row's stored block in registers.
                    for (int j = 0; j < columns; j++)
                    {
                        var row = n0 + ((tid + j * width) & (Edge - 1));
                        var (scale, min) = (wScale[j], mins ? wMin[j] : null);
                        k.If(row < n, () =>
                        {
                            var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                            var words = new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(patternBytes - 1))) >> 2).AsInt());
                            var decoded = new DescribedBlock(reader, words, tables);
                            scale.V = decoded.ScaleProduct(XDigitFormat.Block * run) ?? k.Float(1f);
                            if (min is not null)
                            {
                                min.V = decoded.MinProduct(XDigitFormat.Block * run)!.Value;
                            }
                        });
                    }

                    k.Barrier();

                    // Each subgroup's 32 × 32 block: each digit's int32 products, joined, made float32, stored.
                    var rounds = (4 + k.NumSubgroups - 1) / k.NumSubgroups;
                    k.For(k.Int(0), rounds, 1, round =>
                    {
                        var sub = round * k.NumSubgroups + k.SubgroupId;
                        var place = k.Min(sub, k.Int(3));
                        var (subRow, subCol) = ((place >> 1) * 32, (place & 1) * 32);
                        k.If(sub < 4, () =>
                        {
                            for (int i = 0; i < tm; i++)
                            {
                                for (int j = 0; j < tn; j++)
                                {
                                    uint? joined = null;
                                    for (int d = 0; d < digits; d++)
                                    {
                                        uint sum = zero;
                                        for (int kq = 0; kq < XDigitFormat.Block; kq += K)
                                        {
                                            uint a = k.MatrixLoad(aType, xd, (d * Edge + subRow + i * M) * Stride + kq / 4, Stride);
                                            uint b = k.MatrixLoad(bType, ws, (subCol + j * N) * Stride + kq / 4, Stride, columnMajor: true);
                                            sum = k.MatrixProduct(intType, a, b, sum, signedComponents: true);
                                        }

                                        joined = joined is { } high ? k.MatrixSum(intType, k.MatrixTimes(intType, high, radix, integer: true), sum, integer: true) : sum;
                                    }

                                    uint floats = k.MatrixConvert(floatType, joined!.Value, ScalarKind.Int, ScalarKind.Float);
                                    k.MatrixStoreValue(floats, staged, (subRow + i * M) * Edge + subCol + j * N, Edge);
                                }
                            }
                        });
                    });
                    k.Barrier();

                    // Each output's block: the join times the row's and the column's factors, into its sum.
                    for (int e = 0; e < each; e++)
                    {
                        var l = tid + e * width;
                        var r = l >> 6;
                        var term = k.MulRounded(k.MulRounded(staged[l], xsc[r]), wScale[e % columns].V);
                        if (xsum is not null)
                        {
                            var shifted = k.MulRounded(wMin[e % columns].V, xsum[r]);
                            term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
                        }

                        outs[e].V = k.AddRounded(outs[e].V, term);
                    }

                    k.Barrier();                                              // the block is read before the next is staged
                }
            });

            // The outputs, consecutive invocations along a row.
            for (int e = 0; e < each; e++)
            {
                var l = tid + e * width;
                var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                var sum = outs[e];
                k.If((r < rowsOf.Count) & (c < n), () => y[split.Row(rowsOf.Row(r), m) * n + c] = sum.V);
            }
        });

        return k.Build();
    }
}
