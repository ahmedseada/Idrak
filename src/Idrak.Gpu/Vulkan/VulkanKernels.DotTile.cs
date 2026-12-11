// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The integer-dot tile of the prompt products (VulkanBackend.Described.Prompt.cs: the lane where the type's codes read as
// exact int8s, VulkanReader.Narrow { Lanes: true }, and the device has integer dot products): y [m, n] = x [m, k] · Wᵀ with
// x as int8 digits in XDigitFormat (the digits the type's gate asks for, VulkanReader.Narrow.Digits; written once a call by
// the digit kernel), W as stored. A workgroup of 256 invocations computes 4 · TM rows of x by 64 rows of W, invocation
// (tx, ty) W row tx's outputs at x rows ty · TM to ty · TM + TM - 1. k a pattern block a step: W's 64 blocks staged as
// stored (as the decode tile stages them: their bytes in whole words, no wider copy of a weight anywhere), then x's digits,
// block scales (and chunk sums where the description has minimums) a block of 32 values at a time; each invocation reads
// its W row's codes of the block as int8s in registers (DescribedBlock.Int8), four to a word, and takes 4×8-bit packed dot
// products with x's digit words (the second digit's sum joined as 254 · s₁ + s₂ in int32), each chunk's factors after:
// the sum in float32 times x's block scale (over 254 for two digits) and 2^-Shift, times the scales' product, less (plus,
// where the minimums are added) the minimums' product times x's block scale and chunk sum, added to the output's float32
// sum a chunk. Rows past m and n are zeros, staged so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>The integer-dot tile's shapes: rows of x an invocation (4 invocations along x's rows, 64 along W's: 256 a workgroup).</summary>
    internal static readonly int[] DotTileRows = [8, 16];

    /// <summary>
    /// The integer-dot tile of a reader with an int8 reading (<see cref="VulkanReader.Narrow"/> whose <see cref="NarrowReading.Lanes"/>
    /// holds) in shape <paramref name="shape"/> (<see cref="DotTileRows"/>), x as <see cref="NarrowReading.Digits"/> int8 digits.
    /// Bindings digits, scales (sums where the description has minimums), w, y (offsets grouped); push constants m (grouped:
    /// x's rows, its digits' planes), n, k, the row's bytes, then the pattern blocks a split of k takes (KSplit: the grid's
    /// z, y a plane a split; grouped: the expert instead); <paramref name="grouped"/>: over one expert's rows
    /// (<see cref="ProductRows"/>).
    /// </summary>
    internal static SpirvKernel DotTile(VulkanReader reader, int shape, bool grouped = false)
    {
        var narrow = reader.Narrow is { Lanes: true } lanes ? lanes : throw new ArgumentException("No integer lane: " + (reader.NarrowReason ?? "its chunks, vectors or digits"), nameof(reader));
        bool mins = reader.MinStep > 0;
        int digits = narrow.Digits, tm = DotTileRows[shape], rows = 4 * tm, chunk = narrow.Chunk, stride = DecodeStride(reader);
        int pattern = reader.PatternValues, patternBytes = reader.PatternBytes, blockWords = (patternBytes + 3) / 4, parts = XDigitFormat.Block / chunk;
        const int Columns = DecodeTileColumns, Threads = 256, BlockWords = XDigitFormat.Block / 4;
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"described_dot_tile_{reader.Description.KeyNumber:x8}_{rows}x{Columns}_d{digits}{(grouped ? "_experts" : "")}"), Threads);
        var (xDigits, xScales) = (k.Buffer("digits"), k.Buffer("scales"));
        var xSums = mins ? k.Buffer("sums") : null;
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, grouped);
        var split = KSplit.Of(k, depth / pattern, grouped);
        var ws = k.SharedWords("ws", Columns * stride);
        var xd = k.SharedWords("xd", digits * rows * BlockWords);
        var xsc = k.Shared("xsc", rows);
        var xsum = mins ? k.Shared("xsum", rows * parts) : null;
        var tables = reader.Tables(k, k.LocalX, Threads);
        var tid = k.LocalX;
        var (tx, ty) = (tid & (Columns - 1), tid >> 6);
        var (m0, n0) = (k.GroupY * rows, k.GroupX * Columns);
        float unshift = MathF.ScaleB(1f, -narrow.Shift) / (digits == 2 ? 254f : 1f);
        var sums = new Var[tm];
        for (int i = 0; i < tm; i++)
        {
            sums[i] = k.Local(0f);
        }

        rowsOf.Body(m0, () =>
        {
        k.For(split.First, split.Last, 1, block =>
        {
            // W's 64 pattern blocks as stored (as the decode tile stages them).
            k.For(tid, k.Int(Columns * blockWords), Threads, l =>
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
                ws[c * stride + j] = word.V;
            });

            for (int s = 0; s < pattern / XDigitFormat.Block; s++)
            {
                var at = block * pattern + XDigitFormat.Block * s;

                // x's digits of the block's 32 values ([digit][row][8 words]), scales and chunk sums; zeros past m.
                k.For(tid, k.Int(digits * rows * BlockWords), Threads, l =>
                {
                    var (d, r, j) = (l / (rows * BlockWords), (l / BlockWords) % rows, l % BlockWords);
                    var value = k.Local(k.UInt(0));
                    k.If(m0 + r < rowsOf.Count, () => value.V = xDigits.UInt(((d * m + rowsOf.Row(m0 + r)) * depth + at) / 4 + j));
                    xd[l] = value.V;
                });
                k.For(tid, k.Int(rows), Threads, r =>
                {
                    var value = k.Local(0f);
                    k.If(m0 + r < rowsOf.Count, () => value.V = xScales[rowsOf.Row(m0 + r) * (depth / XDigitFormat.Block) + at / XDigitFormat.Block]);
                    xsc[r] = value.V;
                });
                if (xSums is not null)
                {
                    k.For(tid, k.Int(rows * parts), Threads, l =>
                    {
                        var (r, c) = (l / parts, l % parts);
                        var value = k.Local(0f);
                        k.If(m0 + r < rowsOf.Count, () => value.V = xSums[rowsOf.Row(m0 + r) * (depth / chunk) + at / chunk + c]);
                        xsum![l] = value.V;
                    });
                }

                k.Barrier();
                var decoded = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], tx * stride), tables);
                for (int c = 0; c < parts; c++)
                {
                    int u0 = XDigitFormat.Block * s + c * chunk;
                    var packed = new Val[chunk / 4];
                    for (int q = 0; q < packed.Length; q++)
                    {
                        Val word = (decoded.Int8(u0 + 4 * q)!.Value.Code & 0xFF).AsUInt();
                        for (int b = 1; b < 4; b++)
                        {
                            word = word | ((decoded.Int8(u0 + 4 * q + b)!.Value.Code & 0xFF).AsUInt() << (8 * b));
                        }

                        packed[q] = word;
                    }

                    var scale = decoded.ScaleProduct(u0);
                    var min = decoded.MinProduct(u0);
                    for (int i = 0; i < tm; i++)
                    {
                        var row = ty * tm + i;
                        Val? joined = null;
                        for (int d = 0; d < digits; d++)
                        {
                            Val? sum = null;
                            for (int q = 0; q < packed.Length; q++)
                            {
                                var dot = k.Dot4x8(packed[q], xd[(d * rows + row) * BlockWords + c * (chunk / 4) + q], signedA: true, signedB: true);
                                sum = sum is { } before ? before + dot : dot;
                            }

                            joined = joined is { } high ? high * 254 + sum!.Value : sum;
                        }

                        var xScale = xsc[row];
                        var term = k.MulRounded(joined!.Value.ToFloat(), k.MulRounded(xScale, k.Float(unshift)));
                        if (scale is { } sc)
                        {
                            term = k.MulRounded(term, sc);
                        }

                        if (min is { } mn)
                        {
                            var shifted = k.MulRounded(mn, k.MulRounded(xScale, xsum![row * parts + c]));
                            term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
                        }

                        sums[i].V = k.AddRounded(sums[i].V, term);
                    }
                }

                k.Barrier();                                                  // the block is read before the next is staged
            }
        });

        for (int i = 0; i < tm; i++)
        {
            var (r, c) = (m0 + ty * tm + i, n0 + tx);
            var sum = sums[i];
            k.If((r < rowsOf.Count) & (c < n), () => y[split.Row(rowsOf.Row(r), m) * n + c] = sum.V);
        }
        });

        return k.Build();
    }
}
