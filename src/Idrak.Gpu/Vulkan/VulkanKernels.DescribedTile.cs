// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A weight whose values are plain floats as the prompt lanes read them (one value a code of a whole 16- or 32-bit float,
/// no factors, no offset: float16, bfloat16 or float32 as stored), from its description's plan; None for any other.
/// </summary>
internal enum PlainFloat : byte
{
    /// <summary>Not a plain float.</summary>
    None,

    /// <summary>IEEE binary16 (float16).</summary>
    Half,

    /// <summary>A float of 8 exponent bits whose bits are float32's high half (bfloat16).</summary>
    BFloat16,

    /// <summary>float32 as stored.</summary>
    Float32,
}

// The float32 tile of the stored product y [m, n] = x [m, k] · Wᵀ (W n rows of k values as stored), the prompt products'
// exact lane: x float32 as it is, nothing rounded. A workgroup of 256 invocations (16 × 16) computes Rows rows of x by
// Columns rows of W, each invocation (tx, ty) the outputs at rows ty + 16 i and columns tx + 16 j. k in steps of 32 values:
// x's step staged as float32 ([k][row], a word of padding a row), W's step staged as stored ([row][word], 16-bit codes two
// a word as stored, a word of padding a row: no wider copy of a weight anywhere), each value widened in registers as it is
// read from workgroup memory (float16 by UnpackHalf2x16, bfloat16 by its bits moved into float32's high half: exact). Each
// output adds a step's 32 terms in k's order (fma: x's value times W's) into a fresh partial, the partial added to the
// output's float32 sum at the step's end (split sums: k = 6144 stays within float32 arithmetic). Values past m, n and k
// are zeros, staged so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>The float tile's shapes (rows of x, rows of W a workgroup of 256), each a measured candidate.</summary>
    internal static readonly (int Rows, int Columns)[] PromptTiles = [(64, 64), (128, 64), (64, 128)];

    /// <summary>Invocations of a float tile's workgroup.</summary>
    internal const int PromptTileThreads = 256;

    /// <summary>Values of k a step of the float tile stages (and a partial sum adds).</summary>
    internal const int PromptTileDepth = 32;

    /// <summary>How the prompt lanes read plan <paramref name="p"/>'s values (<see cref="PlainFloat"/>).</summary>
    internal static PlainFloat PlainFloatOf(DescribedPlan p)
    {
        if (p.RowsReason is not null || p.Factors.Length != 0 || p.Wide
            || p.Description is not { Values: 1, Group: 1, CodeOffset: 0, Planes: [{ Offset: 0, Group: 1, Places: null, Radix: 0, Stream: false } plane] } d
            || d.Code.Width != 1 || plane.Bits != d.Code.Bits || d.Bytes * 8 != plane.Bits)
        {
            return PlainFloat.None;
        }

        return p.CodeRead switch
        {
            DescribedPlan.Read.Half when plane.Bits == 16 => PlainFloat.Half,
            DescribedPlan.Read.High when plane.Bits == 16 => PlainFloat.BFloat16,
            DescribedPlan.Read.Float32 when plane.Bits == 32 => PlainFloat.Float32,
            _ => PlainFloat.None,
        };
    }

    /// <summary>The float tile kernel's name in tile shape <paramref name="shape"/> (an expert's rows: <paramref name="grouped"/>).</summary>
    internal static string PromptTileName(PlainFloat kind, int shape, bool grouped = false) =>
        string.Create(CultureInfo.InvariantCulture, $"prompt_tile_{kind.ToString().ToLowerInvariant()}_{PromptTiles[shape].Rows}x{PromptTiles[shape].Columns}{(grouped ? "_experts" : "")}");

    /// <summary>
    /// The float tile over values read as <paramref name="kind"/>, in tile shape <paramref name="shape"/>
    /// (<see cref="PromptTiles"/>); <paramref name="grouped"/>: over one expert's rows (<see cref="ProductRows"/>).
    /// </summary>
    internal static SpirvKernel PromptTile(PlainFloat kind, int shape, bool grouped = false)
    {
        if (kind == PlainFloat.None)
        {
            throw new ArgumentOutOfRangeException(nameof(kind), kind, "A plain float kind.");
        }

        var (rows, columns) = PromptTiles[shape];
        const int Depth = PromptTileDepth, Threads = PromptTileThreads;
        int tm = rows / 16, tn = columns / 16;
        bool wide = kind == PlainFloat.Float32;
        int rowWords = wide ? Depth : Depth / 2, wStride = rowWords + 1, xStride = rows + 1;
        var k = new KernelBuilder(PromptTileName(kind, shape, grouped), Threads);
        var (x, w, y) = (k.Buffer("x"), k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowsOf = ProductRows.Of(k, m, grouped);
        var xs = k.Shared("xs", Depth * xStride);
        var ws = k.SharedWords("ws", columns * wStride);
        var tid = k.LocalX;
        var (tx, ty) = (tid & 15, tid >> 4);
        var (m0, n0) = (k.GroupY * rows, k.GroupX * columns);
        var sums = new Var[tm * tn];
        var parts = new Var[tm * tn];
        for (int i = 0; i < sums.Length; i++)
        {
            (sums[i], parts[i]) = (k.Local(0f), k.Local(ScalarKind.Float));
        }

        rowsOf.Body(m0, () =>
        {
            k.For(k.Int(0), depth, Depth, k0 =>
            {
                // x's step: consecutive invocations along k.
                k.For(tid, k.Int(rows * Depth), Threads, l =>
                {
                    var (r, kk) = (l >> 5, l & (Depth - 1));
                    var value = k.Local(0f);
                    k.If((m0 + r < rowsOf.Count) & (k0 + kk < depth), () => value.V = x[rowsOf.Row(m0 + r) * depth + k0 + kk]);
                    xs[kk * xStride + r] = value.V;
                });

                // W's step as stored: consecutive invocations along a row's words.
                k.For(tid, k.Int(columns * rowWords), Threads, l =>
                {
                    var (c, word) = (l / rowWords, l % rowWords);
                    var row = n0 + c;
                    ws[c * wStride + word] = StoredStepWord(k, w, wide, row, n, depth, k0, word);
                });

                k.Barrier();
                foreach (var part in parts)
                {
                    part.V = k.Float(0f);
                }

                k.For(k.Int(0), k.Int(rowWords), 1, word =>
                {
                    int values = wide ? 1 : 2;
                    var a = new Val[values, tm];
                    for (int v = 0; v < values; v++)
                    {
                        var at = (word * values + v) * xStride + ty;
                        for (int i = 0; i < tm; i++)
                        {
                            a[v, i] = xs[at + 16 * i];
                        }
                    }

                    for (int j = 0; j < tn; j++)
                    {
                        var b = Widened(k, kind, ws[(tx + 16 * j) * wStride + word]);
                        for (int i = 0; i < tm; i++)
                        {
                            var part = parts[i * tn + j];
                            for (int v = 0; v < values; v++)
                            {
                                part.V = k.Fma(a[v, i], b[v], part.V);
                            }
                        }
                    }
                });

                for (int i = 0; i < sums.Length; i++)
                {
                    sums[i].V = k.AddRounded(sums[i].V, parts[i].V);
                }

                k.Barrier();                                                  // the step is read before the next is staged
        });

        for (int i = 0; i < tm; i++)
        {
            for (int j = 0; j < tn; j++)
            {
                var (r, c) = (m0 + ty + 16 * i, n0 + tx + 16 * j);
                var sum = sums[i * tn + j];
                k.If((r < rowsOf.Count) & (c < n), () => y[rowsOf.Row(r) * n + c] = sum.V);
            }
        }
        });

        return k.Build();
    }

    /// <summary>
    /// Word <paramref name="word"/> of W row <paramref name="row"/>'s step from <paramref name="k0"/> as stored: a float32
    /// value (<paramref name="wide"/>), else two 16-bit codes (values k0 + 2 · word and the next, the first in the low half);
    /// zeros past n and k. A value's place in the storage is its index row · k + column (unsigned: past 2^31 values too),
    /// read from the word holding it whatever the row's alignment.
    /// </summary>
    internal static Val StoredStepWord(KernelBuilder k, Buf w, bool wide, Val row, Val n, Val depth, Val k0, Val word)
    {
        var result = k.Local(k.UInt(0));
        if (wide)
        {
            var kk = k0 + word;
            k.If((row < n) & (kk < depth), () => result.V = w.UInt(row.ToUInt() * depth.ToUInt() + kk.ToUInt()));
            return result.V;
        }

        var first = k0 + 2 * word;
        k.If((row < n) & (first < depth), () =>
        {
            var at = row.ToUInt() * depth.ToUInt() + first.ToUInt();
            var high = k.Local(k.UInt(0));
            k.If(first + 1 < depth, () => high.V = Stored16(k, w, at + k.UInt(1)));
            result.V = Stored16(k, w, at) | (high.V << 16);
        });
        return result.V;
    }

    // The 16-bit code at value index `at` of a storage of 16-bit codes (two a word, the first in the low half).
    private static Val Stored16(KernelBuilder k, Buf w, Val at) =>
        k.BitFieldUExtract(w.UInt(at >> 1), ((at & k.UInt(1)) << 4).AsInt(), k.Int(16));

    /// <summary>The decode tile's shapes: rows of x an invocation (4 invocations along x's rows, 64 along W's: 256 a workgroup).</summary>
    internal static readonly int[] DecodeTileRows = [8, 16];

    /// <summary>Rows of W a decode tile's workgroup computes.</summary>
    internal const int DecodeTileColumns = 64;

    // Values of k a decode tile stages of x at once (and a partial sum adds): 32, or 16 where the pattern block is not a
    // whole number of 32.
    private static int DecodeChunk(VulkanReader reader) => reader.PatternValues % 32 == 0 ? 32 : 16;

    // Words a staged pattern block of W takes in the decode tile (its bytes in whole words, a word of padding).
    private static int DecodeStride(VulkanReader reader) => (reader.PatternBytes + 3) / 4 + 1;

    /// <summary>Workgroup memory of the decode tile in shape <paramref name="shape"/> (bytes): x's chunk, W's pattern blocks, the reader's tables.</summary>
    internal static int DecodeTileShared(VulkanReader reader, int shape) =>
        4 * (DecodeChunk(reader) * (4 * DecodeTileRows[shape] + 1) + DecodeTileColumns * DecodeStride(reader) + reader.TableWords.Length);

    /// <summary>
    /// The decode tile of any type the reader reads (<see cref="VulkanReader"/>), the prompt products' exact lane for a weight
    /// whose values are not plain floats: y [m, n] = x [m, k] · Wᵀ, k a whole number of pattern blocks, x float32 as it is. A
    /// workgroup of 256 invocations computes 4 · TM rows of x by 64 rows of W, invocation (tx, ty) W row tx's outputs at x
    /// rows ty · TM to ty · TM + TM - 1. k a pattern block a step: W's 64 blocks staged as stored (their bytes in whole words,
    /// joined from the storage's words where a block does not start on one: no wider copy of a weight anywhere), then x in
    /// chunks of 32 values (16 where the block is not a whole number of 32) staged as float32; each invocation decodes its W
    /// row's values of the chunk in registers (<see cref="DescribedBlock"/>: the reader's arithmetic, float64 for a wide
    /// type, never narrowed) and adds each term (fma: x's value times W's) into a fresh partial a chunk, the partial added
    /// to the output's sum at the chunk's end (split sums). Rows past m and n are zeros, staged so: nothing is read past a
    /// storage.
    /// </summary>
    internal static SpirvKernel DecodeTile(VulkanReader reader, int shape, bool grouped = false)
    {
        int tm = DecodeTileRows[shape], rows = 4 * tm, chunk = DecodeChunk(reader), stride = DecodeStride(reader);
        int pattern = reader.PatternValues, patternBytes = reader.PatternBytes, blockWords = (patternBytes + 3) / 4, xStride = rows + 1;
        const int Columns = DecodeTileColumns, Threads = 256;
        var kind = reader.Wide ? ScalarKind.Double : ScalarKind.Float;
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"described_tile_{reader.Description.KeyNumber:x8}_{rows}x{Columns}{(grouped ? "_experts" : "")}"), Threads);
        var (x, w, y) = (k.Buffer("x"), k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowsOf = ProductRows.Of(k, m, grouped);
        var xs = k.Shared("xs", chunk * xStride);
        var ws = k.SharedWords("ws", Columns * stride);
        var tables = reader.Tables(k, k.LocalX, Threads);
        var tid = k.LocalX;
        var (tx, ty) = (tid & (Columns - 1), tid >> 6);
        var (m0, n0) = (k.GroupY * rows, k.GroupX * Columns);
        var sums = new Var[tm];
        var parts = new Var[tm];
        for (int i = 0; i < tm; i++)
        {
            (sums[i], parts[i]) = (k.Local(k.Constant(kind, 0L)), k.Local(kind));
        }

        rowsOf.Body(m0, () =>
        {
            k.For(k.Int(0), depth / pattern, 1, block =>
            {
                // W's 64 pattern blocks as stored: consecutive invocations along a block's words.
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
                    foreach (var part in parts)
                    {
                        part.V = k.Constant(kind, 0L);
                    }

                    var decoded = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], tx * stride), tables);
                    for (int u = at; u < at + chunk; u++)
                    {
                        var v = decoded.Value(u);
                        var first = (u - at) * xStride + ty * tm;
                        for (int i = 0; i < tm; i++)
                        {
                            var a = xs[first + i];
                            parts[i].V = k.Fma(kind == ScalarKind.Float ? a : k.Convert(a, kind), v, parts[i].V);
                        }
                    }

                    for (int i = 0; i < tm; i++)
                    {
                        sums[i].V = k.AddRounded(sums[i].V, parts[i].V);
                    }

                    k.Barrier();                                              // the chunk is read before the next is staged
                }
        });

        for (int i = 0; i < tm; i++)
        {
            var (r, c) = (m0 + ty * tm + i, n0 + tx);
            var sum = sums[i];
            k.If((r < rowsOf.Count) & (c < n), () => y[rowsOf.Row(r) * n + c] = kind == ScalarKind.Float ? sum.V : k.Convert(sum.V, ScalarKind.Float));
        }
        });

        return k.Build();
    }

    /// <summary>
    /// The pattern blocks of k a prompt product's workgroup takes over int8 digits of x (the integer-dot tile, the int8-matrix
    /// and cooperative_matrix2 lanes): a plain product's grid z is a split of them, push constant span (the blocks of a
    /// split, declared after the kernel's others), its sums written to plane z of y (y [splits, m, n]: with one split, y
    /// itself), the planes added after in their order (VulkanBackend.SumPlanes); one expert's rows (grouped) take every
    /// block, no plane.
    /// </summary>
    internal sealed class KSplit
    {
        private readonly Val? _plane;

        private KSplit(Val first, Val last, Val? plane) => (First, Last, _plane) = (first, last, plane);

        /// <summary>The split's first pattern block.</summary>
        public Val First { get; }

        /// <summary>The pattern block past the split's last.</summary>
        public Val Last { get; }

        /// <summary>The row of y the outputs of row <paramref name="row"/> of x go to (m rows a plane).</summary>
        public Val Row(Val row, Val m) => _plane is { } plane ? plane * m + row : row;

        /// <summary>The split of <paramref name="blocks"/> pattern blocks of <paramref name="k"/>'s workgroup; grouped: all of them.</summary>
        public static KSplit Of(KernelBuilder k, Val blocks, bool grouped)
        {
            if (grouped)
            {
                return new KSplit(k.Int(0), blocks, null);
            }

            var span = k.PushInt("span");
            var first = k.GroupZ * span;
            return new KSplit(first, k.Min(first + span, blocks), k.GroupZ);
        }
    }

    /// <summary>
    /// The rows of x and y a product kernel computes: rows 0 to m (a plain product), or one expert's rows (grouped: rows
    /// offsets[e] to offsets[e + 1], the offsets as RouteTopK writes them, int32 words, bound after the kernel's y; e the last
    /// push constant). A grouped kernel's workgroups past the expert's rows end at once (a uniform branch around the body).
    /// </summary>
    internal sealed class ProductRows
    {
        private readonly KernelBuilder _k;
        private readonly Val? _first;

        private ProductRows(KernelBuilder k, Val count, Val? first) => (_k, Count, _first) = (k, count, first);

        /// <summary>The rows (m, or the expert's count).</summary>
        public Val Count { get; }

        /// <summary>The rows of <paramref name="k"/>: grouped, its offsets binding and expert push constant declared here (after the kernel's others).</summary>
        public static ProductRows Of(KernelBuilder k, Val m, bool grouped)
        {
            if (!grouped)
            {
                return new ProductRows(k, m, null);
            }

            var offsets = k.Buffer("offsets");
            var expert = k.PushInt("expert");
            var first = offsets.Int(expert);
            return new ProductRows(k, offsets.Int(expert + 1) - first, first);
        }

        /// <summary>Row <paramref name="r"/> of the rows, as a row of x and y.</summary>
        public Val Row(Val r) => _first is { } first ? first + r : r;

        /// <summary>Runs <paramref name="body"/>: grouped, only in a workgroup whose first row <paramref name="m0"/> is among the expert's rows.</summary>
        public void Body(Val m0, Action body)
        {
            if (_first is null)
            {
                body();
            }
            else
            {
                _k.If(m0 < Count, body);
            }
        }
    }

    /// <summary>The values of a staged word, widened to float32 exactly: one float32, or two 16-bit codes (low half first).</summary>
    internal static Val[] Widened(KernelBuilder k, PlainFloat kind, Val word)
    {
        if (kind == PlainFloat.Float32)
        {
            return [word.AsFloat()];
        }

        if (kind == PlainFloat.Half)
        {
            var (low, high) = k.UnpackHalf2x16(word);
            return [low, high];
        }

        return [(word << 16).AsFloat(), (word & k.UInt(0xFFFF0000u)).AsFloat()];
    }
}
