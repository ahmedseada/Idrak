// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// A row kernel's gain as its generator reads it (the norms: rms_norm_affine, add_rms_norm_affine, rms_norm_rope and its
// pair): float32 words, a value an index (the catalog's kernels), or a stored type's pattern blocks decoded in registers
// through the type's reader (VulkanKernels.Described.cs: never a wider copy anywhere). The generator is the same; the read
// is its parameter. Each output is the float32 kernel's own expression on the gain's value, so a stored gain gives the
// float32 gain's bits; only which invocation computes which column changes (a pattern block's values together).
internal static partial class VulkanKernels
{
    /// <summary>The gain reads of one kernel (<see cref="Of"/>): float32 words where its reader is null.</summary>
    internal sealed class GainRead
    {
        private readonly KernelBuilder _k;
        private readonly VulkanReader? _reader;
        private readonly SharedWords? _tables;

        private GainRead(KernelBuilder k, VulkanReader? reader, SharedWords? tables) => (_k, _reader, _tables) = (k, reader, tables);

        /// <summary>
        /// The reads of a kernel over <paramref name="reader"/>'s type (null: float32 words): the reader's tables copied to
        /// workgroup memory by all of the kernel's invocations first (call at the kernel's start, in uniform control flow;
        /// a workgroup of rows: its invocations in order, row by row).
        /// </summary>
        public static GainRead Of(KernelBuilder k, VulkanReader? reader) =>
            new(k, reader, reader?.Tables(k, k.LocalSizeY > 1 ? k.LocalY * k.LocalSizeX + k.LocalX : k.LocalX, k.LocalSizeX * k.LocalSizeY));

        /// <summary>
        /// Columns [start, start + count) of <paramref name="gain"/>, spread by <paramref name="loop"/> (a row's columns over its
        /// invocations: loop(n, body) runs body(e) for the e &lt; n this invocation takes): body(j, the gain's value at j). Float32
        /// words: an item a column, the value read where the body asks for it; a stored type: an item a pattern block (start
        /// and count whole blocks), its values decoded together. <paramref name="start"/> null: 0.
        /// </summary>
        public void Each(Buf gain, Func<Val>? start, Val count, Action<Val, Action<Val>> loop, Action<Val, Func<Val>> body)
        {
            if (_reader is not { } reader)
            {
                loop(count, e =>
                {
                    var j = start is null ? e : start() + e;
                    body(j, () => gain[j]);
                });
                return;
            }

            int values = reader.PatternValues;
            loop(count / values, b =>
            {
                var first = (start is null ? b : start() / values + b) * values;
                var block = Block(gain, first);
                for (int u = 0; u < values; u++)
                {
                    var value = block.Value(u);
                    body(first + u, () => value);
                }
            });
        }

        /// <summary>
        /// The rotated pairs p &lt; <paramref name="half"/> of <paramref name="gain"/>: (i, j) = (2p, 2p + 1) where
        /// <paramref name="interleaved"/>, else (p, p + half), spread by <paramref name="loop"/>; body(p, pair) where pair()
        /// gives i, j and the gain's values there (float32 words: the indices made and the values read where the body asks).
        /// A stored type: an item a pattern block of i's (interleaved: the block holds both of each pair; else i's block and
        /// j's half a row on), its values decoded together.
        /// </summary>
        public void Pairs(Buf gain, Val half, Val interleaved, Action<Val, Action<Val>> loop, Action<Val, Func<(Val I, Val J, Func<Val> GI, Func<Val> GJ)>> body)
        {
            var k = _k;
            if (_reader is not { } reader)
            {
                loop(half, p => body(p, () =>
                {
                    var i = k.Select(interleaved, 2 * p, p);
                    var j = k.Select(interleaved, 2 * p + 1, p + half);
                    return (i, j, () => gain[i], () => gain[j]);
                }));
                return;
            }

            int values = reader.PatternValues;
            k.If(interleaved, () => loop(2 * half / values, b =>
            {
                var first = b * values;
                var block = Block(gain, first);
                for (int u = 0; u + 1 < values; u += 2)
                {
                    var (gi, gj) = (block.Value(u), block.Value(u + 1));
                    var i = first + u;
                    body(i / 2, () => (i, i + 1, () => gi, () => gj));
                }
            }), () => loop(half / values, b =>
            {
                var first = b * values;
                var low = Block(gain, first);
                var high = Block(gain, first + half);
                for (int u = 0; u < values; u++)
                {
                    var (gi, gj) = (low.Value(u), high.Value(u));
                    var i = first + u;
                    body(i, () => (i, i + half, () => gi, () => gj));
                }
            }));
        }

        /// <summary>
        /// Value <paramref name="index"/> of <paramref name="operand"/>: float32 words read there; a stored type of one value a
        /// unit (<see cref="ReadsElements"/>): that unit's value decoded in registers from its own bytes alone (never a word
        /// past the unit's last).
        /// </summary>
        public Val Element(Buf operand, Val index)
        {
            if (_reader is not { } reader)
            {
                return operand[index];
            }

            var k = _k;
            int bytes = reader.Description.UnitBytes;
            var start = index.AsUInt() * k.UInt((uint)bytes);
            var words = bytes % 4 == 0
                ? new DescribedWords(k, w => operand.UInt(w), (start >> 2).AsInt())
                : new DescribedWords(k, w => operand.UInt(w), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(bytes - 1))) >> 2).AsInt());
            return new DescribedBlock(reader, words, _tables).Value(0);
        }

        /// <summary>
        /// <see cref="Element"/> over other words (a type of one value a unit): the unit whose bytes start at byte
        /// <paramref name="start"/> (uint) of the words <paramref name="load"/> reads (word i: load(i)), its value decoded in
        /// registers as Element decodes it: the same bits where the words hold the unit's bytes as stored.
        /// </summary>
        public Val ElementAt(Func<Val, Val> load, Val start)
        {
            var reader = _reader!;
            var k = _k;
            int bytes = reader.Description.UnitBytes;
            var words = bytes % 4 == 0
                ? new DescribedWords(k, load, (start >> 2).AsInt())
                : new DescribedWords(k, load, (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(bytes - 1))) >> 2).AsInt());
            return new DescribedBlock(reader, words, _tables).Value(0);
        }

        /// <summary>
        /// The elements i &lt; <paramref name="n"/> of rows of <paramref name="cols"/> plus a row vector (add_row_vector,
        /// bias_gelu), spread by <paramref name="loop"/>: body(i, v's value at i % cols). Float32 words or a type of one value a
        /// unit: an item an element (v read where the body asks); else an item a pattern block of a row (cols whole blocks),
        /// its values decoded together.
        /// </summary>
        public void RowVector(Buf v, Val n, Val cols, Action<Val, Action<Val>> loop, Action<Val, Func<Val>> body)
        {
            if (_reader is not { } reader || ReadsElements(reader))
            {
                loop(n, i => body(i, () => Element(v, i % cols)));
                return;
            }

            int values = reader.PatternValues;
            loop(n / values, t =>
            {
                var blocks = cols / values;
                var row = t / blocks;
                var first = (t - row * blocks) * values;
                var block = Block(v, first);
                var o = row * cols + first;
                for (int u = 0; u < values; u++)
                {
                    var value = block.Value(u);
                    body(o + u, () => value);
                }
            });
        }

        /// <summary>
        /// Columns [0, <paramref name="count"/>) of several operands read together (a layer norm's gain and shift), spread by
        /// <paramref name="loop"/>: body(j, each operand's value at j). Operand q is float32 words where
        /// <paramref name="stored"/>[q] is false, else the reader's type. Float32 words alone, or a type of one value a unit: an
        /// item a column; else an item a pattern block (count whole blocks), each stored operand's block decoded together.
        /// </summary>
        public void Columns(Buf[] operands, bool[] stored, Val count, Action<Val, Action<Val>> loop, Action<Val, Func<Val>[]> body)
        {
            if (_reader is not { } reader || ReadsElements(reader))
            {
                loop(count, j => body(j, [.. operands.Select((operand, q) => (Func<Val>)(() => stored[q] ? Element(operand, j) : operand[j]))]));
                return;
            }

            int values = reader.PatternValues;
            loop(count / values, b =>
            {
                var first = b * values;
                var blocks = operands.Select((operand, q) => stored[q] ? Block(operand, first) : null).ToArray();
                for (int u = 0; u < values; u++)
                {
                    var j = first + u;
                    var read = new Func<Val>[operands.Length];
                    for (int q = 0; q < operands.Length; q++)
                    {
                        if (blocks[q] is { } block)
                        {
                            var value = block.Value(u);
                            read[q] = () => value;
                        }
                        else
                        {
                            var operand = operands[q];
                            read[q] = () => operand[j];
                        }
                    }

                    body(j, read);
                }
            });
        }

        // The pattern block whose first value is `first` (a multiple of the pattern's values): its words from the storage,
        // joined where the block does not start on a whole word, never a word past the block's last.
        private DescribedBlock Block(Buf gain, Val first)
        {
            var reader = _reader!;
            var k = _k;
            var start = (first / reader.PatternValues).AsUInt() * k.UInt((uint)reader.PatternBytes);
            var words = reader.PatternBytes % 4 == 0
                ? new DescribedWords(k, w => gain.UInt(w), (start >> 2).AsInt())
                : new DescribedWords(k, w => gain.UInt(w), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt());
            return new DescribedBlock(reader, words, _tables);
        }
    }

    /// <summary>
    /// Whether the norms' stored-gain kernels read <paramref name="reader"/>'s type over rows of <paramref name="cols"/>
    /// (float32 values, whole pattern blocks a row); with <paramref name="half"/> rotated pairs (non-negative), also whole
    /// blocks of pairs: interleaved, 2·half whole blocks of an even pattern; else half whole blocks.
    /// </summary>
    internal static bool GainBlocks(VulkanReader reader, int cols, int half = -1, bool interleaved = false)
    {
        int values = reader.PatternValues;
        if (reader.Wide || values <= 0 || cols % values != 0)
        {
            return false;
        }

        return half < 0 || (interleaved ? values % 2 == 0 && 2 * half % values == 0 : half % values == 0);
    }

    /// <summary>Whether <paramref name="reader"/>'s type is read a value at a time (<see cref="GainRead.Element"/>): one value a unit, float32 values.</summary>
    internal static bool ReadsElements(VulkanReader reader) => !reader.Wide && reader.Description.UnitValues == 1;

    /// <summary>
    /// Whether a tile of <paramref name="reader"/>'s units (a type of one value a unit, <see cref="ReadsElements"/>) is
    /// staged as stored in workgroup words: units of 4 bytes or a multiple, or of a size dividing 4 (several a word).
    /// </summary>
    internal static bool StagesUnits(VulkanReader reader) => reader.Description.UnitBytes is > 0 and var bytes && (bytes % 4 == 0 || 4 % bytes == 0);

    /// <summary>
    /// Whether a row vector or a row's operands (<see cref="GainRead.RowVector"/>, <see cref="GainRead.Columns"/>) of
    /// <paramref name="reader"/>'s type are read over rows of <paramref name="cols"/>: a value at a time, or whole pattern
    /// blocks a row.
    /// </summary>
    internal static bool ReadsRows(VulkanReader reader, int cols) =>
        cols > 0 && (ReadsElements(reader) || !reader.Wide && reader.PatternValues > 0 && cols % reader.PatternValues == 0);

    /// <summary>A generator's kernel built at <paramref name="width"/>, its reductions finished by a subgroup butterfly of <paramref name="butterfly"/> (0: workgroup memory alone).</summary>
    internal static SpirvKernel BuiltAt(Func<SpirvKernel> generator, int width, int butterfly)
    {
        var (savedWidth, savedButterfly) = (t_width, KernelBuilder.t_butterfly);
        (t_width, KernelBuilder.t_butterfly) = (width, butterfly);
        try
        {
            return generator();
        }
        finally
        {
            (t_width, KernelBuilder.t_butterfly) = (savedWidth, savedButterfly);
        }
    }
}
