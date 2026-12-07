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
        /// workgroup memory by all of the kernel's invocations first (call at the kernel's start, in uniform control flow).
        /// </summary>
        public static GainRead Of(KernelBuilder k, VulkanReader? reader) =>
            new(k, reader, reader?.Tables(k, k.LocalX, k.LocalSizeX));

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
