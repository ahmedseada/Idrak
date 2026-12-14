// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float16 key/value cache's kernels (VulkanBackend.Half.cs): the cache holds two float16 values a word of its rows
// ([heads, capacity, dim / 2] words, value 2w in bits 0 to 15 of word w, 2w + 1 in bits 16 to 31). The write rounds each
// key and value to nearest even by integer operations (KernelBuilder.HalfBits: the CPU's bits on every device); every
// attention kernel is the float32 cache's in its float16 form (VulkanKernels.Decoding.cs, .Prompt.cs, .Spans.cs,
// .Fused.cs), the same arithmetic in the same order over the values widened in registers, staging the cache's words
// (never a wider copy) where it stages. A kernel is made by its form, an index the code names: no name is looked up.
internal static partial class VulkanKernels
{
    /// <summary>The float16 cache's kernels, one slot each a backend keeps per width (<see cref="HalfForms"/> of them).</summary>
    internal enum HalfForm
    {
        /// <summary>kv_write_h: keys and values rounded into the cache.</summary>
        Write,

        /// <summary>attention_decode_h: decoding attention (its splits merged by attention_combine).</summary>
        Decode,

        /// <summary>attention_tiled_h: attention over many query rows.</summary>
        Tiled,

        /// <summary>attention_spans_h: each query row over its range of slots (tables, or causal from the position), a cap and a bias.</summary>
        Spans,

        /// <summary>norm_rope_heads_h: the attention layer's norms, rotary positions and head layout, keys and values into the cache.</summary>
        NormRopeHeads,
    }

    /// <summary>The number of <see cref="HalfForm"/>s.</summary>
    internal const int HalfForms = 5;

    /// <summary>
    /// The float16 cache's kernel of <paramref name="form"/> for workgroups of <paramref name="width"/>, its reductions
    /// finished by a subgroup butterfly of <paramref name="butterfly"/> invocations (0: workgroup memory alone), as
    /// <see cref="VulkanKernelSpec.Built(int, int)"/> builds the others. Built anew each call: the backend keeps what it
    /// builds.
    /// </summary>
    public static SpirvKernel Half(HalfForm form, int width, int butterfly = 0)
    {
        CheckWidth(width, butterfly);
        return Building(width, butterfly, form switch
        {
            HalfForm.Write => HalfWrite,
            HalfForm.Decode => static () => Attention("attention_decode_h", half: true),
            HalfForm.Tiled => static () => TiledAttention("attention_tiled_h", logSumExp: false, half: true),
            HalfForm.Spans => static () => SpanAttention("attention_spans_h", logSumExp: false, half: true),
            HalfForm.NormRopeHeads => static () => NormRopeHeads("norm_rope_heads_h", halfCache: true),
            _ => throw new ArgumentOutOfRangeException(nameof(form), form, "A float16 cache kernel's form."),
        });
    }

    // cacheKeys[h, position[0] + t, w] = keys[h, t, 2w] and keys[h, t, 2w + 1] rounded to float16 into one word, and the
    // values alike: one invocation a word, the keys' words then the values' (n = heads · steps · words each); slots past
    // the capacity are not written.
    private static SpirvKernel HalfWrite()
    {
        var k = new KernelBuilder("kv_write_h", Block);
        var (keys, values, cacheKeys, cacheValues, position) = (k.Buffer("keys"), k.Buffer("values"), k.Buffer("cacheKeys"), k.Buffer("cacheValues"),
            k.Buffer("position"));
        var (heads, steps, capacity, words) = (k.PushInt("heads"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("words"));
        var start = position[k.Int(0)].ToInt();
        var perHead = steps * words;
        var n = heads * perHead;
        Grid(k, 2 * n, i =>
        {
            var value = i >= n;
            var j = k.Select(value, i - n, i);
            var (h, t, w) = (j / perHead, j % perHead / words, j % words);
            var slot = start + t;
            k.If(slot < capacity, () =>
            {
                var at = (h * capacity + slot) * words + w;
                k.If(value, () => cacheValues[at] = k.PackHalves(values[2 * j], values[2 * j + 1]),
                    () => cacheKeys[at] = k.PackHalves(keys[2 * j], keys[2 * j + 1]));
            });
        });
        return k.Build();
    }

    // Stages a tile of a float16 cache's words for the tiled kernels: `rows` rows of a stage's TiledAttentionDepth / 2
    // words into `staged` (row j from word j · stride), word e of row j from load(j, e) where inside(j, e), else 0 (past
    // the cache's rows or the head), the workgroup's invocations taking the words in turn.
    private static void StageWords(KernelBuilder k, Val tid, int width, SharedWords staged, int rows, int stride, Func<Val, Val, Val> inside,
        Func<Val, Val, Val> load)
    {
        const int PerRow = TiledAttentionDepth / 2;
        k.For(tid, k.Int(rows * PerRow), width, i =>
        {
            var (j, e) = (i / PerRow, i % PerRow);
            var word = k.Local(k.UInt(0));
            k.If(inside(j, e), () => word.V = load(j, e));
            staged[j * stride + e] = word.V;
        });
    }

    // sum + Σ_e query[queryAt + e] · key_e over a stage's TiledAttentionDepth dimensions, the key's from the staged
    // words from wordAt (two a word, widened in registers), each term a fused multiply-add in dimension order.
    private static Val HalfDot(KernelBuilder k, SharedArray query, Val queryAt, SharedWords staged, Val wordAt, Val sum)
    {
        for (int e = 0; e < TiledAttentionDepth / 2; e++)
        {
            var (low, high) = k.UnpackHalf2x16(staged[wordAt + e]);
            sum = k.Fma(query[queryAt + 2 * e], low, sum);
            sum = k.Fma(query[queryAt + (2 * e + 1)], high, sum);
        }

        return sum;
    }
}
