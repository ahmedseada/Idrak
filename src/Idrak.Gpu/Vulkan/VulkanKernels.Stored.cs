// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Vulkan;

// The key/value caches of stored rows (VulkanBackend.Stored.cs, KeyValueLayouts.Stored), read the way the row type's
// description says (PtxKernels.StoredReadOf): rows of bfloat16 values two a word as the float16 cache's, or rows of
// int8 codes after their float32 scales (PtxKernels.CodeScales: one a row, 1 + dim / 4 words; or one a group of G values,
// dim / G + dim / 4 words, the group's scales first), the codes four a word. Each way has its write, rounding each row
// once as KeyValueLayouts.RoundRows does (the same bits as the CPU's and CUDA's), the attention layer's fused heads' pass
// writing its rows with the same rounding (NormRopeHeads' stored forms), its decoding kernel (Attention's stored forms) a
// decoding step runs, and its span kernel (SpanAttention's stored forms), which every other attention over such a cache
// runs. A kernel is made by its form, an index the code names.
internal static partial class VulkanKernels
{
    /// <summary>The stored caches' kernels, one slot each a backend keeps per width (<see cref="StoredForms"/> of them).</summary>
    internal enum StoredForm
    {
        /// <summary>kv_write_sb: keys and values rounded into rows of bfloat16 values.</summary>
        BrainWrite,

        /// <summary>attention_spans_sb: every attention over rows of bfloat16 values.</summary>
        BrainSpans,

        /// <summary>kv_write_s8: keys and values rounded into rows of int8 codes after their scale.</summary>
        CodesWrite,

        /// <summary>attention_spans_s8: every attention over rows of int8 codes after their scale.</summary>
        CodesSpans,

        /// <summary>attention_decode_sb: decoding attention over rows of bfloat16 values (its splits merged by attention_combine).</summary>
        BrainDecode,

        /// <summary>attention_decode_s8: decoding attention over rows of int8 codes after their scale (its splits merged by attention_combine).</summary>
        CodesDecode,

        /// <summary>norm_rope_heads_sb: the attention layer's heads (norms, rotation, layout) with the keys and values written into rows of bfloat16 values.</summary>
        BrainNormRope,

        /// <summary>norm_rope_heads_s8: the attention layer's heads with the keys and values written into rows of int8 codes after their scale.</summary>
        CodesNormRope,

        /// <summary>stored_widen_f32: the slots a prompt's rows can see of rows of int8 codes widened to float32 rows (a prompt's tiled pass over them).</summary>
        CodesWiden,

        /// <summary>stored_widen_f16: those slots widened to float16 rows, two values a word as the float16 cache's (its prompt lanes over them).</summary>
        CodesWidenHalf,
    }

    /// <summary>The number of <see cref="StoredForm"/>s.</summary>
    internal const int StoredForms = 10;

    /// <summary>The fused heads' form writing rows read as <paramref name="read"/>, or null where no kernel here writes them.</summary>
    internal static StoredForm? StoredNormRopeOf(PtxKernels.StoredRead read) => read switch
    {
        PtxKernels.StoredRead.Brain16 => StoredForm.BrainNormRope,
        PtxKernels.StoredRead.Codes8 => StoredForm.CodesNormRope,
        _ => null,
    };

    /// <summary>The decoding form of rows read as <paramref name="read"/>, or null where no kernel here reads them.</summary>
    internal static StoredForm? StoredDecodeOf(PtxKernels.StoredRead read) => read switch
    {
        PtxKernels.StoredRead.Brain16 => StoredForm.BrainDecode,
        PtxKernels.StoredRead.Codes8 => StoredForm.CodesDecode,
        _ => null,
    };

    /// <summary>The write and span forms of rows read as <paramref name="read"/>, or null where no kernel here reads them.</summary>
    internal static (StoredForm Write, StoredForm Spans)? StoredFormsOf(PtxKernels.StoredRead read) => read switch
    {
        PtxKernels.StoredRead.Brain16 => (StoredForm.BrainWrite, StoredForm.BrainSpans),
        PtxKernels.StoredRead.Codes8 => (StoredForm.CodesWrite, StoredForm.CodesSpans),
        _ => null,
    };

    /// <summary>Whether this backend's kernels read int8 rows of <paramref name="scales"/>: float32 scales, one a row or one a group.</summary>
    internal static bool CodesTake(PtxKernels.CodeScales scales) => !scales.Half;

    /// <summary>
    /// The stored cache's kernel of <paramref name="form"/> for workgroups of <paramref name="width"/>, as <see cref="Half"/>
    /// builds its own; int8 rows' forms for <paramref name="scales"/> (their kernels' names tagged with it).
    /// </summary>
    public static SpirvKernel Stored(StoredForm form, int width, int butterfly = 0, PtxKernels.CodeScales scales = default)
    {
        CheckWidth(width, butterfly);
        string tag = scales.Tag;
        return Building(width, butterfly, form switch
        {
            StoredForm.BrainWrite => BrainWrite,
            StoredForm.BrainSpans => static () => SpanAttention("attention_spans_sb", logSumExp: false, half: true, PtxKernels.StoredRead.Brain16),
            StoredForm.CodesWrite => () => CodesWrite(scales),
            StoredForm.CodesSpans => () => SpanAttention("attention_spans_s8" + tag, logSumExp: false, half: true, PtxKernels.StoredRead.Codes8, scales),
            StoredForm.BrainDecode => static () => Attention("attention_decode_sb", half: true, form: PtxKernels.StoredRead.Brain16),
            StoredForm.CodesDecode => () => Attention("attention_decode_s8" + tag, half: true, form: PtxKernels.StoredRead.Codes8, scales: scales),
            StoredForm.BrainNormRope => static () => NormRopeHeads("norm_rope_heads_sb", storedRows: PtxKernels.StoredRead.Brain16),
            StoredForm.CodesNormRope => () => NormRopeHeads("norm_rope_heads_s8" + tag, storedRows: PtxKernels.StoredRead.Codes8, scales: scales),
            StoredForm.CodesWiden => () => CodesWiden(scales, half: false),
            StoredForm.CodesWidenHalf => () => CodesWiden(scales, half: true),
            _ => throw new ArgumentOutOfRangeException(nameof(form), form, "A stored cache kernel's form."),
        });
    }

    // target[r, d] = the code of value d of int8 row r times its group's scale (as the span kernel reads a value) for the
    // rows r < rows = heads · capacity whose slot r mod capacity a prompt's rows can see (below position[0] + steps), each
    // exact in float32; the rows past it not written. Rows of 1 + dim / 4 words (a scale a row) or dim / G + dim / 4 (a
    // scale a group of G values, the scales first). An invocation a value; with `half` (stored_widen_f16) an invocation
    // two, the float32 values rounded to float16 into a word as the float16 cache's write rounds them (PackHalves).
    private static SpirvKernel CodesWiden(PtxKernels.CodeScales scales, bool half)
    {
        var k = new KernelBuilder((half ? "stored_widen_f16" : "stored_widen_f32") + scales.Tag, Block);
        var (source, target, position) = (k.Buffer("source"), k.Buffer("target"), k.Buffer("position"));
        var (rows, capacity, steps, dim) = (k.PushInt("rows"), k.PushInt("capacity"), k.PushInt("steps"), k.PushInt("dim"));
        int g = scales.Group;
        var groups = g == 0 ? k.Int(1) : dim / g;
        var words = groups + dim / 4;
        var limit = position[k.Int(0)].ToInt() + steps;
        if (half)
        {
            Grid(k, rows * (dim / 2), i =>
            {
                var (r, d) = (i / (dim / 2), i % (dim / 2) * 2);
                k.If(r % capacity < limit, () =>
                {
                    var at = r * words;
                    var scale = source[g == 0 ? at : at + d / g];
                    var word = source[at + groups + d / 4].AsInt();
                    target[i] = k.PackHalves(k.BitFieldSExtract(word, d % 4 * 8, k.Int(8)).ToFloat() * scale,
                        k.BitFieldSExtract(word, d % 4 * 8 + 8, k.Int(8)).ToFloat() * scale);
                });
            });
            return k.Build();
        }

        Grid(k, rows * dim, i =>
        {
            var (r, d) = (i / dim, i % dim);
            k.If(r % capacity < limit, () =>
            {
                var at = r * words;
                var scale = source[g == 0 ? at : at + d / g];
                var word = source[at + groups + d / 4].AsInt();
                target[i] = k.BitFieldSExtract(word, d % 4 * 8, k.Int(8)).ToFloat() * scale;
            });
        });
        return k.Build();
    }

    // cacheKeys[h, position[0] + t, w] = keys[h, t, 2w] and keys[h, t, 2w + 1] rounded to bfloat16 into one word, and the
    // values alike: one invocation a word, the keys' words then the values' (n = heads · steps · words each); slots past
    // the capacity are not written.
    private static SpirvKernel BrainWrite()
    {
        var k = new KernelBuilder("kv_write_sb", Block);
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
                k.If(value, () => cacheValues[at] = BrainBits(k, values[2 * j]) | BrainBits(k, values[2 * j + 1]) << 16,
                    () => cacheKeys[at] = BrainBits(k, keys[2 * j]) | BrainBits(k, keys[2 * j + 1]) << 16);
            });
        });
        return k.Build();
    }

    // A float32 rounded to bfloat16's bits (the low half; the high half zero): to nearest, a tie to the even code, an
    // infinity kept, a NaN bfloat16's quiet NaN of its sign, as the type's own writer (and CUDA's kv_write_sb) rounds.
    private static Val BrainBits(KernelBuilder k, Val x)
    {
        var bits = x.AsUInt();
        var nan = (bits & 0x7FFFFFFF) > k.UInt(0x7F800000);
        var rounded = (bits + (k.UInt(0x7FFF) + k.BitFieldUExtract(bits, 16, 1))) >> 16;
        var quiet = (k.BitFieldUExtract(bits, 31, 1) << 15) | 0x7FC0;
        return k.Select(nan, quiet, rounded);
    }

    // A word's bfloat16 value of half `parity` (0 the low half) as a float32: its bits the high half.
    private static Val BrainOf(KernelBuilder k, Val word, Val parity) => word.AsUInt().ShiftRight(parity.ShiftLeft(k.Int(4))).ShiftLeft(k.Int(16)).AsFloat();

    // sum + Σ_e query[queryAt + e] · key_e over a stage of TiledAttentionDepth dimensions, the key's bfloat16 values from
    // the staged words from wordAt (two a word, widened in registers), each term a fused multiply-add in dimension order.
    private static Val BrainDot(KernelBuilder k, SharedArray query, Val queryAt, SharedWords staged, Val wordAt, Val sum)
    {
        for (int e = 0; e < TiledAttentionDepth / 2; e++)
        {
            var word = staged[wordAt + e].AsUInt();
            sum = k.Fma(query[queryAt + 2 * e], (word << 16).AsFloat(), sum);
            sum = k.Fma(query[queryAt + (2 * e + 1)], (word >> 16 << 16).AsFloat(), sum);
        }

        return sum;
    }

    // sum + Σ_e query[queryAt + e] · code_e over a stage of TiledAttentionDepth dimensions, the key's int8 codes from the
    // staged words from wordAt (four a word, the lowest byte the first, each sign-extended in a register).
    private static Val CodesDot(KernelBuilder k, SharedArray query, Val queryAt, SharedWords staged, Val wordAt, Val sum)
    {
        for (int e = 0; e < TiledAttentionDepth / 4; e++)
        {
            var word = staged[wordAt + e].AsInt();
            for (int b = 0; b < 4; b++)
            {
                sum = k.Fma(query[queryAt + (4 * e + b)], k.BitFieldSExtract(word, 8 * b, 8).ToFloat(), sum);
            }
        }

        return sum;
    }

    // sum + Σ_i scale(i) · Σ_e query[queryAt + e] · code_e over a stage of TiledAttentionDepth dimensions in groups of g
    // (a power of two from 4 to 32): each group's dot (as CodesDot's, in dimension order) scaled once by `scale`(i), the
    // key's scale of the stage's group i.
    private static Val CodesDotGrouped(KernelBuilder k, SharedArray query, Val queryAt, SharedWords staged, Val wordAt, Val sum, int g, Func<int, Val> scale)
    {
        for (int i = 0; i < TiledAttentionDepth / g; i++)
        {
            Val part = k.Float(0f);
            for (int e = i * (g / 4); e < (i + 1) * (g / 4); e++)
            {
                var word = staged[wordAt + e].AsInt();
                for (int b = 0; b < 4; b++)
                {
                    part = k.Fma(query[queryAt + (4 * e + b)], k.BitFieldSExtract(word, 8 * b, 8).ToFloat(), part);
                }
            }

            sum = k.Fma(part, scale(i), sum);
        }

        return sum;
    }

    // Keys and values [heads, steps, dim] rounded into caches of rows of 1 + dim / 4 words at slots position[0] + s
    // (slots past the capacity are not written): a workgroup a row, the keys' rows then the values' (rows = 2 · heads ·
    // steps), as KeyValueLayouts.RoundRows rounds it: the row's largest magnitude by the workgroup, its scale that over 127,
    // each code the nearest of value / scale, a tie to even, within ±127 (a row of zeros: scale and codes 0). The divisions
    // are correctly rounded (DividedExactly), as the host's: the same bits on every device.
    //
    // With a scale a group of G values (`scales`): rows of dim / G + dim / 4 words, the scales first: an invocation a group
    // (the row's groups over the workgroup), the group's largest magnitude, its scale, then its G / 4 words of codes, each
    // as above (KeyValueLayouts.RoundRows' rounding a group at a time).
    private static SpirvKernel CodesWrite(PtxKernels.CodeScales scales)
    {
        if (scales == PtxKernels.CodeScales.Row)
        {
            return CodesWrite();
        }

        int g = scales.Group;
        var k = new KernelBuilder("kv_write_s8" + scales.Tag, Block);
        var (keys, values, cacheKeys, cacheValues, position) = (k.Buffer("keys"), k.Buffer("values"), k.Buffer("cacheKeys"), k.Buffer("cacheValues"),
            k.Buffer("position"));
        var (heads, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var lane = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var n = heads * steps;
        var groups = dim / g;
        var words = groups + dim / 4;
        EachRow(k, 2 * n, row =>
        {
            var value = row >= n;
            var j = k.Select(value, row - n, row);
            var (h, t) = (j / steps, j % steps);
            var slot = start + t;
            k.If(slot < capacity, () =>
            {
                var at = (h * capacity + slot) * words;
                k.For(lane, groups, Block, gi =>
                {
                    Val Read(int e)
                    {
                        var x = k.Local(ScalarKind.Float);
                        k.If(value, () => x.V = values[j * dim + gi * g + e], () => x.V = keys[j * dim + gi * g + e]);
                        return x.V;
                    }

                    var largest = k.Local(0f);
                    for (int e = 0; e < g; e++)
                    {
                        largest.V = k.Max(largest.V, k.Abs(Read(e)));
                    }

                    var scale = DividedExactly(k, largest.V, k.Float(127f));
                    var zero = largest.V.Eq(k.Float(0f));
                    k.If(value, () => cacheValues[at + gi] = scale, () => cacheKeys[at + gi] = scale);
                    for (int w = 0; w < g / 4; w++)
                    {
                        var packed = k.Local(k.UInt(0));
                        for (int b = 0; b < 4; b++)
                        {
                            var x = Read(4 * w + b);
                            var magnitude = k.RoundEven(DividedExactly(k, k.Abs(x), scale));
                            var code = k.Min(magnitude, k.Float(127f)).ToInt();
                            var signed = k.Select(x < 0f, k.Int(0) - code, code);
                            var stored = k.Select(zero, k.Int(0), signed);
                            packed.V = packed.V | (stored.AsUInt() & 0xFF) << 8 * b;
                        }

                        int word = w;
                        k.If(value, () => cacheValues[at + groups + gi * (g / 4) + word] = packed.V, () => cacheKeys[at + groups + gi * (g / 4) + word] = packed.V);
                    }
                });
            });
        });
        return k.Build();
    }

    private static SpirvKernel CodesWrite()
    {
        var k = new KernelBuilder("kv_write_s8", Block);
        var (keys, values, cacheKeys, cacheValues, position) = (k.Buffer("keys"), k.Buffer("values"), k.Buffer("cacheKeys"), k.Buffer("cacheValues"),
            k.Buffer("position"));
        var (heads, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var scratch = k.Shared("scratch", Block);
        var lane = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var n = heads * steps;
        var words = dim / 4 + 1;
        EachRow(k, 2 * n, row =>
        {
            var value = row >= n;
            var j = k.Select(value, row - n, row);
            var (h, t) = (j / steps, j % steps);
            var slot = start + t;
            var largest = k.Local(0f);
            k.For(lane, dim, Block, e =>
            {
                var x = k.Local(ScalarKind.Float);
                k.If(value, () => x.V = values[j * dim + e], () => x.V = keys[j * dim + e]);
                largest.V = k.Max(largest.V, k.Abs(x.V));
            });
            var top = k.ReduceMax(scratch, largest.V);                       // its barriers keep the row's reads apart
            var scale = DividedExactly(k, top, k.Float(127f));
            var zero = top.Eq(k.Float(0f));
            k.If(slot < capacity, () =>
            {
                var at = (h * capacity + slot) * words;
                k.If(lane.Eq(0), () => k.If(value, () => cacheValues[at] = scale, () => cacheKeys[at] = scale));
                k.For(lane, dim / 4, Block, w =>
                {
                    var packed = k.Local(k.UInt(0));
                    for (int b = 0; b < 4; b++)
                    {
                        var x = k.Local(ScalarKind.Float);
                        var e = w * 4 + b;
                        k.If(value, () => x.V = values[j * dim + e], () => x.V = keys[j * dim + e]);
                        var magnitude = k.RoundEven(DividedExactly(k, k.Abs(x.V), scale));
                        var code = k.Min(magnitude, k.Float(127f)).ToInt();
                        var signed = k.Select(x.V < 0f, k.Int(0) - code, code);
                        var stored = k.Select(zero, k.Int(0), signed);
                        packed.V = packed.V | (stored.AsUInt() & 0xFF) << 8 * b;
                    }

                    k.If(value, () => cacheValues[at + 1 + w] = packed.V, () => cacheKeys[at + 1 + w] = packed.V);
                });
            });
            k.Barrier();                                                      // the scratch read before the next row writes it
        });
        return k.Build();
    }

    // a / b correctly rounded (to nearest, a tie to the even mantissa) for a ≥ 0 and b > 0, both normal and the quotient
    // normal, by integer long division of the mantissas (25 quotient bits and the remainder): the bits IEEE division
    // gives, which the device's own division (2.5 ulp on Vulkan) does not promise. 0 for a = 0; past the normal range the
    // device's division (such values never reach a key/value cache's scale).
    private static Val DividedExactly(KernelBuilder k, Val a, Val b)
    {
        var (ua, ub) = (a.AsUInt(), b.AsUInt());
        var (ea, eb) = (k.BitFieldUExtract(ua, 23, 8).AsInt(), k.BitFieldUExtract(ub, 23, 8).AsInt());
        var ma = k.Local(ua & 0x7FFFFF | 0x800000);
        var mb = ub & 0x7FFFFF | 0x800000;
        var exponent = k.Local(ea - eb + 127);
        k.If(ma.V < mb, () =>
        {
            ma.V = ma.V << 1;
            exponent.V = exponent.V - 1;
        });

        // The quotient of ma / mb in [1, 2) to 25 bits: 24 of the mantissa, one guard; the remainder's sign the sticky bit.
        var quotient = k.Local(k.UInt(0));
        var remainder = k.Local(ma.V);
        for (int i = 0; i < 25; i++)
        {
            var bit = remainder.V >= mb;
            quotient.V = quotient.V << 1 | k.Select(bit, k.UInt(1), k.UInt(0));
            remainder.V = (remainder.V - k.Select(bit, mb, k.UInt(0))) << 1;
        }

        var mantissa = k.Local(quotient.V >> 1);
        var up = (quotient.V & 1).Ne(k.UInt(0)) & (remainder.V.Ne(k.UInt(0)) | (mantissa.V & 1).Ne(k.UInt(0)));
        k.If(up, () => mantissa.V = mantissa.V + 1);
        k.If(mantissa.V.Eq(k.UInt(0x1000000)), () =>
        {
            mantissa.V = mantissa.V >> 1;
            exponent.V = exponent.V + 1;
        });

        var exact = (exponent.V.AsUInt() << 23 | mantissa.V & 0x7FFFFF).AsFloat();
        var normal = (ea > 0) & (eb > 0) & (ea < 255) & (eb < 255) & (exponent.V > 0) & (exponent.V < 255);
        return k.Select(a.Eq(k.Float(0f)), k.Float(0f), k.Select(normal, exact, a / b));
    }
}
