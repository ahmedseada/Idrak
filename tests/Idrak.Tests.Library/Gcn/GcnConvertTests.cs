// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's copies between element types in GCN (GcnKernels.Convert.cs), run by the GCN interpreter against the CPU's own
// Copy between storages of the same types, word for word: every float16 and bfloat16 code read to float32, float32's
// rounding edges written to float16, bfloat16 and int32 (an odd count, so the last 16-bit word's other half stays), int32's
// edges read. Each on gfx90c, gfx906, gfx1030, gfx1100 and gfx1201 (assembled with the attention and shape kernels), on two grids
// and wave orders to give the same bits.
internal abstract partial class Tests
{
    // y's words after the CPU copies x's first n values into y's type (null: a storage of floats), x and y given as words.
    private static float[] CpuConverted(IElementType? from, float[] fromWords, int n, IElementType? to, float[] toWords)
    {
        var cpu = CpuBackend.Instance;
        var x = from is null ? cpu.Allocate(n, false) : cpu.Allocate(from, n, false);
        var y = to is null ? cpu.Allocate(n, false) : cpu.Allocate(to, n, false);
        try
        {
            cpu.Upload(fromWords, x);
            cpu.Upload(toWords, y);
            cpu.Copy(x, y, n);
            var words = new float[toWords.Length];
            cpu.Download(y, words);
            return words;
        }
        finally
        {
            x.Release();
            y.Release();
        }
    }

    internal static void GcnConvertCopies(Device device)
    {
        _ = device;
        var random = new Random(67);
        float B(uint bits) => BitConverter.UInt32BitsToSingle(bits);

        // float32's edges for every rounding written: zeros, float16's largest, the ties and overflow past it, infinities,
        // NaNs with payloads of either sign, float16's subnormals and their ties, float32's subnormals, bfloat16's ties and
        // largest, int32's ties and its range's ends, then spread values; an odd count.
        float[] edges =
        [
            0f, -0f, 1f, -1f, 65504f, 65519.996f, 65520f, -65520f, 65536f, 1e5f, float.PositiveInfinity, float.NegativeInfinity, float.NaN, B(0x7fa12345), B(0xff812345),
            B(0x7f800001), 5.9604645e-08f, 2.9802322e-08f, -2.9802326e-08f, 8.940697e-08f, 6.1035156e-05f, 6.097555e-05f, 1e-40f, -3e-39f, B(0x3f808000), B(0x3f818000),
            B(0x3f808001), 3.3895314e38f, 3.3961775e38f, float.MaxValue, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, -0.4f, 2147483520f, 2147483648f, -2147483648f,
            -2147483904f, 1e10f, -1e10f, 16777217f, 4.5f, -7.5f,
        ];
        float[] floats = [.. edges, .. RowsRandom(random, 1001, 3000f), .. RowsRandom(random, 400, 1e-6f)];
        if (floats.Length % 2 == 0)
        {
            floats = [.. floats, 0.75f];
        }

        int n = floats.Length, halfWords = (n + 1) / 2;
        float[] codes = new float[32768];                                       // every 16-bit code, two a word
        for (int i = 0; i < codes.Length; i++)
        {
            codes[i] = B((uint)(2 * i) | (uint)(2 * i + 1) << 16);
        }

        float[] ints = [.. new[] { int.MinValue, int.MaxValue, 16777217, 16777219, -16777217, 0, -1, 1, 33554435, int.MinValue + 1 }.Select(BitConverter.Int32BitsToSingle),
            .. Enumerable.Range(0, 997).Select(_ => BitConverter.Int32BitsToSingle(random.Next(int.MinValue, int.MaxValue)))];
        var f16 = Idrak.Abstraction.Types.F16.Type;
        var bf16 = Idrak.Abstraction.Types.BF16.Type;
        var i32 = Idrak.Abstraction.Types.I32.Type;
        var cases = new (string Kernel, IElementType? From, IElementType? To, float[] Source, int Count, int Words)[]
        {
            ("convert_f32_f16", null, f16, floats, n, halfWords),
            ("convert_f32_bf16", null, bf16, floats, n, halfWords),
            ("convert_f16_f32", f16, null, codes, 65536, 65536),
            ("convert_bf16_f32", bf16, null, codes, 65536, 65536),
            ("convert_f32_i32", null, i32, floats, n, n),
            ("convert_i32_f32", i32, null, ints, ints.Length, ints.Length),
        };
        foreach (var (kernel, from, to, source, count, words) in cases)
        {
            NativeKind Kind(IElementType? t) => t is null ? NativeKind.Float32 : NativeKinds.Of(t.Description);
            Check(HipBackend.ConvertKernelName(Kind(from), Kind(to)) == kernel, $"{kernel}: the kernel HipBackend picks for {from?.Name ?? "float32"} to {to?.Name ?? "float32"}");
            float[] before = RowsRandom(random, words, 1f);                      // y's words before: an odd count's last half kept
            float[] expected = CpuConverted(from, source, count, to, before);
            foreach (var isa in AttentionIsas)
            {
                float[][] inputs = [source, before];
                float[][] first = RowsOnGcn(inputs, (m, a) => AttentionDispatch(kernel, isa, m, (2, 1), 1, a[0], a[1], (ulong)count));
                float[][] again = RowsOnGcn(inputs, (m, a) => AttentionDispatch(kernel, isa, m, ((count + 255) / 256, 1), 7, a[0], a[1], (ulong)count));
                RowsSameBits(first, again, $"{kernel} ({isa})");
                var want = MemoryMarshal.Cast<float, uint>(expected.AsSpan());
                var got = MemoryMarshal.Cast<float, uint>(first[1].AsSpan());
                int differ = 0, at = -1;
                for (int i = 0; i < want.Length; i++)
                {
                    if (want[i] != got[i])
                    {
                        differ++;
                        at = at < 0 ? i : at;
                    }
                }

                Check(differ == 0, $"{kernel} ({isa}): {differ} of {want.Length} words differ from the CPU's copy; the first, word {at}: 0x{(at < 0 ? 0 : got[at]):X8}, the CPU's "
                                   + $"0x{(at < 0 ? 0 : want[at]):X8} (from 0x{(at < 0 ? 0 : MemoryMarshal.Cast<float, uint>(source.AsSpan())[Math.Min(at, source.Length - 1)]):X8})");
            }
        }

        Check(HipBackend.ConvertKernelName(NativeKind.Float16, NativeKind.BFloat16) is null && HipBackend.ConvertKernelName(NativeKind.Int8, NativeKind.Float32) is null
              && HipBackend.ConvertKernelName(NativeKind.Float32, NativeKind.Float64) is null, "the other pairs: no kernel (the host's copy)");
    }
}
