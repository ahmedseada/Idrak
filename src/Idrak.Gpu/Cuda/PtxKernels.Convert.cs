// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// A copy between element types on the device (CudaBackend.Convert.cs): each value read as the host reads it into float64
// and written as the host writes it (CpuBackend.CopyValues), so the bits are the host's.
internal static partial class PtxKernels
{
    /// <summary>The copy between element types' kernel name.</summary>
    internal const string ConvertValuesName = "convert_values";

    /// <summary>
    /// y[i] = x[i] written in y's type, a thread a value. Each side's type is a field of bits (<c>p_from</c>, <c>p_to</c>):
    /// its form in bits 0-3 (0 binary32, also a storage of floats; 1 binary64; 2 an integer; 3 a float of 8 or 16 bits),
    /// its bytes in 4-7, signed 8, subnormals 9, specials 10-11 (0 none, 1 IEEE's, 2 the all-ones code a NaN), a NaN's code
    /// taking the sign 12, the exponent's bits 16-23 and the mantissa's 24-31; and its exponent bias (<c>p_fbias</c>,
    /// <c>p_tbias</c>). The read, as the host's (DescribedReader, NumberType.Value): binary32 widened (a NaN quieted, its
    /// payload and sign kept, as x86's conversion), binary64 as it is, an integer exactly (64 bits rounded to nearest, ties
    /// to even), a small float by its fields (a NaN the host's double.NaN, negated where the code is negative). The write,
    /// as the host's (WideNumber): binary32 rounded to nearest even (a NaN quieted with its payload's top bits and sign),
    /// binary64 as it is, an integer rounded to nearest even and held to its range (a NaN 0), a small float rounded to
    /// nearest even from its fields and the destination's codes the host gives (<c>p_tlargest</c>, <c>p_tover</c> the
    /// magnitude past which a value is out of range, <c>p_tinf</c> its code, <c>p_tnan</c> a NaN's, <c>p_tsign</c> the sign's
    /// bit, <c>p_tzero</c> and <c>p_tzneg</c> a zero's). Plain PTX (6.0, sm_50): it loads everywhere.
    /// </summary>
    internal static string ConvertValues(PtxHeader header) => $$"""
        .version {{header.Version("6.0")}}
        .target {{header.Target("sm_50")}}
        .address_size 64
        .visible .entry {{ConvertValuesName}}(
            .param .u64 p_x, .param .u64 p_y, .param .u32 p_n, .param .u32 p_from, .param .s32 p_fbias, .param .u32 p_to, .param .s32 p_tbias,
            .param .u64 p_tlargest, .param .f64 p_tover, .param .u64 p_tinf, .param .u64 p_tnan, .param .u64 p_tsign, .param .u64 p_tzero,
            .param .u64 p_tzneg
        )
        {{EntryOpen()}}
            .reg .pred %p<24>;
            .reg .b32 %r<48>;
            .reg .b64 %rd<48>;
            .reg .f64 %d<12>;
            .reg .f32 %f<4>;
            mov.u32 %r0, %ctaid.x;
            mov.u32 %r1, %ntid.x;
            mov.u32 %r2, %tid.x;
            mad.lo.u32 %r3, %r0, %r1, %r2;
            ld.param.u32 %r4, [p_n];
            setp.ge.u32 %p0, %r3, %r4;
            @%p0 bra DONE;
            ld.param.u32 %r5, [p_from];
            ld.param.u32 %r6, [p_to];

            // ---- the source value's bits (%rd2), its byte count %r8
            and.b32 %r7, %r5, 15;
            bfe.u32 %r8, %r5, 4, 4;
            ld.param.u64 %rd0, [p_x];
            cvta.to.global.u64 %rd0, %rd0;
            mul.wide.u32 %rd1, %r3, %r8;
            add.u64 %rd1, %rd1, %rd0;
            setp.eq.u32 %p1, %r8, 1;
            @%p1 bra LOAD1;
            setp.eq.u32 %p1, %r8, 2;
            @%p1 bra LOAD2;
            setp.eq.u32 %p1, %r8, 4;
            @%p1 bra LOAD4;
            ld.global.u64 %rd2, [%rd1];
            bra LOADED;
        LOAD1:
            ld.global.u8 %r9, [%rd1];
            cvt.u64.u32 %rd2, %r9;
            bra LOADED;
        LOAD2:
            ld.global.u16 %r9, [%rd1];
            cvt.u64.u32 %rd2, %r9;
            bra LOADED;
        LOAD4:
            ld.global.u32 %r9, [%rd1];
            cvt.u64.u32 %rd2, %r9;
        LOADED:

            // ---- the value as float64 (%d0)
            setp.eq.u32 %p1, %r7, 0;
            @%p1 bra READ32;
            setp.eq.u32 %p1, %r7, 1;
            @%p1 bra READ64;
            setp.eq.u32 %p1, %r7, 2;
            @%p1 bra READINT;

            // a small float by its fields (NumberType.Value): %r13 exponent bits, %r14 mantissa bits, %r15 bias
            bfe.u32 %r13, %r5, 16, 8;
            bfe.u32 %r14, %r5, 24, 8;
            ld.param.s32 %r15, [p_fbias];
            bfe.u32 %r16, %r5, 10, 2;
            bfe.u32 %r10, %r5, 8, 1;
            setp.ne.u32 %p3, %r10, 0;
            shl.b32 %r11, %r8, 3;
            sub.u32 %r17, %r11, 1;
            shr.u64 %rd7, %rd2, %r17;
            and.b64 %rd7, %rd7, 1;
            setp.ne.u64 %p4, %rd7, 0;
            and.pred %p4, %p4, %p3;
            selp.u32 %r18, %r17, %r11, %p3;
            mov.u64 %rd8, 1;
            shl.b64 %rd8, %rd8, %r18;
            sub.u64 %rd8, %rd8, 1;
            and.b64 %rd9, %rd2, %rd8;
            shr.u64 %rd10, %rd9, %r14;
            mov.u64 %rd11, 1;
            shl.b64 %rd11, %rd11, %r14;
            sub.u64 %rd12, %rd11, 1;
            and.b64 %rd12, %rd9, %rd12;
            mov.u64 %rd13, 1;
            shl.b64 %rd13, %rd13, %r13;
            sub.u64 %rd13, %rd13, 1;
            setp.eq.u32 %p5, %r16, 1;
            setp.eq.u64 %p6, %rd10, %rd13;
            and.pred %p5, %p5, %p6;
            @!%p5 bra SMALL_ALLONES;
            setp.eq.u64 %p6, %rd12, 0;
            selp.b64 %rd14, 0x7FF0000000000000, 0xFFF8000000000000, %p6;
            bra SMALL_SIGN;
        SMALL_ALLONES:
            setp.eq.u32 %p5, %r16, 2;
            setp.eq.u64 %p6, %rd9, %rd8;
            and.pred %p5, %p5, %p6;
            @!%p5 bra SMALL_NUMBER;
            mov.b64 %rd14, 0xFFF8000000000000;
            bra SMALL_SIGN;
        SMALL_NUMBER:
            bfe.u32 %r19, %r5, 9, 1;
            setp.ne.u32 %p7, %r19, 0;
            setp.eq.u64 %p6, %rd10, 0;
            and.pred %p7, %p7, %p6;
            cvt.u32.u64 %r20, %rd10;
            // subnormal: m · 2^(1 - bias - M); else (2^M | m) · 2^(e - bias - M)
            selp.u32 %r20, 1, %r20, %p7;
            sub.s32 %r21, %r20, %r15;
            sub.s32 %r21, %r21, %r14;
            or.b64 %rd15, %rd12, %rd11;
            selp.b64 %rd15, %rd12, %rd15, %p7;
            add.s32 %r21, %r21, 1023;
            cvt.u64.u32 %rd16, %r21;
            shl.b64 %rd16, %rd16, 52;
            mov.b64 %d1, %rd16;
            cvt.rn.f64.u64 %d2, %rd15;
            mul.rn.f64 %d2, %d2, %d1;
            mov.b64 %rd14, %d2;
        SMALL_SIGN:
            @%p4 xor.b64 %rd14, %rd14, 0x8000000000000000;
            mov.b64 %d0, %rd14;
            bra WRITE;
        READ32:
            cvt.u32.u64 %r10, %rd2;
            mov.b32 %f0, %r10;
            testp.notanumber.f32 %p2, %f0;
            @%p2 bra READ32_NAN;
            cvt.f64.f32 %d0, %f0;
            bra WRITE;
        READ32_NAN:
            and.b64 %rd4, %rd2, 0x80000000;
            shl.b64 %rd4, %rd4, 32;
            and.b64 %rd5, %rd2, 0x7FFFFF;
            shl.b64 %rd5, %rd5, 29;
            or.b64 %rd4, %rd4, %rd5;
            or.b64 %rd4, %rd4, 0x7FF8000000000000;
            mov.b64 %d0, %rd4;
            bra WRITE;
        READ64:
            mov.b64 %d0, %rd2;
            bra WRITE;
        READINT:
            shl.b32 %r11, %r8, 3;
            mov.u32 %r12, 64;
            sub.u32 %r12, %r12, %r11;
            bfe.u32 %r10, %r5, 8, 1;
            setp.ne.u32 %p3, %r10, 0;
            @!%p3 bra READUINT;
            shl.b64 %rd6, %rd2, %r12;
            shr.s64 %rd6, %rd6, %r12;
            cvt.rn.f64.s64 %d0, %rd6;
            bra WRITE;
        READUINT:
            cvt.rn.f64.u64 %d0, %rd2;

            // ---- the value written in y's type (%rd30, its low bytes stored)
        WRITE:
            mov.b64 %rd20, %d0;
            and.b32 %r22, %r6, 15;
            bfe.u32 %r23, %r6, 4, 4;
            ld.param.u64 %rd21, [p_y];
            cvta.to.global.u64 %rd21, %rd21;
            mul.wide.u32 %rd22, %r3, %r23;
            add.u64 %rd21, %rd21, %rd22;
            testp.notanumber.f64 %p8, %d0;
            shr.u64 %rd23, %rd20, 63;
            setp.ne.u64 %p9, %rd23, 0;
            setp.eq.u32 %p1, %r22, 0;
            @%p1 bra WRITE32;
            setp.eq.u32 %p1, %r22, 1;
            @%p1 bra WRITE64;
            setp.eq.u32 %p1, %r22, 2;
            @%p1 bra WRITEINT;

            // a small float (WideNumber.Float): %r24 exponent bits, %r25 mantissa bits, %r26 bias
            bfe.u32 %r24, %r6, 16, 8;
            bfe.u32 %r25, %r6, 24, 8;
            ld.param.s32 %r26, [p_tbias];
            bfe.u32 %r27, %r6, 8, 1;
            setp.ne.u32 %p10, %r27, 0;
            bfe.u32 %r28, %r6, 9, 1;
            setp.ne.u32 %p11, %r28, 0;
            ld.param.u64 %rd24, [p_tsign];
            and.pred %p12, %p9, %p10;
            selp.b64 %rd25, %rd24, 0, %p12;
            @!%p8 bra SMALLW_NUMBER;
            ld.param.u64 %rd30, [p_tnan];
            bfe.u32 %r29, %r6, 12, 1;
            setp.ne.u32 %p13, %r29, 0;
            @%p13 or.b64 %rd30, %rd30, %rd25;
            bra STORE;
        SMALLW_NUMBER:
            setp.le.f64 %p13, %d0, 0d0000000000000000;
            @%p10 bra SMALLW_RANGE;
            mov.u64 %rd30, 0;
            @%p13 bra STORE;
        SMALLW_RANGE:
            abs.f64 %d3, %d0;
            ld.param.f64 %d4, [p_tover];
            ld.param.u64 %rd26, [p_tlargest];
            setp.gt.f64 %p14, %d4, 0d0000000000000000;
            setp.ge.f64 %p15, %d3, %d4;
            and.pred %p14, %p14, %p15;
            setp.gt.f64 %p15, %d0, 0d0000000000000000;
            or.pred %p15, %p15, %p10;
            and.pred %p14, %p14, %p15;
            setp.gt.f64 %p15, %d3, %d4;
            and.b64 %rd27, %rd26, 1;
            setp.ne.u64 %p16, %rd27, 0;
            or.pred %p15, %p15, %p16;
            and.pred %p14, %p14, %p15;
            @!%p14 bra SMALLW_ZERO;
            ld.param.u64 %rd30, [p_tinf];
            or.b64 %rd30, %rd30, %rd25;
            bra STORE;
        SMALLW_ZERO:
            setp.eq.f64 %p15, %d3, 0d0000000000000000;
            @!%p15 bra SMALLW_FINITE;
            ld.param.u64 %rd30, [p_tzero];
            @%p12 ld.param.u64 %rd30, [p_tzneg];
            bra STORE;
        SMALLW_FINITE:
            // e = ILogB(a) (a double below the normals: below any small float's least), least = 1 - bias (subnormals) or -bias
            mov.b64 %rd28, %d3;
            shr.u64 %rd29, %rd28, 52;
            cvt.u32.u64 %r30, %rd29;
            sub.s32 %r30, %r30, 1023;
            setp.eq.u64 %p17, %rd29, 0;
            @%p17 mov.s32 %r30, -1075;
            neg.s32 %r31, %r26;
            selp.s32 %r32, 1, 0, %p11;
            add.s32 %r31, %r31, %r32;
            setp.lt.s32 %p17, %r30, %r31;
            @!%p17 bra SMALLW_NORMAL;
            mov.u64 %rd31, 0;
            @!%p11 bra SMALLW_CODE;
            sub.s32 %r33, %r25, %r31;
            add.s32 %r33, %r33, 1023;
            cvt.u64.u32 %rd32, %r33;
            shl.b64 %rd32, %rd32, 52;
            mov.b64 %d5, %rd32;
            mul.rn.f64 %d6, %d3, %d5;
            cvt.rni.f64.f64 %d6, %d6;
            cvt.rzi.u64.f64 %rd31, %d6;
            bra SMALLW_CODE;
        SMALLW_NORMAL:
            sub.s32 %r33, %r25, %r30;
            add.s32 %r33, %r33, 1023;
            cvt.u64.u32 %rd32, %r33;
            shl.b64 %rd32, %rd32, 52;
            mov.b64 %d5, %rd32;
            mul.rn.f64 %d6, %d3, %d5;
            cvt.rni.f64.f64 %d7, %d6;
            // a mantissa of no bits: s = 1.5 is a tie, to the even code (e + bias even: 1, else 2)
            setp.eq.u32 %p18, %r25, 0;
            setp.eq.f64 %p19, %d6, 0d3FF8000000000000;
            and.pred %p18, %p18, %p19;
            @!%p18 bra SMALLW_ROUNDED;
            add.s32 %r34, %r30, %r26;
            and.b32 %r34, %r34, 1;
            setp.eq.u32 %p19, %r34, 0;
            selp.f64 %d7, 0d3FF0000000000000, 0d4000000000000000, %p19;
        SMALLW_ROUNDED:
            cvt.rzi.u64.f64 %rd33, %d7;
            mov.u64 %rd34, 1;
            shl.b64 %rd34, %rd34, %r25;
            shl.b64 %rd35, %rd34, 1;
            setp.ge.u64 %p19, %rd33, %rd35;
            @%p19 add.s32 %r30, %r30, 1;
            @%p19 mov.u64 %rd33, %rd34;
            add.s32 %r35, %r30, %r26;
            cvt.u64.u32 %rd36, %r35;
            shl.b64 %rd36, %rd36, %r25;
            sub.u64 %rd33, %rd33, %rd34;
            or.b64 %rd31, %rd36, %rd33;
        SMALLW_CODE:
            min.u64 %rd31, %rd31, %rd26;
            or.b64 %rd30, %rd31, %rd25;
            bra STORE;

        WRITE32:
            @%p8 bra WRITE32_NAN;
            cvt.rn.f32.f64 %f1, %d0;
            mov.b32 %r36, %f1;
            cvt.u64.u32 %rd30, %r36;
            bra STORE;
        WRITE32_NAN:
            shr.u64 %rd30, %rd20, 29;
            and.b64 %rd30, %rd30, 0x7FFFFF;
            or.b64 %rd30, %rd30, 0x7FC00000;
            @%p9 or.b64 %rd30, %rd30, 0x80000000;
            bra STORE;
        WRITE64:
            mov.b64 %rd30, %rd20;
            bra STORE;
        WRITEINT:
            mov.u64 %rd30, 0;
            @%p8 bra STORE;
            shl.b32 %r37, %r23, 3;
            bfe.u32 %r38, %r6, 8, 1;
            cvt.rni.f64.f64 %d8, %d0;
            setp.ne.u32 %p20, %r38, 0;
            @!%p20 bra WRITEUINT;
            // top = 2^(bits - 1): past it the largest, at or below -top the least
            sub.u32 %r39, %r37, 1;
            add.u32 %r40, %r39, 1023;
            cvt.u64.u32 %rd37, %r40;
            shl.b64 %rd37, %rd37, 52;
            mov.b64 %d9, %rd37;
            neg.f64 %d10, %d9;
            mov.u64 %rd38, 1;
            shl.b64 %rd38, %rd38, %r39;
            setp.ge.f64 %p21, %d8, %d9;
            @%p21 sub.u64 %rd30, %rd38, 1;
            @%p21 bra STORE;
            setp.le.f64 %p21, %d8, %d10;
            @%p21 neg.s64 %rd30, %rd38;
            @%p21 bra STORE;
            cvt.rzi.s64.f64 %rd30, %d8;
            bra STORE;
        WRITEUINT:
            setp.le.f64 %p21, %d8, 0d0000000000000000;
            @%p21 bra STORE;
            add.u32 %r40, %r37, 1023;
            cvt.u64.u32 %rd37, %r40;
            shl.b64 %rd37, %rd37, 52;
            mov.b64 %d9, %rd37;
            setp.ge.f64 %p21, %d8, %d9;
            @!%p21 bra WRITEUINT_IN;
            mov.u64 %rd38, 1;
            shl.b64 %rd38, %rd38, %r37;
            sub.u64 %rd30, %rd38, 1;
            setp.eq.u32 %p22, %r37, 64;
            @%p22 mov.u64 %rd30, 0xFFFFFFFFFFFFFFFF;
            bra STORE;
        WRITEUINT_IN:
            cvt.rzi.u64.f64 %rd30, %d8;

            // ---- y's bytes
        STORE:
            setp.eq.u32 %p1, %r23, 1;
            @%p1 bra STORE1;
            setp.eq.u32 %p1, %r23, 2;
            @%p1 bra STORE2;
            setp.eq.u32 %p1, %r23, 4;
            @%p1 bra STORE4;
            st.global.u64 [%rd21], %rd30;
            bra DONE;
        STORE1:
            cvt.u32.u64 %r41, %rd30;
            st.global.u8 [%rd21], %r41;
            bra DONE;
        STORE2:
            cvt.u32.u64 %r41, %rd30;
            st.global.u16 [%rd21], %r41;
            bra DONE;
        STORE4:
            cvt.u32.u64 %r41, %rd30;
            st.global.u32 [%rd21], %r41;
        DONE:
            ret;
        }
        """;
}
