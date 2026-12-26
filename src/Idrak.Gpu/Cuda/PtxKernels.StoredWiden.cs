// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// A cache of int8 rows widened to float32 for a prompt's tiled pass (CudaBackend.StoredKeyValues.cs: AttentionTiledStored):
// each value its code times its group's scale (one a row, or one a group of 4 to 32 values, float32 or float16:
// CodeScales), as the span kernel reads a value, written into rows of float32 values for the float32 cache's tiled
// kernels. Only the slots a prompt's rows can see are written: those before position[0] + steps.
internal static partial class PtxKernels
{
    /// <summary>The widening kernel's threads a block (it declares them).</summary>
    internal const int StoredWidenThreads = 256;

    /// <summary>The widening kernel's parameters: the rows, the float32 rows, position, rows, capacity, steps.</summary>
    internal const int StoredWidenParameterCount = 6;

    /// <summary>The widening kernel's name for a head size and form of scales (<paramref name="half"/>: to float16).</summary>
    internal static string StoredWidenName(int dim, CodeScales scales, bool half = false) =>
        string.Create(CultureInfo.InvariantCulture, $"stored_widen_{(half ? "f16" : "f32")}_d{dim}{scales.Tag}");

    /// <summary>
    /// The module (PTX 6.0, sm_50) of <see cref="StoredWidenName"/>: a thread a word of four codes (row r = t / (dim / 4) of
    /// the cache's [rows] rows, its slot r mod capacity), each code times its group's scale (cvt.rn.f32.s32, mul.rn.f32),
    /// the four written as one 16-byte store to row r of float32 values; a slot at or past position[0] + steps is left as
    /// it is. Grid: rows · dim / 4 / StoredWidenThreads blocks of StoredWidenThreads threads. <paramref name="dim"/> is a
    /// multiple of 4, and of the group where the scales are a group's. With <paramref name="half"/> the rows are float16,
    /// two values a word as the float16 cache's (each rounded to nearest, ties to even: cvt.rn.f16x2.f32), the four one
    /// 8-byte store.
    /// </summary>
    internal static (string Name, string Source) StoredWidenModule(PtxHeader header, int dim, CodeScales scales, bool half = false)
    {
        string name = StoredWidenName(dim, scales, half);
        int words = dim / 4, rowBytes = scales.RowBytes(dim), codesAt = scales.CodesAt(dim);
        var s = new StringBuilder();
        void L(string line) => s.Append("    ").AppendLine(line);
        s.AppendLine(CultureInfo.InvariantCulture, $".version {header.Version("6.0")}");
        s.AppendLine(CultureInfo.InvariantCulture, $".target {header.Target("sm_50")}");
        s.AppendLine(".address_size 64");
        s.AppendLine(CultureInfo.InvariantCulture, $".visible .entry {name}(");
        s.AppendLine("    .param .u64 p_src, .param .u64 p_dst, .param .u64 p_pos, .param .u32 p_rows, .param .u32 p_cap, .param .u32 p_steps");
        s.AppendLine(")");
        s.AppendLine(CultureInfo.InvariantCulture, $".maxntid {StoredWidenThreads}, 1, 1");
        s.AppendLine(EntryOpen());
        L(".reg .pred %p<3>;");
        L(".reg .b16 %h<2>;");
        L(".reg .b32 %r<24>;");
        L(".reg .b64 %rd<8>;");
        L(".reg .f32 %f<10>;");
        L("mov.u32 %r1, %ctaid.x;");
        L("mov.u32 %r2, %ntid.x;");
        L("mov.u32 %r3, %tid.x;");
        L("mad.lo.u32 %r4, %r1, %r2, %r3;");                                 // the thread: a word of a row
        L(string.Create(CultureInfo.InvariantCulture, $"div.u32 %r5, %r4, {words};"));     // its row
        L(string.Create(CultureInfo.InvariantCulture, $"rem.u32 %r6, %r4, {words};"));     // its word
        L("ld.param.u32 %r7, [p_rows];");
        L("setp.ge.u32 %p0, %r5, %r7;");
        L("@%p0 bra DONE;");
        L("ld.param.u32 %r8, [p_cap];");
        L("rem.u32 %r9, %r5, %r8;");                                         // its slot
        L("ld.param.u64 %rd1, [p_pos];");
        L("cvta.to.global.u64 %rd1, %rd1;");
        L("ld.global.f32 %f1, [%rd1];");
        L("cvt.rzi.u32.f32 %r10, %f1;");
        L("ld.param.u32 %r11, [p_steps];");
        L("add.u32 %r10, %r10, %r11;");                                      // the slots the prompt's rows can see
        L("setp.ge.u32 %p1, %r9, %r10;");
        L("@%p1 bra DONE;");
        L("ld.param.u64 %rd2, [p_src];");
        L("cvta.to.global.u64 %rd2, %rd2;");
        L(string.Create(CultureInfo.InvariantCulture, $"mul.wide.u32 %rd3, %r5, {rowBytes};"));
        L("add.u64 %rd3, %rd2, %rd3;");                                      // the row's first byte
        int scaleOf = scales.Group == 0 ? 0 : scales.Group / 4;              // words a scale covers (0: one a row)
        if (scaleOf > 0)
        {
            L(string.Create(CultureInfo.InvariantCulture, $"div.u32 %r12, %r6, {scaleOf};"));
            L(string.Create(CultureInfo.InvariantCulture, $"mul.wide.u32 %rd4, %r12, {scales.ScaleBytes};"));
            L("add.u64 %rd4, %rd3, %rd4;");
        }
        else
        {
            L("mov.u64 %rd4, %rd3;");
        }

        if (scales.Half)
        {
            L("ld.global.nc.b16 %h0, [%rd4];");
            L("cvt.f32.f16 %f2, %h0;");
        }
        else
        {
            L("ld.global.nc.f32 %f2, [%rd4];");
        }

        L("mul.wide.u32 %rd5, %r6, 4;");
        L("add.u64 %rd5, %rd3, %rd5;");
        L(string.Create(CultureInfo.InvariantCulture, $"ld.global.nc.b32 %r13, [%rd5+{codesAt}];"));    // four codes
        for (int b = 0; b < 4; b++)
        {
            L(string.Create(CultureInfo.InvariantCulture, $"bfe.s32 %r{14 + b}, %r13, {8 * b}, 8;"));
            L(string.Create(CultureInfo.InvariantCulture, $"cvt.rn.f32.s32 %f{3 + b}, %r{14 + b};"));
            L(string.Create(CultureInfo.InvariantCulture, $"mul.rn.f32 %f{3 + b}, %f{3 + b}, %f2;"));
        }

        L("ld.param.u64 %rd6, [p_dst];");
        L("cvta.to.global.u64 %rd6, %rd6;");
        L(string.Create(CultureInfo.InvariantCulture, $"mul.wide.u32 %rd7, %r5, {(half ? 2 : 4) * dim};"));
        L("add.u64 %rd6, %rd6, %rd7;");
        L(string.Create(CultureInfo.InvariantCulture, $"mul.wide.u32 %rd7, %r6, {(half ? 8 : 16)};"));
        L("add.u64 %rd6, %rd6, %rd7;");
        if (half)
        {
            L("cvt.rn.f16x2.f32 %r18, %f4, %f3;");                           // a word: the first value low, the second high
            L("cvt.rn.f16x2.f32 %r19, %f6, %f5;");
            L("st.global.v2.b32 [%rd6], {%r18, %r19};");
        }
        else
        {
            L("st.global.v4.f32 [%rd6], {%f3, %f4, %f5, %f6};");
        }
        s.AppendLine("DONE:");
        L("ret;");
        s.AppendLine("}");
        return ("stored widen", s.ToString());
    }
}
