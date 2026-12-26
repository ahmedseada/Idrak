// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// Tiled attention past the flash kernel's head sizes (Backend.AttentionTiled over FlashMaxDim) through the span kernels
// (PtxKernels.SpansTiled.cs): each query row's causal range written on the device from the cache's position, so the span
// kernel attends row i over [start, end) with end = min(position[0] + i % steps + 1, capacity) and start = end − window
// where a window is shorter (else 0), the ranges the tiled kernels walk. One table, read by every head.
internal static partial class PtxKernels
{
    /// <summary>The ranges kernel's threads a block (it declares them).</summary>
    internal const int TiledRangesThreads = 256;

    /// <summary>The ranges kernel's parameters: position, starts, ends, rows, steps, capacity, window.</summary>
    internal const int TiledRangesParameterCount = 7;

    /// <summary>The ranges kernel's name.</summary>
    internal const string TiledRangesName = "tiled_ranges_f32";

    /// <summary>
    /// The module (PTX 6.0, sm_50) of <c>tiled_ranges_f32</c>: for row i &lt; rows, end = min(position[0] + i % steps + 1,
    /// capacity), start = end − window where 0 &lt; window &lt; end (else 0), written as floats to starts[i] and ends[i] (the
    /// span kernels' tables). Grid: rows / TiledRangesThreads blocks of TiledRangesThreads threads.
    /// </summary>
    internal static (string Name, string Source) TiledRangesModule(PtxHeader header)
    {
        var s = new StringBuilder();
        void L(string line) => s.Append("    ").AppendLine(line);
        s.AppendLine(CultureInfo.InvariantCulture, $".version {header.Version("6.0")}");
        s.AppendLine(CultureInfo.InvariantCulture, $".target {header.Target("sm_50")}");
        s.AppendLine(".address_size 64");
        s.AppendLine(CultureInfo.InvariantCulture, $".visible .entry {TiledRangesName}(");
        s.AppendLine("    .param .u64 p_pos, .param .u64 p_st, .param .u64 p_en, .param .u32 p_rows, .param .u32 p_steps, .param .u32 p_cap, .param .u32 p_window");
        s.AppendLine(")");
        s.AppendLine(CultureInfo.InvariantCulture, $".maxntid {TiledRangesThreads}, 1, 1");
        s.AppendLine(EntryOpen());
        L(".reg .pred %p<3>;");
        L(".reg .b32 %r<12>;");
        L(".reg .b64 %rd<6>;");
        L(".reg .f32 %f<3>;");
        L("mov.u32 %r1, %ctaid.x;");
        L("mov.u32 %r2, %ntid.x;");
        L("mov.u32 %r3, %tid.x;");
        L("mad.lo.u32 %r4, %r1, %r2, %r3;");                                 // the row
        L("ld.param.u32 %r5, [p_rows];");
        L("setp.ge.u32 %p0, %r4, %r5;");
        L("@%p0 bra DONE;");
        L("ld.param.u64 %rd1, [p_pos];");
        L("cvta.to.global.u64 %rd1, %rd1;");
        L("ld.param.u64 %rd2, [p_st];");
        L("cvta.to.global.u64 %rd2, %rd2;");
        L("ld.param.u64 %rd3, [p_en];");
        L("cvta.to.global.u64 %rd3, %rd3;");
        L("ld.param.u32 %r6, [p_steps];");
        L("ld.param.u32 %r7, [p_cap];");
        L("ld.param.u32 %r8, [p_window];");
        L("ld.global.f32 %f1, [%rd1];");
        L("cvt.rzi.u32.f32 %r9, %f1;");                                       // the position
        L("rem.u32 %r10, %r4, %r6;");
        L("add.u32 %r10, %r10, %r9;");
        L("add.u32 %r10, %r10, 1;");
        L("min.u32 %r10, %r10, %r7;");                                        // end
        L("mov.u32 %r11, 0;");
        L("setp.gt.u32 %p1, %r10, %r8;");
        L("setp.ne.and.u32 %p1, %r8, 0, %p1;");
        L("@%p1 sub.u32 %r11, %r10, %r8;");                                  // start
        L("mul.wide.u32 %rd4, %r4, 4;");
        L("add.u64 %rd5, %rd2, %rd4;");
        L("add.u64 %rd4, %rd3, %rd4;");
        L("cvt.rn.f32.u32 %f1, %r11;");
        L("cvt.rn.f32.u32 %f2, %r10;");
        L("st.global.f32 [%rd5], %f1;");
        L("st.global.f32 [%rd4], %f2;");
        s.AppendLine("DONE:");
        L("ret;");
        s.AppendLine("}");
        return ("tiled ranges", s.ToString());
    }
}
