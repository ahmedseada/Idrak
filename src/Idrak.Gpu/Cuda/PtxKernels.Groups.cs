// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// PTX for the operations over groups of values side by side in a row (Backend.Groups.cs): one launch each where the
// element-wise operations take several. Every product and sum is rounded as theirs, in their order (rule 86), so the bits
// are the same.
//
// | Kernel               | Arguments                                                        | Thread                                       |
// |----------------------|------------------------------------------------------------------|----------------------------------------------|
// | rms_norm_groups_f32  | x, gain, y; groups, cols, eps, offset; rows                      | a block a row: columns tid, tid + block, …   |
// | silu_scaled_f32      | x, y; scale; n                                                   | a value                                      |
// | gated_group_sum_f32  | x, gates, y; groups, inner, scale; n                             | a value of the output                        |
// | add_gated_groups_f32 | x, added, gates, y; groups, inner, scale, gain; n                | a value of the output                        |
internal static partial class PtxKernels
{
    /// <summary>The kernels of this file.</summary>
    public static readonly string[] GroupNames = ["rms_norm_groups_f32", "silu_scaled_f32", "gated_group_sum_f32", "add_gated_groups_f32"];

    // Values a thread of rms_norm_groups_f32 loads together, all in flight at once (rule 80), and groups one of
    // gated_group_sum_f32 loads together.
    private const int NormLoads = 8, GroupLoads = 4;

    private static void BuildGroups(StringBuilder sb)
    {
        // %r6 is the first column of the pass, %rd10 its place in the row (bytes); a column past the row counts as zero, which
        // changes no sum of squares. A row that one pass of the block covers keeps its values for the second loop.
        var load = new StringBuilder();
        var squares = new StringBuilder();
        var gains = new StringBuilder();
        var results = new StringBuilder();
        for (int w = 0; w < NormLoads; w++)
        {
            load.AppendLine(CultureInfo.InvariantCulture, $"mad.lo.u32 %r7, %nt, {w}, %r6;");
            load.AppendLine(CultureInfo.InvariantCulture, $"setp.lt.u32 %pn{w}, %r7, %s_cols;");
            load.AppendLine(CultureInfo.InvariantCulture, $"mov.f32 %fx{w}, {Zero};");
            load.AppendLine(CultureInfo.InvariantCulture, $"@%pn{w} ld.global.f32 %fx{w}, [%rdx{w}];");
            squares.AppendLine(CultureInfo.InvariantCulture, $"fma.rn.f32 %f1, %fx{w}, %fx{w}, %f1;");
            gains.AppendLine(CultureInfo.InvariantCulture, $"@%pn{w} ld.global.f32 %fg{w}, [%rdg{w}];");
            results.AppendLine(CultureInfo.InvariantCulture, $"mul.rn.f32 %fx{w}, %fx{w}, %f1;");
            results.AppendLine(CultureInfo.InvariantCulture, $"add.rn.f32 %fg{w}, %fg{w}, %s_offset;");
            results.AppendLine(CultureInfo.InvariantCulture, $"fma.rn.f32 %fx{w}, %fx{w}, %fg{w}, {Zero};");
            results.AppendLine(CultureInfo.InvariantCulture, $"@%pn{w} st.global.f32 [%rdy{w}], %fx{w};");
        }

        // The addresses of the pass's columns in one of the rows, from its base and %rd10.
        static string Places(string row, string target)
        {
            var s = new StringBuilder();
            s.AppendLine(CultureInfo.InvariantCulture, $"add.u64 {target}0, {row}, %rd10;");
            for (int w = 1; w < NormLoads; w++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"add.u64 {target}{w}, {target}{w - 1}, %rd11;");
            }

            return s.ToString();
        }

        RowBlock(sb, "rms_norm_groups_f32", ["x", "gain", "y"], [("u32", "groups"), ("u32", "cols"), ("f32", "eps"), ("f32", "offset")],
            $"""
            mul.lo.u32 %r5, %row, %s_cols;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd2, %b_x, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            rem.u32 %r8, %row, %s_groups;
            mul.lo.u32 %r8, %r8, %s_cols;
            mul.wide.u32 %rd4, %r8, 4;
            add.u64 %rd4, %rd4, %b_gain;
            cvt.rn.f32.u32 %f10, %s_cols;
            mul.wide.u32 %rd11, %nt, 4;
            mul.lo.u32 %r9, %nt, {NormLoads};
            setp.le.u32 %p6, %s_cols, %r9;
            mov.f32 %f1, {Zero};
            mov.u32 %r6, %tx;
            NG_SUM:
            setp.ge.u32 %p1, %r6, %s_cols;
            @%p1 bra NG_SUMMED;
            mul.wide.u32 %rd10, %r6, 4;
            {Places("%rd2", "%rdx")}
            {load}
            {squares}
            add.u32 %r6, %r6, %r9;
            bra NG_SUM;
            NG_SUMMED:
            """ + "\n" + BlockReduce("NG_ALL", "%f1", "add", Zero) + "\n" + $"""
            div.rn.f32 %f1, %f1, %f10;
            add.rn.f32 %f1, %f1, %s_eps;
            sqrt.rn.f32 %f1, %f1;
            rcp.rn.f32 %f1, %f1;
            mov.u32 %r6, %tx;
            NG_WRITE:
            setp.ge.u32 %p1, %r6, %s_cols;
            @%p1 bra DONE;
            mul.wide.u32 %rd10, %r6, 4;
            @%p6 bra NG_HELD;
            {Places("%rd2", "%rdx")}
            {load}
            NG_HELD:
            {Places("%rd4", "%rdg")}
            {gains}
            {Places("%rd3", "%rdy")}
            {results}
            add.u32 %r6, %r6, %r9;
            bra NG_WRITE;
            """, registers: $"    .reg .pred %pn<{NormLoads}>;\n    .reg .f32 %fx<{NormLoads}>, %fg<{NormLoads}>;\n    .reg .b64 %rdx<{NormLoads}>, %rdg<{NormLoads}>, %rdy<{NormLoads}>;");

        // v = scale · x as affine_f32 rounds it, then silu_f32.
        Elementwise(sb, "silu_scaled_f32", ["x", "y"], [("f32", "scale")],
            $"""
            ld.global.f32 %f1, [%a_x];
            fma.rn.f32 %f1, %f1, %s_scale, {Zero};
            {SigmoidOf("%f2", "%f1")}
            mul.rn.f32 %f3, %f1, %f2;
            st.global.f32 [%a_y], %f3;
            """);

        // %i = o · inner + i. A pass loads the gates and values of up to GroupLoads groups; one past the last counts as
        // zero (a gate's sigmoid times it), which changes no sum.
        var pass = new StringBuilder();
        for (int g = 0; g < GroupLoads; g++)
        {
            pass.AppendLine(CultureInfo.InvariantCulture, $"add.u32 %r10, %r8, {g};");
            pass.AppendLine(CultureInfo.InvariantCulture, $"setp.lt.u32 %p{4 + g}, %r10, %s_groups;");
            pass.AppendLine(CultureInfo.InvariantCulture, $"mov.f32 %f{10 + g}, {Zero};");
            pass.AppendLine(CultureInfo.InvariantCulture, $"mov.f32 %f{14 + g}, {Zero};");
            pass.AppendLine(CultureInfo.InvariantCulture, $"@%p{4 + g} ld.global.f32 %f{10 + g}, [%rd1];");
            pass.AppendLine(CultureInfo.InvariantCulture, $"@%p{4 + g} ld.global.f32 %f{14 + g}, [%rd2];");
            pass.AppendLine("add.u64 %rd1, %rd1, %rd4;");
            pass.AppendLine("add.u64 %rd2, %rd2, %rd4;");
        }

        for (int g = 0; g < GroupLoads; g++)
        {
            pass.AppendLine(CultureInfo.InvariantCulture, $"{SigmoidQuick("%f2", $"%f{14 + g}")}");
            pass.AppendLine(CultureInfo.InvariantCulture, $"mul.rn.f32 %f2, %f2, %f{10 + g};");
            pass.AppendLine("add.rn.f32 %f1, %f1, %f2;");
        }

        Elementwise(sb, "gated_group_sum_f32", ["x", "gates", "y"], [("u32", "groups"), ("u32", "inner"), ("f32", "scale")],
            $"""
            div.u32 %r5, %i, %s_inner;
            mul.lo.u32 %r6, %r5, %s_inner;
            sub.u32 %r6, %i, %r6;
            mul.lo.u32 %r7, %r5, %s_groups;
            mad.lo.u32 %r7, %r7, %s_inner, %r6;
            mul.wide.u32 %rd3, %r7, 4;
            add.u64 %rd1, %b_x, %rd3;
            add.u64 %rd2, %b_gates, %rd3;
            mul.wide.u32 %rd4, %s_inner, 4;
            mov.f32 %f1, {Zero};
            mov.u32 %r8, 0;
            GG_PASS:
            setp.ge.u32 %p1, %r8, %s_groups;
            @%p1 bra GG_END;
            {pass}
            add.u32 %r8, %r8, {GroupLoads};
            bra GG_PASS;
            GG_END:
            mul.rn.f32 %f1, %f1, %s_scale;
            st.global.f32 [%a_y], %f1;
            """);

        // %i = (o · groups + g) · inner + i.
        Elementwise(sb, "add_gated_groups_f32", ["x", "added", "gates", "y"], [("u32", "groups"), ("u32", "inner"), ("f32", "scale"), ("f32", "gain")],
            $"""
            div.u32 %r5, %i, %s_inner;
            mul.lo.u32 %r6, %r5, %s_inner;
            sub.u32 %r6, %i, %r6;
            div.u32 %r7, %r5, %s_groups;
            mad.lo.u32 %r7, %r7, %s_inner, %r6;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd1, %rd1, %b_gates;
            mul.wide.u32 %rd2, %r7, 4;
            add.u64 %rd2, %rd2, %b_added;
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%rd2];
            ld.global.f32 %f3, [%rd1];
            fma.rn.f32 %f3, %f3, %s_scale, {Zero};
            {SigmoidQuick("%f4", "%f3")}
            fma.rn.f32 %f4, %f4, %s_gain, {Zero};
            fma.rn.f32 %f2, %f2, %f4, {Zero};
            add.rn.f32 %f1, %f1, %f2;
            st.global.f32 [%a_y], %f1;
            """);
    }

    // target = 1 / (1 + 2^(-x · log2 e)): the sigmoid of sigmoid_f32. Its steps are rounded one by one (.rn), so ptxas fuses
    // none of them into what follows. target may not be x.
    private static string SigmoidQuick(string target, string x) => $"""
        mul.rn.f32 {target}, {x}, {F(-1.4426950408889634f)};
        ex2.approx.ftz.f32 {target}, {target};
        add.rn.f32 {target}, {target}, {One};
        rcp.rn.f32 {target}, {target};
        """;
}
