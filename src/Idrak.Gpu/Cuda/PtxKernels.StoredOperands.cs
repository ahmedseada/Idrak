// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The kernels over operands kept as stored in a per-element type (DescribedPlan.ElementRead: one value of 1, 2 or 4 bytes a
// block, no scale or minimum): a bias (add_rowvec, bias_gelu), a layer norm's gain and shift, a group's scale and shift, a
// convolution's filters and bias (the depthwise kernels and the implicit products). Each is the float32 operand's kernel
// (the same names, blocks and sums: the same generator), with the stored operand's load replaced by its element read: the
// bits loaded as stored and made float32 in registers where the kernel uses them (an integer's, float32's, bfloat16's or
// float16's, a byte's code through the type's numbers; the code offset added), never staged wider. The implicit products
// stage the filters in shared memory as their stored bits and make each float32 where the sum reads it. A module of the
// type's own, held by its plan (CudaTypePlan.OnDevice.Operands).
internal static partial class PtxKernels
{
    /// <summary>The module of <see cref="StoredOperands"/> for the type of <paramref name="description"/>: named by the description's key number.</summary>
    internal static string StoredOperandsName(TypeDescription description) =>
        string.Create(CultureInfo.InvariantCulture, $"stored_operands_{description.KeyNumber}");

    /// <summary>The kernels in <see cref="StoredOperands"/>' module, with their parameter counts, in the order made (the conv kernels' only where <see cref="StoredFilters"/>).</summary>
    internal static readonly (string Name, int Parameters)[] StoredOperandKernels =
    [
        ("add_rowvec_f32", 5), ("bias_gelu_f32", 5), ("layernorm_fused_f32", 8), ("group_scale_shift_f32", 8), ("gru_cell_f32", 11), ("matmul_stored_f32", 8),
        ("conv_dw_f32", 23), ("conv_dw_bwd_input_f32", 22), ("conv_fwd_f32", 22), ("conv_fwd_tile_f32", 22), ("conv_bwd_input_f32", 21), ("conv_bwd_input_tile_f32", 21),
    ];

    /// <summary>Kernels of <see cref="StoredOperandKernels"/> before the convolutions'.</summary>
    internal const int StoredVectorKernels = 6;

    // The stored operands' flags: bit 1 (a layer norm's gain, a group's scale) and bit 2 (its shift) read as stored, else
    // float32's words; a convolution's bias read as stored (its flags' bit 8, past the activation's bits).
    internal const int StoredFirst = 8, StoredSecond = 16, StoredBias = 256;

    /// <summary>
    /// Whether a type's filters are read by the stored convolutions: the element read of all-zero bits is +0 (no code offset,
    /// a table's first number +0), so a staged term past the sum (its bits 0, its input 0) adds what the float32 filter's 0
    /// adds.
    /// </summary>
    internal static bool StoredFilters(ElementGain read) =>
        read.Offset == 0 && (read.Read != DescribedPlan.Read.Table || read.Table is [var zero, ..] && BitConverter.SingleToUInt32Bits(zero) == 0);

    // The registers of an element read: its bits, a 16-bit float's half, a table entry's address and the table's.
    private const string StoredRegisters = """
            .reg .b32 %eb;
            .reg .b16 %eh;
            .reg .u64 %et, %etb;
        """;

    /// <summary>
    /// The kernels over operands kept as stored in a per-element type (<paramref name="read"/>): the float32 operands'
    /// kernels of the main module for <paramref name="shapes"/> (their text, so the same operations in the same order) with
    /// each stored operand's load replaced by its element read (see the file's comment), the implicit products generated
    /// with the filters staged as stored; a module of its own (PTX 6.0, sm_50).
    /// </summary>
    /// <exception cref="InvalidOperationException">A kernel's text is not the one its edits are made for (a generator's change).</exception>
    internal static string StoredOperands(ElementGain read, KernelShapes shapes)
    {
        var inv = CultureInfo.InvariantCulture;
        string main = SourceFor(shapes), bytes = read.Bytes.ToString(inv);
        var sb = new StringBuilder();
        sb.AppendLine(".version 6.0");
        sb.AppendLine(".target sm_50");
        sb.AppendLine(".address_size 64");
        sb.AppendLine();
        if (read.Table is { } table)
        {
            // A code's number by the code: the type's constant, the module's own (never a copy of the stored values).
            sb.Append(inv, $".global .align 4 .b32 stored_table[{table.Length}] = {{");
            sb.AppendJoin(", ", table.Select(v => string.Create(inv, $"0x{BitConverter.SingleToUInt32Bits(v):X8}")));
            sb.AppendLine("};");
        }

        // c[i] = a[i] + v[i % cols], and gelu(x + bias[i % cols]): the vector read as stored.
        sb.Append(Edited(Kernel(main, "add_rowvec_f32"), StoredRegisters,
            ("mul.wide.u32 %rd1, %r5, 4;", $"mul.wide.u32 %rd1, %r5, {bytes};"), ("ld.global.f32 %f2, [%rd2];", StoredElement(read, "[%rd2]", "%f2"))));
        sb.Append(Edited(Kernel(main, "bias_gelu_f32"), StoredRegisters,
            ("mul.wide.u32 %rd1, %r5, 4;", $"mul.wide.u32 %rd1, %r5, {bytes};"), ("ld.global.f32 %f2, [%rd2];", StoredElement(read, "[%rd2]", "%f2"))));

        // A layer norm with a flags parameter: its gain (StoredFirst) and shift (StoredSecond) each read as stored, else as
        // float32's words.
        sb.Append(Edited(Kernel(main, "layernorm_fused_f32"), StoredRegisters + "\n    .reg .u32 %s_flags;",
            ("    .param .f32 p_eps,\n", "    .param .f32 p_eps,\n    .param .u32 p_flags,\n"),
            ("ld.param.f32 %s_eps, [p_eps];", $"""
                ld.param.f32 %s_eps, [p_eps];
                ld.param.u32 %s_flags, [p_flags];
                and.b32 %r20, %s_flags, {StoredFirst};
                setp.ne.u32 %p10, %r20, 0;
                and.b32 %r20, %s_flags, {StoredSecond};
                setp.ne.u32 %p11, %r20, 0;
                """),
            ("ld.global.f32 %f6, [%rd8];", $"""
                @!%p10 ld.global.f32 %f6, [%rd8];
                @%p10 mul.wide.u32 %rd11, %r6, {bytes};
                @%p10 add.u64 %rd8, %b_gamma, %rd11;
                {StoredElement(read, "[%rd8]", "%f6", "@%p10 ")}
                """),
            ("ld.global.f32 %f7, [%rd9];", $"""
                @!%p11 ld.global.f32 %f7, [%rd9];
                @%p11 mul.wide.u32 %rd12, %r6, {bytes};
                @%p11 add.u64 %rd9, %b_beta, %rd12;
                {StoredElement(read, "[%rd9]", "%f7", "@%p11 ")}
                """)));

        // A group's scale (flags' StoredFirst) and shift (StoredSecond) each read as stored, else as float32's words.
        sb.Append(Edited(Kernel(main, "group_scale_shift_f32"), StoredRegisters,
            ("ld.global.f32 %f2, [%rd2];", $"""
                and.b32 %r7, %s_flags, {StoredFirst};
                setp.ne.u32 %p2, %r7, 0;
                @!%p2 ld.global.f32 %f2, [%rd2];
                @%p2 mul.wide.u32 %rd4, %r5, {bytes};
                @%p2 add.u64 %rd2, %b_scale, %rd4;
                {StoredElement(read, "[%rd2]", "%f2", "@%p2 ")}
                """),
            ("ld.global.f32 %f3, [%rd3];", $"""
                and.b32 %r7, %s_flags, {StoredSecond};
                setp.ne.u32 %p3, %r7, 0;
                @!%p3 ld.global.f32 %f3, [%rd3];
                @%p3 mul.wide.u32 %rd5, %r5, {bytes};
                @%p3 add.u64 %rd3, %b_shift, %rd5;
                {StoredElement(read, "[%rd3]", "%f3", "@%p3 ")}
                """)));

        // A GRU cell over its candidate bias kept as stored (a reference encoder's recurrent layer, its weights' products by
        // matmul_stored_f32).
        sb.Append(Edited(Kernel(main, "gru_cell_f32"), StoredRegisters,
            ("mul.wide.u32 %rd7, %r2, 4;", $"mul.wide.u32 %rd7, %r2, {bytes};"), ("@%p1 ld.global.f32 %f9, [%rd7];", StoredElement(read, "[%rd7]", "%f9", "@%p1 "))));

        // c [batch, rows, cols] = a [batch, rows, depth] · B, B [batch, depth, cols] (flags 1: [batch, cols, depth], used
        // transposed) kept as stored: a thread an output, its sum over the depth's terms in order from 0, one fused
        // multiply-add a term, each B value made float32 by its element read where the term uses it.
        Elementwise(sb, "matmul_stored_f32", ["a", "b", "c"], [("u32", "rows"), ("u32", "cols"), ("u32", "depth"), ("u32", "flags")], $"""
            rem.u32 %r5, %i, %s_cols;
            div.u32 %r6, %i, %s_cols;
            div.u32 %r8, %r6, %s_rows;
            mul.lo.u32 %r9, %r6, %s_depth;
            mul.wide.u32 %rd1, %r9, 4;
            add.u64 %rd1, %b_a, %rd1;
            mul.lo.u32 %r10, %s_depth, %s_cols;
            mul.lo.u32 %r10, %r10, %r8;
            and.b32 %r11, %s_flags, 1;
            setp.ne.u32 %p1, %r11, 0;
            @%p1 mad.lo.u32 %r12, %r5, %s_depth, %r10;
            @%p1 mov.u32 %r13, 1;
            @!%p1 add.u32 %r12, %r10, %r5;
            @!%p1 mov.u32 %r13, %s_cols;
            mov.f32 %f1, {Zero};
            mov.u32 %r14, 0;
            MM_TERM:
            setp.ge.u32 %p2, %r14, %s_depth;
            @%p2 bra MM_END;
            ld.global.f32 %f2, [%rd1];
            add.u64 %rd1, %rd1, 4;
            mul.wide.u32 %rd2, %r12, {bytes};
            add.u64 %rd2, %b_b, %rd2;
            {StoredElement(read, "[%rd2]", "%f3")}
            fma.rn.f32 %f1, %f2, %f3, %f1;
            add.u32 %r12, %r12, %r13;
            add.u32 %r14, %r14, 1;
            bra MM_TERM;
            MM_END:
            st.global.f32 [%a_c], %f1;
            """, StoredRegisters);

        if (StoredFilters(read))
        {
            // The depthwise kernels: the filters read as stored, the bias as stored where the flags say (StoredBias), the
            // activation's code below it.
            sb.Append(Edited(Kernel(main, "conv_dw_f32"), StoredRegisters,
                ("mul.wide.u32 %rd2, %r21, 4;", $"mul.wide.u32 %rd2, %r21, {bytes};"),
                ("ld.global.f32 %f3, [%rd2];", StoredElement(read, "[%rd2]", "%f3")),
                ("ld.global.f32 %f4, [%rd3];", $"""
                    and.b32 %r24, %s_flags, {StoredBias};
                    setp.ne.u32 %p4, %r24, 0;
                    @!%p4 ld.global.f32 %f4, [%rd3];
                    @%p4 mul.wide.u32 %rd3, %r9, {bytes};
                    @%p4 add.u64 %rd3, %b_bias, %rd3;
                    {StoredElement(read, "[%rd3]", "%f4", "@%p4 ")}
                    """),
                ("shr.u32 %r23, %s_flags, 1;", $"and.b32 %r23, %s_flags, {StoredBias - 1};\nshr.u32 %r23, %r23, 1;")));
            sb.Append(Edited(Kernel(main, "conv_dw_bwd_input_f32"), StoredRegisters,
                ("mul.wide.u32 %rd2, %r24, 4;", $"mul.wide.u32 %rd2, %r24, {bytes};"), ("ld.global.f32 %f3, [%rd2];", StoredElement(read, "[%rd2]", "%f3"))));

            // The implicit products, the filters (their left operand) staged as stored.
            ConvProduct(sb, "conv_fwd_f32", ConvPass.Forward, blocked: true, read);
            ConvProduct(sb, "conv_fwd_tile_f32", ConvPass.Forward, blocked: false, read);
            ConvProduct(sb, "conv_bwd_input_f32", ConvPass.Input, blocked: true, read);
            ConvProduct(sb, "conv_bwd_input_tile_f32", ConvPass.Input, blocked: false, read);
        }

        return sb.ToString();
    }

    // The text of kernel `name` in the module source `source`: from its entry to its closing brace's line.
    private static string Kernel(string source, string name)
    {
        string entry = $".visible .entry {name}(";
        int start = source.IndexOf(entry, StringComparison.Ordinal);
        int end = start < 0 ? -1 : source.IndexOf("\n}", start, StringComparison.Ordinal);
        if (end < 0)
        {
            throw new InvalidOperationException($"The main module has no kernel {name} to read a stored operand in.");
        }

        return string.Concat(source.AsSpan(start, end + 2 - start), "\n\n");
    }

    // `kernel` with each edit's old text (there exactly once) replaced by its new, and `registers` declared after its
    // opening brace.
    private static string Edited(string kernel, string registers, params (string Old, string New)[] edits)
    {
        foreach (var (old, replacement) in edits)
        {
            int at = kernel.IndexOf(old, StringComparison.Ordinal);
            if (at < 0 || kernel.IndexOf(old, at + old.Length, StringComparison.Ordinal) >= 0)
            {
                throw new InvalidOperationException($"A stored operand's kernel is made from its float32 kernel's text, which does not hold '{old.Trim()}' once.");
            }

            kernel = string.Concat(kernel.AsSpan(0, at), replacement, kernel.AsSpan(at + old.Length));
        }

        int brace = kernel.IndexOf("\n{", StringComparison.Ordinal);
        return kernel.Insert(brace + 2, "\n" + registers);
    }

    // The size of an element's load (its bits sign-extended where the read is a signed integer's).
    private static string ElementLoad(ElementGain read) => read.Bytes switch
    {
        1 => read.Read == DescribedPlan.Read.Signed ? "s8" : "u8",
        2 => read.Read == DescribedPlan.Read.Signed ? "s16" : "u16",
        _ => "u32",
    };

    // The element read of the bits in %eb into float32 register `target` (StoredRegisters), each instruction under `guard`.
    private static string ElementValue(ElementGain read, string target, string guard = "")
    {
        var inv = CultureInfo.InvariantCulture;
        var b = new StringBuilder();
        switch (read.Read)
        {
            case DescribedPlan.Read.Table:
                b.AppendLine(inv, $"{guard}mul.wide.u32 %et, %eb, 4;");
                b.AppendLine(inv, $"{guard}mov.u64 %etb, stored_table;");
                b.AppendLine(inv, $"{guard}add.u64 %et, %et, %etb;");
                b.AppendLine(inv, $"{guard}ld.global.nc.f32 {target}, [%et];");
                break;
            case DescribedPlan.Read.Signed:
                b.AppendLine(inv, $"{guard}cvt.rn.f32.s32 {target}, %eb;");
                break;
            case DescribedPlan.Read.Unsigned:
                b.AppendLine(inv, $"{guard}cvt.rn.f32.u32 {target}, %eb;");
                break;
            case DescribedPlan.Read.High:
                b.AppendLine(inv, $"{guard}shl.b32 %eb, %eb, {32 - 8 * read.Bytes};");
                b.AppendLine(inv, $"{guard}mov.b32 {target}, %eb;");
                break;
            case DescribedPlan.Read.Half:
                b.AppendLine(inv, $"{guard}cvt.u16.u32 %eh, %eb;");
                b.AppendLine(inv, $"{guard}cvt.f32.f16 {target}, %eh;");
                break;
            default:
                b.AppendLine(inv, $"{guard}mov.b32 {target}, %eb;");
                break;
        }

        if (read.Offset != 0)
        {
            b.AppendLine(inv, $"{guard}add.rn.f32 {target}, {target}, 0f{BitConverter.SingleToUInt32Bits((float)read.Offset):X8};");
        }

        return b.ToString();
    }

    // The load of a stored operand's element at `address` (a [register] of its byte address) into float32 register
    // `target`: its bits as stored, then its element read; each instruction under `guard`.
    private static string StoredElement(ElementGain read, string address, string target, string guard = "") =>
        string.Create(CultureInfo.InvariantCulture, $"{guard}ld.global.nc.{ElementLoad(read)} %eb, {address};\n") + ElementValue(read, target, guard);

    // Element `index` (a .u32 register) of an operand at `base` (a .u64 register) into float32 `target`, through `scratch` (a
    // .u64 register): float32's word (stored null, its load `load`), or the stored element's read.
    private static string OperandElement(ElementGain? stored, string @base, string index, string scratch, string target, string load = "ld.global.f32") =>
        stored is { } read
            ? string.Create(CultureInfo.InvariantCulture, $"mul.wide.u32 {scratch}, {index}, {read.Bytes};\nadd.u64 {scratch}, {@base}, {scratch};\n") + StoredElement(read, $"[{scratch}]", target)
            : string.Create(CultureInfo.InvariantCulture, $"mul.wide.u32 {scratch}, {index}, 4;\nadd.u64 {scratch}, {@base}, {scratch};\n{load} {target}, [{scratch}];\n");
}
