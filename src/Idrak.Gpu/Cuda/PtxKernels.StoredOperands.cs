// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The kernels over operands kept as stored in a per-element type (DescribedPlan.ElementRead: one value of 1, 2 or 4 bytes a
// block, no scale or minimum): a bias (add_rowvec, bias_gelu), a layer norm's gain and shift, a group's scale and shift, a
// convolution's filters and bias (the depthwise kernels and the implicit products), a GRU cell's candidate bias, a product
// by a stored B. Each is made by the float32 kernel's own generator (the same names, blocks and sums), the stored
// operand's read passed in as a parameter where the float32 kernel loads a word: its element read, the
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
    /// The kernels over operands kept as stored in a per-element type (<paramref name="read"/>): each made by its float32
    /// kernel's own generator (the same operations in the same order) with the stored operand's read passed in (its
    /// element read where the float32 kernel loads a word), for <paramref name="shapes"/> as the main module is; a module of
    /// its own (PTX 6.0, sm_50).
    /// </summary>
    internal static string StoredOperands(ElementGain read, KernelShapes shapes)
    {
        var previous = t_shapes;
        t_shapes = shapes;
        try
        {
            var inv = CultureInfo.InvariantCulture;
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

            AddRowVector(sb, read);
            BiasGelu(sb, read);
            LayerNormFused(sb, read);
            GroupScaleShift(sb, read);
            GruCell(sb, read);
            StoredProduct(sb, read);
            if (StoredFilters(read))
            {
                var conv = ConvScalars.Select(c => ("u32", c)).ToArray();
                ConvDepthwise(sb, conv, read);
                ConvDepthwiseInput(sb, conv, read);
                ConvProduct(sb, "conv_fwd_f32", ConvPass.Forward, blocked: true, read);
                ConvProduct(sb, "conv_fwd_tile_f32", ConvPass.Forward, blocked: false, read);
                ConvProduct(sb, "conv_bwd_input_f32", ConvPass.Input, blocked: true, read);
                ConvProduct(sb, "conv_bwd_input_tile_f32", ConvPass.Input, blocked: false, read);
            }

            return sb.ToString();
        }
        finally
        {
            t_shapes = previous;
        }
    }

    // c [batch, rows, cols] = a [batch, rows, depth] · B, B [batch, depth, cols] (flags 1: [batch, cols, depth], used
    // transposed) kept as stored: a thread an output, its sum over the depth's terms in order from 0, one fused multiply-add
    // a term, each B value made float32 by its element read where the term uses it.
    private static void StoredProduct(StringBuilder sb, ElementGain read) =>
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
            mul.wide.u32 %rd2, %r12, {read.Bytes};
            add.u64 %rd2, %b_b, %rd2;
            {StoredElement(read, "[%rd2]", "%f3")}
            fma.rn.f32 %f1, %f2, %f3, %f1;
            add.u32 %r12, %r12, %r13;
            add.u32 %r14, %r14, 1;
            bra MM_TERM;
            MM_END:
            st.global.f32 [%a_c], %f1;
            """, StoredRegisters);

    // ------------------------------------------------------------------ an operand's read, passed to the kernels' generators

    // The bytes a value of an operand takes: float32's 4 (stored null: the float32 kernel), else its stored type's.
    private static string ValueBytes(ElementGain? stored) => (stored?.Bytes ?? 4).ToString(CultureInfo.InvariantCulture);

    // The registers of an operand's element read (stored), or none (the float32 kernel).
    private static string? ValueRegisters(ElementGain? stored) => stored is null ? null : StoredRegisters;

    // The load of an operand's value at `address` into float32 register `target`, under `guard`: the float32 kernel's own
    // word (stored null), or its stored bits made float32 by its element read.
    private static string ValueLoad(ElementGain? stored, string address, string target, string guard = "") =>
        stored is { } read ? StoredElement(read, address, target, guard).TrimEnd() : string.Create(CultureInfo.InvariantCulture, $"{guard}ld.global.f32 {target}, {address};");

    // The load of an operand that the stored operands' kernels take stored or as float32's words by the flag `flag` of
    // %s_flags (a layer norm's gain and shift, a group's scale and shift, a convolution's bias): the float32 kernel's own
    // word at `address` (a register; stored null); else that load where the flag is clear, and where it is set the address
    // remade from element `index` at the type's bytes (through `offset`, from `base`) and the element read (`scratch` and
    // `predicate` the flag's test).
    private static string FlaggedLoad(ElementGain? stored, int flag, string scratch, string predicate, string index, string offset, string @base, string address,
        string target)
    {
        var inv = CultureInfo.InvariantCulture;
        if (stored is not { } read)
        {
            return string.Create(inv, $"ld.global.f32 {target}, [{address}];");
        }

        return string.Create(inv, $"""
            and.b32 {scratch}, %s_flags, {flag};
            setp.ne.u32 {predicate}, {scratch}, 0;
            @!{predicate} ld.global.f32 {target}, [{address}];
            @{predicate} mul.wide.u32 {offset}, {index}, {read.Bytes};
            @{predicate} add.u64 {address}, {@base}, {offset};

            """) + StoredElement(read, $"[{address}]", target, $"@{predicate} ").TrimEnd();
    }

    // A convolution's activation code from its flags (shift past the bias's bit) into `target`; the stored operands' kernels
    // first clear their stored bias's bit.
    private static string ActivationCode(ElementGain? stored, string target) => stored is null
        ? string.Create(CultureInfo.InvariantCulture, $"shr.u32 {target}, %s_flags, 1;")
        : string.Create(CultureInfo.InvariantCulture, $"and.b32 {target}, %s_flags, {StoredBias - 1};\nshr.u32 {target}, {target}, 1;");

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
}
