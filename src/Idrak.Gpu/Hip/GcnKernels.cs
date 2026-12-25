// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

/// <summary>
/// HIP's kernels in GCN, AMD's own instruction set, written in C# as <c>Cuda/PtxKernels.cs</c> writes CUDA's in PTX:
/// with virtual registers, which Idrak's assembler (<see cref="GcnAssembler.AssembleKernel"/>) allocates, adding the
/// waits and wait states, for the family of the target a device reports, then into the code object the HIP runtime
/// loads (<see cref="GcnCodeObject"/>). No SDK, no compiler: the driver's runtime alone loads them (plan 35). The gate
/// kernel, <c>fill_f32</c>, then the element-wise, row, attention and shape kernels, all in one code object per device
/// (<see cref="AssembleAll"/>, loaded by <c>HipBackend.Kernels.cs</c> through the kernel cache).
/// </summary>
internal static partial class GcnKernels
{
    // Every kernel, built once on first use (after every file's list is set).
    private static GcnKernelSource[]? _all;

    /// <summary>
    /// Every kernel of HIP's code object, in the order it is assembled: the gate kernel, then each kernel file's list
    /// (<see cref="Pointwise"/>, <see cref="Rows"/>, <see cref="Products"/>, <see cref="Attention"/>, <see cref="Shapes"/>, <see cref="StoredCache"/>, <see cref="Conversions"/>, <see cref="Decoding"/>, <see cref="Training"/>,
    /// <see cref="Convolution"/>, <see cref="Ctc"/>, <see cref="Recurrent"/>, <see cref="Parity"/>, <see cref="Routing"/>, <see cref="Linear"/>; later phases add theirs here).
    /// </summary>
    internal static IReadOnlyList<GcnKernelSource> All => _all ??= [new("fill_f32", FillText.ToArray()), .. Pointwise, .. Rows, .. Products, .. Attention, .. Shapes, .. StoredCache, .. Conversions, .. Decoding, .. Training, .. Convolution, .. Ctc, .. Recurrent, .. Parity, .. Routing, .. Linear];

    /// <summary>
    /// Every kernel of <see cref="All"/> assembled for <paramref name="isa"/> by <paramref name="target"/>'s family (one
    /// assembler, reset between kernels), in <see cref="All"/>'s order: what one code object of HIP's kernels holds.
    /// </summary>
    /// <exception cref="GcnSyntaxException">A kernel's text is refused (its line and reason).</exception>
    /// <exception cref="GcnAllocationException">A kernel's registers do not fit its block's budget.</exception>
    internal static GcnKernelCode[] AssembleAll(IGcnTarget target, GcnIsaVersion isa)
    {
        var all = All;
        var codes = new GcnKernelCode[all.Count];
        using var asm = new GcnAssembler(target, isa, bytes: 4096);
        for (int i = 0; i < codes.Length; i++)
        {
            codes[i] = asm.AssembleKernel(all[i].Text);
        }

        return codes;
    }

    /// <summary>One code object of every kernel (<see cref="AssembleAll"/>) for <paramref name="isa"/> in format <paramref name="format"/>.</summary>
    /// <exception cref="NotSupportedException">No family handles the target.</exception>
    internal static byte[] CodeObject(GcnIsaVersion isa, int format)
    {
        var target = GcnTargets.For(isa);
        return GcnCodeObject.Write(target, isa, format, AssembleAll(target, isa));
    }

    /// <summary>
    /// Every kernel's text for <c>idrak kernels dump gcn</c>: as written (virtual registers, the same for every target)
    /// and as Idrak's assembler prints it for <paramref name="isa"/> (physical registers, waits and wait states, LLVM's
    /// syntax), in <see cref="All"/>'s order.
    /// </summary>
    /// <exception cref="NotSupportedException">No family handles the target.</exception>
    internal static IReadOnlyList<(string Name, string Virtual, string Physical)> Dump(GcnIsaVersion isa)
    {
        var target = GcnTargets.For(isa);
        var all = All;
        var texts = new (string, string, string)[all.Count];
        using var asm = new GcnAssembler(target, isa, bytes: 4096);
        for (int i = 0; i < texts.Length; i++)
        {
            asm.AssembleKernel(all[i].Text);
            texts[i] = (all[i].Name, System.Text.Encoding.UTF8.GetString(all[i].Text), asm.PrintedText);
        }

        return texts;
    }

    /// <summary>
    /// The target <c>idrak kernels dump gcn</c> prints for without one given: the first HIP device's reported target when
    /// there is one a family handles, else the first processor a family handles (format data, no card chosen).
    /// </summary>
    internal static GcnIsaVersion DefaultTarget()
    {
        if (HipBackend.DeviceCount > 0 && GcnIsaVersion.TryParse(HipBackend.Limits(0).Architecture, out var reported) && GcnTargets.TryFor(reported, out _))
        {
            return reported;
        }

        foreach (string processor in GcnTargets.Processors)
        {
            if (GcnIsaVersion.TryParse(processor, out var isa) && GcnTargets.TryFor(isa, out _))
            {
                return isa;
            }
        }

        throw new NotSupportedException("No GCN family handles any processor Idrak knows.");
    }

    /// <summary>The block <c>fill_f32</c> is written for (its required workgroup size): one element a work-item.</summary>
    internal const int FillBlock = 256;

    /// <summary>
    /// The most elements <c>fill_f32</c> fills: its byte offset is a 32-bit unsigned value (element × 4), so 2^30.
    /// </summary>
    internal const int FillMostElements = 1 << 30;

    /// <summary><c>fill_f32</c>'s arguments: out (a global float pointer) at 0, value (a float) at 8, count (a uint32) at 12.</summary>
    internal static IReadOnlyList<GcnArgument> FillArguments { get; } =
        [GcnArgument.Buffer(0, "out"), GcnArgument.Value(8, 4, "value"), GcnArgument.Value(12, 4, "count")];

    /// <summary>Bytes of <c>fill_f32</c>'s kernel arguments.</summary>
    internal const int FillArgumentBytes = 16;

    /// <summary>
    /// <c>fill_f32</c>'s text: out[i] = value for every i &lt; count, one element a work-item in blocks of
    /// <see cref="FillBlock"/> (ceil(count / 256) blocks). The kernel arguments' address arrives in s[0:1], the workgroup
    /// id x in s2, the work-item id x in v0. Its allocation is the code of tests/Idrak.Tests/data/gcn/kernels/fill_f32.s,
    /// whose code object llvm-mc and ld.lld made, byte for byte.
    /// </summary>
    internal static ReadOnlySpan<byte> FillText => """
        .kernel fill_f32
        .arg out, 8, global
        .arg value, 4, value
        .arg count, 4, value
        .reqd_workgroup_size 256, 1, 1
        .user_sgpr kernarg_segment_ptr
        .system_sgpr workgroup_id_x
          s_load_dwordx4 %s[0:3], s[0:1], 0x0      ; %s[0:1] out, %s2 value, %s3 count
          s_lshl_b32 %s4, s2, 8                    ; the block's first element: workgroup id x * 256
          v_add_u32_e32 %v0, %s4, v0               ; this work-item's element
          v_cmp_gt_u32_e32 vcc, %s3, %v0           ; element < count
          s_and_saveexec_b64 %s[6:7], vcc          ; only those lanes
          s_cbranch_execz .Lfill_f32_done
          v_lshlrev_b32_e32 %v1, 2, %v0            ; the byte offset
          v_mov_b32_e32 %v2, %s2
          global_store_dword %v1, %v2, %s[0:1]
        .Lfill_f32_done:
          s_endpgm
        """u8;

    /// <summary><c>fill_f32</c> (<see cref="FillText"/>) for <paramref name="target"/>'s family.</summary>
    internal static GcnKernelCode Fill(IGcnTarget target)
    {
        using var asm = new GcnAssembler(target, bytes: 64);
        return asm.AssembleKernel(FillText);
    }

    /// <summary>The code object of <c>fill_f32</c> for <paramref name="isa"/> in code object format <paramref name="format"/>.</summary>
    /// <exception cref="NotSupportedException">No family handles the target.</exception>
    internal static byte[] FillCodeObject(GcnIsaVersion isa, int format)
    {
        var target = GcnTargets.For(isa);
        return GcnCodeObject.Write(target, isa, format, [Fill(target)]);
    }

    /// <summary>
    /// <c>fill_f32</c>'s kernel arguments packed as its metadata lays them out (<see cref="FillArguments"/>: each at its
    /// offset, of its size, little-endian as the device reads them) into <paramref name="arguments"/>, <see cref="FillArgumentBytes"/> long.
    /// </summary>
    internal static void PackFill(Span<byte> arguments, ulong output, float value, uint count)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(arguments.Length, FillArgumentBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(arguments[FillArguments[0].Offset..], output);
        BinaryPrimitives.WriteSingleLittleEndian(arguments[FillArguments[1].Offset..], value);
        BinaryPrimitives.WriteUInt32LittleEndian(arguments[FillArguments[2].Offset..], count);
    }
}
