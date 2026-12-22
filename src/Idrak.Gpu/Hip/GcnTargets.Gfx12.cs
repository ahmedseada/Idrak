// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;

namespace Idrak.Gpu.Abstractions;

public static partial class GcnTargets
{
    /// <summary>The gfx12 family (RDNA 4), one of the library's fixed list.</summary>
    internal static IGcnTarget Gfx12Family => Families.Gfx12;

    /// <summary>
    /// The gfx12 family: ISA 12.0.x (RDNA 4: gfx1200, gfx1201), run by Idrak's kernels in waves of 64. Its encodings are ISA
    /// 12's (<see cref="GcnEncoding.Isa12"/>), its instructions gfx11's in RDNA 4's names and numbers (each found so in AMD's
    /// machine-readable RDNA 4 ISA, tools/gcn/compare_isa_xml.py); its waits an instruction a counter, LDS and scalar memory
    /// counted apart; its workgroup ids in ttmp9 and ttmp7 (AMD's RDNA 4 guide, 3.5.3.4: the assembler moves them where the
    /// kernels' text reads them).
    /// </summary>
    private sealed partial class Gfx12 : Gfx10And11
    {
        public override string Family => "gfx12";

        public override GcnEncoding Encoding => GcnEncoding.Isa12;

        public override bool Handles(GcnIsaVersion isa) => isa is { Major: 12, Minor: 0 } && TryMachine(isa, out _, out _, out _);

        // Every version has the integer dot products (LLVM's FeatureISAVersion12: dot7 and dot8-insts).
        public override GcnFeatures Features(GcnIsaVersion isa) => isa is { Major: 12 } ? GcnFeatures.Dot : GcnFeatures.None;

        // gfx1200 and gfx1201 hold 1,536 vector registers a SIMD in wave32, 768 in wave64, allocated in twelves in wave64
        // (LLVM's Feature1536VGPRs in FeatureISAVersion12 and getVGPRAllocGranule), as gfx1100 does.
        protected override int VectorFile(GcnIsaVersion isa) => 768;

        protected override int VectorAllocation(GcnIsaVersion isa) => 12;

        // COMPUTE_PGM_RSRC1: MEM_ORDERED (30) alone. ISA 12 has no DX10_CLAMP or IEEE_MODE: bits 21 and 23 are WG_RR_EN and
        // DISABLE_PERF, left clear as LLVM leaves them (AMDHSAKernelDescriptor.h).
        protected override uint ModeBits => 1u << 30;

        // The SGPRs a VALU read, then written and read again: LLVM gives it to gfx12 but not 12.5 (hasVALUReadSGPRHazard,
        // AMDGPUWaitSGPRHazards) and AMD's RDNA 4 guide (5.7) to every RDNA 4 device. ISA 12 has neither of ISA 11's (LLVM's
        // hasVALUMaskWriteHazard is gfx11's alone, FeatureVALUTransUseHazard 11.0's), and like ISA 10 and 11 no wait states
        // (FeatureNoDataDepHazard).
        public override GcnHazardFixes HazardFixes(GcnIsaVersion? isa) => GcnHazardFixes.SgprReadThenWrite;

        // M0 is 125, null 124, as on gfx11.
        protected override int M0 => 125;

        protected override int Null => 124;

        protected override GcnInstruction?[] ByOp => Index.ByOp;

        protected override FrozenDictionary<string, GcnInstruction>.AlternateLookup<ReadOnlySpan<char>> ByMnemonic => Index.ByMnemonic;

        protected override FrozenDictionary<string, string>.AlternateLookup<ReadOnlySpan<char>> Aliases => Index.Aliases;

        // The counters (AMD's RDNA 4 guide, 5.7.1; LLVM's SIInsertWaitcnts with extended wait counts): loadcnt (vmcnt's
        // place) the vector loads and atomics with a return in order, storecnt (vscnt's) the stores and atomics without one in
        // order, dscnt (lgkmcnt's) LDS in order, kmcnt scalar memory out of order; FLAT both loadcnt and dscnt, out of order.
        public override GcnCounting Counting(GcnMemoryClass memory) => memory switch
        {
            GcnMemoryClass.Vector => new(GcnCounter.Vm, InOrder: true),
            GcnMemoryClass.VectorStore => new(GcnCounter.Vs, InOrder: true),
            GcnMemoryClass.Flat => new(GcnCounter.Vm | GcnCounter.Lgkm, InOrder: false),
            GcnMemoryClass.Lds => new(GcnCounter.Lgkm, InOrder: true),
            GcnMemoryClass.Gds => new(GcnCounter.Lgkm, InOrder: true, DataLock: GcnCounter.Exp),
            GcnMemoryClass.Scalar => new(GcnCounter.Km, InOrder: false),
            _ => default,
        };

        // loadcnt, storecnt and dscnt 6 bits, kmcnt 5, expcnt 3 (the guide's table of counters).
        public override int CounterLimit(GcnCounter counter) => counter switch
        {
            GcnCounter.Vm => 63,
            GcnCounter.Lgkm => 63,
            GcnCounter.Exp => 7,
            GcnCounter.Vs => 63,
            GcnCounter.Km => 31,
            _ => throw new ArgumentOutOfRangeException(nameof(counter), counter, "One counter: loadcnt (Vm), dscnt (Lgkm), expcnt, storecnt (Vs) or kmcnt (Km)."),
        };

        // ISA 12 has no s_waitcnt: each counter is waited on by an instruction of its own, which the assembler writes.
        public override ushort WaitBits(int vmcnt, int expcnt, int lgkmcnt) =>
            throw new NotSupportedException("ISA 12 has no s_waitcnt: it waits on each counter by an instruction of its own (s_wait_loadcnt, s_wait_dscnt and the others).");

        public override (int Vmcnt, int Expcnt, int Lgkmcnt) WaitCounts(ushort bits) =>
            throw new NotSupportedException("ISA 12 has no s_waitcnt: it waits on each counter by an instruction of its own (s_wait_loadcnt, s_wait_dscnt and the others).");

        private static class Index
        {
            public static readonly GcnInstruction?[] ByOp = IndexByOp(Instructions, "gfx12");

            public static readonly FrozenDictionary<string, GcnInstruction>.AlternateLookup<ReadOnlySpan<char>> ByMnemonic =
                Instructions.ToFrozenDictionary(i => i.Mnemonic, StringComparer.Ordinal).GetAlternateLookup<ReadOnlySpan<char>>();

            // gfx9's names of the instructions gfx12 renamed (gfx11's, and the scalar adds with a carry, the float32 minimum,
            // maximum and median, s_waitcnt_depctr's s_wait_alu), the ones Idrak's kernels write.
            public static readonly FrozenDictionary<string, string>.AlternateLookup<ReadOnlySpan<char>> Aliases = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v_add_u32"] = "v_add_nc_u32",
                ["v_sub_u32"] = "v_sub_nc_u32",
                ["v_subrev_u32"] = "v_subrev_nc_u32",
                ["s_load_dword"] = "s_load_b32",
                ["s_load_dwordx2"] = "s_load_b64",
                ["s_load_dwordx4"] = "s_load_b128",
                ["s_load_dwordx8"] = "s_load_b256",
                ["global_load_dword"] = "global_load_b32",
                ["global_load_dwordx4"] = "global_load_b128",
                ["global_load_ubyte"] = "global_load_u8",
                ["global_store_dword"] = "global_store_b32",
                ["global_store_dwordx4"] = "global_store_b128",
                ["global_store_byte"] = "global_store_b8",
                ["global_store_short"] = "global_store_b16",
                ["global_atomic_add"] = "global_atomic_add_u32",
                ["ds_read_b32"] = "ds_load_b32",
                ["ds_read_b128"] = "ds_load_b128",
                ["ds_write_b32"] = "ds_store_b32",
                ["s_andn2_b64"] = "s_and_not1_b64",
                ["s_add_u32"] = "s_add_co_u32",
                ["s_addc_u32"] = "s_add_co_ci_u32",
                ["s_sub_u32"] = "s_sub_co_u32",
                ["s_add_i32"] = "s_add_co_i32",
                ["s_sub_i32"] = "s_sub_co_i32",
                ["v_max_f32"] = "v_max_num_f32",
                ["v_min_f32"] = "v_min_num_f32",
                ["v_med3_f32"] = "v_med3_num_f32",
                ["s_waitcnt_depctr"] = "s_wait_alu",
            }.ToFrozenDictionary(StringComparer.Ordinal).GetAlternateLookup<ReadOnlySpan<char>>();
        }
    }
}
