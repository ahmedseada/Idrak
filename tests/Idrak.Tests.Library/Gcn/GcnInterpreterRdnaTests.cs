// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// The GCN interpreter on the RDNA families (plan 35, G8a): the decoder against llvm-mc 18's text for every wave64 golden
// form of gfx1010, gfx1030, gfx1100 and gfx1102, and a kernel of Idrak's own gfx10 and gfx11 encoders run in the
// interpreter (its stores on vscnt, its LDS across a barrier), apart from the encoders as the gfx9 tests are.
internal abstract partial class Tests
{
    private static readonly (string Family, string Block, GcnCpu Cpu)[] RdnaInterpreterCpus =
    [
        ("gfx10", "gfx1010-w64", GcnCpu.Gfx1010), ("gfx10", "gfx1030-w64", GcnCpu.Gfx1030),
        ("gfx11", "gfx1100-w64", GcnCpu.Gfx1100), ("gfx11", "gfx1102-w64", GcnCpu.Gfx1102),
    ];

    /// <summary>The family the kernel tests assemble <paramref name="isa"/> with: the one (gfx9, gfx10, gfx11).</summary>
    internal static IGcnTarget KernelTarget(GcnIsaVersion isa) => GcnTargets.For(isa);

    // Every kernel of GcnKernels.All, one text in gfx9's names, assembled by the gfx10 and gfx11 families for each of
    // their CPUs: the printed text (the family's own names, waits and hazard fixes) reads back to the same bytes, and the
    // kernels make one code object the interpreter reads back for its CPU.
    internal static void GcnKernelsRdnaAssembled(Device device)
    {
        _ = device;
        var all = GcnKernels.All;
        foreach (var (processor, cpu) in (ReadOnlySpan<(string, GcnCpu)>)[("gfx1010", GcnCpu.Gfx1010), ("gfx1030", GcnCpu.Gfx1030), ("gfx1100", GcnCpu.Gfx1100), ("gfx1102", GcnCpu.Gfx1102),
                     ("gfx1150", GcnCpu.Gfx1150), ("gfx1151", GcnCpu.Gfx1151), ("gfx1152", GcnCpu.Gfx1152), ("gfx1153", GcnCpu.Gfx1153), ("gfx1200", GcnCpu.Gfx1200), ("gfx1201", GcnCpu.Gfx1201)])
        {
            var isa = GcnIsaVersion.Parse(processor);
            var target = KernelTarget(isa);
            var codes = new List<GcnKernelCode>(all.Count);
            var wrong = new List<string>();
            for (int k = 0; k < all.Count; k++)
            {
                using var asm = new GcnAssembler(target, isa);
                try
                {
                    var code = asm.AssembleKernel(all[k].Text);
                    codes.Add(code);
                    byte[] again = AssembleGcn(target, isa, asm.PrintedText);
                    if (!again.AsSpan().SequenceEqual(code.Code.Span))
                    {
                        wrong.Add($"{all[k].Name}: its printed text reads back to other bytes");
                    }
                }
                catch (Exception e) when (e is GcnSyntaxException or GcnAllocationException or NotSupportedException)
                {
                    wrong.Add($"{all[k].Name}: {e.Message}");
                }
            }

            Check(wrong.Count == 0, $"{processor} ({target.Family}): {wrong.Count} of {all.Count} kernels:\n  " + string.Join("\n  ", wrong.Take(20)));
            byte[] codeObject = GcnCodeObject.Write(target, isa, 5, [.. codes]);
            foreach (var code in codes)
            {
                var image = GcnCodeObjectReader.Read(codeObject, code.Name);
                Check(image.Cpu == cpu && image.Code.Length > 0, $"{processor}: {code.Name} read back for {image.Cpu}");
            }
        }
    }

    internal static void GcnInterpreterRdnaForms(Device device)
    {
        _ = device;
        var counts = new List<string>();
        foreach (var (family, block, cpu) in RdnaInterpreterCpus)
        {
            var records = ReadFormsGolden(family)[block].Records;
            var labels = new Dictionary<string, int>(StringComparer.Ordinal);
            int offset = 0;
            foreach (var (text, bytes) in records)
            {
                if (bytes.Length == 0)
                {
                    labels[text.TrimEnd(':')] = offset;
                }
                else
                {
                    offset += bytes.Length;
                }
            }

            var decoder = new GcnDecoder(cpu);
            var wrong = new List<string>();
            int decoded = 0, twins = 0;
            offset = 0;
            byte[]? previous = null;
            string previousText = "";
            foreach (var (text, bytes) in records)
            {
                if (bytes.Length == 0)
                {
                    continue;
                }

                string expected = Resolve(text, labels, offset);
                offset += bytes.Length;

                // forms.s follows a wave64 form with its wave32 spelling where that differs (vcc_lo for vcc, s0 for
                // s[0:1]); wave64 takes both to the same bytes, which the disassembler prints the wave64 way.
                bool twin = previous is not null && bytes.AsSpan().SequenceEqual(previous) && expected != previousText;
                string want = twin ? previousText : expected;
                try
                {
                    var instruction = decoder.Decode(bytes, 0);
                    if (instruction.Size != bytes.Length || instruction.Text != want)
                    {
                        wrong.Add($"{Convert.ToHexStringLower(bytes)}: '{instruction.Text}' ({instruction.Size} bytes) where llvm-mc printed '{want}' ({bytes.Length})");
                    }
                    else
                    {
                        decoded++;
                        twins += twin ? 1 : 0;
                    }
                }
                catch (GcnDecodeException e)
                {
                    wrong.Add($"{Convert.ToHexStringLower(bytes)} ('{want}'): refused: {e.Message}");
                }

                if (!twin)
                {
                    previous = bytes;
                    previousText = expected;
                }
            }

            int forms = records.Count(r => r.Bytes.Length > 0);
            Check(wrong.Count == 0, $"{block}: {wrong.Count} of {forms} forms differ:\n  " + string.Join("\n  ", wrong.Take(30)));
            Check(decoded == forms && forms > 380 && twins > 10, $"{block}: {decoded} of {forms} forms decoded ({twins} wave32 spellings among them)");
            counts.Add($"{block} {decoded} ({twins} wave32 spellings)");
        }

        Console.WriteLine($"    forms decoded: {string.Join(", ", counts)}");

        // Refused, naming the offset and the words: DPP and SDWA (no kernel of the families uses them), an MTBUF word, a
        // VOP3 literal cut off, and an opcode one CPU of a family lacks (v_dot2_f32_f16 is gfx1030's, not gfx1010's).
        var gfx1030 = new GcnDecoder(GcnCpu.Gfx1030);
        ThrowsNaming<GcnDecodeException>(() => gfx1030.Decode(Words([0x7E0002FA, 0xFF000000]), 0), "DPP on gfx1030", "7E0002FA", "DPP");
        ThrowsNaming<GcnDecodeException>(() => new GcnDecoder(GcnCpu.Gfx1100).Decode(Words([0x7E0002F9, 0x00060606]), 0), "SDWA on gfx1100", "SDWA");
        ThrowsNaming<GcnDecodeException>(() => gfx1030.Decode(Words([0xE8000000, 0x00000000]), 0), "MTBUF", "E8000000", "MTBUF");
        ThrowsNaming<GcnDecodeException>(() => gfx1030.Decode(Words([0xD5030000, 0x000202FF]), 0), "a VOP3 literal cut off", "literal");
        byte[] dot2 = Words([0xCC134000, 0x1C0A0501]);
        Check(GcnOpcodeTable.Find(GcnCpu.Gfx1030, Idrak.Tests.Gcn.GcnFormat.Vop3p, 0x13)?.Name == "v_dot2_f32_f16" && GcnOpcodeTable.Find(GcnCpu.Gfx1010, Idrak.Tests.Gcn.GcnFormat.Vop3p, 0x13) is null,
            "v_dot2_f32_f16 is gfx1030's and not gfx1010's");
        ThrowsNaming<GcnDecodeException>(() => new GcnDecoder(GcnCpu.Gfx1010).Decode(dot2, 0), "v_dot2_f32_f16 on gfx1010", "0x13", "gfx1010");

        // A VOP3 literal (RDNA's third word), and the renamed mnemonics read as gfx9's for their semantics.
        var literal = gfx1030.Decode(Words([0xD5030000, 0x0001FF01, 0x3E800000]), 0);
        Check(literal.Size == 12 && literal.Text == "v_add_f32_e64 v0, v1, 0x3e800000", $"a VOP3 literal: '{literal.Text}' ({literal.Size} bytes)");
        foreach (var (stem, gfx9) in (ReadOnlySpan<(string, string)>)[
                     ("v_add_nc_u32", "v_add_u32"), ("s_load_b128", "s_load_dwordx4"), ("global_load_b32", "global_load_dword"), ("global_store_b128", "global_store_dwordx4"),
                     ("global_load_u8", "global_load_ubyte"), ("global_store_b16", "global_store_short"), ("global_atomic_add_u32", "global_atomic_add"),
                     ("ds_load_b128", "ds_read_b128"), ("ds_store_2addr_b32", "ds_write2_b32"), ("ds_load_2addr_stride64_b32", "ds_read2st64_b32"),
                     ("s_and_not1_b64", "s_andn2_b64"), ("s_and_not1_saveexec_b64", "s_andn2_saveexec_b64"), ("s_mov_b32", "s_mov_b32")])
        {
            Check(GcnOpcodeTable.Gfx9Stem(stem) == gfx9, $"{stem} reads as {GcnOpcodeTable.Gfx9Stem(stem)}, not {gfx9}");
        }

        var unmodelled = RdnaInterpreterCpus.SelectMany(c => ReadFormsGolden(c.Family)[c.Block].Records.Where(r => r.Bytes.Length > 0)
                .Select(r => (c.Block, Instruction: new GcnDecoder(c.Cpu).Decode(r.Bytes, 0))))
            .Where(r => r.Instruction.Opcode.Execute is null).Select(r => $"{r.Block} {r.Instruction.Opcode.Name}").Distinct().ToList();
        Check(unmodelled.Count == 0, $"every golden form's opcode has semantics; these have none: {string.Join(", ", unmodelled)}");
    }

    // A kernel in each family's names: two loads around a store (the store on vscnt, so the first load's use waits
    // vmcnt(1)), a product and a sum, an LDS write read back across a barrier by the neighbouring lane, and a store.
    private const string RdnaRunKernel = """
        .kernel stores
        .arg x, 8, global
        .arg out, 8, global
        .arg res, 8, global
        .lds 512
        .reqd_workgroup_size 128, 1, 1
        .user_sgpr kernarg_segment_ptr
        .system_sgpr workgroup_id_x
          LOAD4 %s[0:3], s[0:1], 0x0
          LOAD2 %s[6:7], s[0:1], 0x10
          s_lshl_b32 %s4, s2, 7
          v_lshlrev_b32_e32 %v8, 2, v0
          v_add_nc_u32_e32 %v9, %s4, v0
          v_lshlrev_b32_e32 %v0, 2, %v9
          GLOAD %v1, %v0, %s[0:1]
          GSTORE %v0, %v0, %s[2:3]
          GLOAD %v2, %v0, %s[0:1] offset:512
          v_mul_f32_e32 %v3, %v1, %v1
          v_add_f32_e32 %v4, %v3, %v2
          DSTORE %v8, %v4
          s_barrier
          v_xor_b32_e32 %v6, 4, %v8
          DLOAD %v5, %v6
          v_add_f32_e32 %v7, %v5, %v4
          GSTORE %v0, %v7, %s[6:7]
          s_endpgm
        """;

    // Two one-wave workgroups: each stores its part (group * 256 + lane), releases it (RELEASE) and adds 1 to a completion
    // counter; the last reads both parts with LOAD's scope and stores their sum, 256 + 2 * lane.
    private const string ScopeKernel = """
        .kernel scope
        .arg parts, 8, global
        .arg counter, 8, global
        .arg out, 8, global
        .reqd_workgroup_size 64, 1, 1
        .user_sgpr kernarg_segment_ptr
        .system_sgpr workgroup_id_x
          s_load_dwordx4 %s[0:3], s[0:1], 0x0
          s_load_dwordx2 %s[4:5], s[0:1], 0x10
          v_lshlrev_b32_e32 %v0, 2, v0
          s_lshl_b32 %s6, s2, 8
          v_add_u32_e32 %v1, %s6, %v0
          v_add_u32_e32 %v2, %s6, v0
          global_store_dword %v1, %v2, %s[0:1]
          RELEASE
          v_mov_b32_e32 %v3, 0
          v_mov_b32_e32 %v4, 1
          v_mov_b32_e32 %v5, 0
          v_cmp_eq_u32_e32 vcc, 0, v0
          s_and_saveexec_b64 %s[8:9], vcc
          global_atomic_add %v5, %v3, %v4, %s[2:3] glc
          s_or_b64 exec, exec, %s[8:9]
          v_readfirstlane_b32 %s10, %v5
          s_cmp_lg_u32 %s10, 1
          s_cbranch_scc1 .Ldone
          global_load_dword %v6, %v0, %s[0:1]LOAD
          global_load_dword %v7, %v0, %s[0:1] offset:256LOAD
          v_add_u32_e32 %v8, %v6, %v7
          global_store_dword %v0, %v8, %s[4:5]
        .Ldone:
          s_endpgm
        """;

    private const string DotKernel = """
        .kernel dots
        .arg a, 8, global
        .arg b, 8, global
        .arg c, 8, global
        .arg out, 8, global
        .reqd_workgroup_size 64, 1, 1
        .user_sgpr kernarg_segment_ptr
          s_load_dwordx4 %s[0:3], s[0:1], 0x0
          s_load_dwordx4 %s[4:7], s[0:1], 0x10
          v_lshlrev_b32_e32 %v0, 2, v0
          global_load_dword %v1, %v0, %s[0:1]
          global_load_dword %v2, %v0, %s[2:3]
          global_load_dword %v3, %v0, %s[4:5]
          DOT %v4, %v1, %v2, %v3MODIFIERS
          global_store_dword %v0, %v4, %s[6:7]
          s_endpgm
        """;

    internal static void GcnIntegerDots(Device device)
    {
        _ = device;

        // The bytes llvm-mc gives (llvm/test/MC/AMDGPU: dl-insts.s for gfx906, gfx1011_dlops.s for gfx10.1.1 to 10.3,
        // gfx11_asm_vop3p.s and gfx12_asm_vop3p.s); neg_lo:[1,1,0]'s are its form with NEG_LO's bits 29 and 30 of the second
        // word set, as AMD's RDNA 3 and 4 ISA files place them (llvm-mc's neg_lo:[1,0,0] and [0,1,0] set bit 29 and 30).
        (string Cpu, string Text, string Bytes)[] encoded =
        [
            ("gfx906", "v_dot4_i32_i8 v0, v1, v2, v3", "0040a8d301050e1c"),
            ("gfx906", "v_dot4_u32_u8 v0, v1, v2, v3", "0040a9d301050e1c"),
            ("gfx1030", "v_dot4_i32_i8 v0, v1, v2, v3", "004016cc01050e1c"),
            ("gfx1030", "v_dot4_u32_u8 v0, v1, v2, v3", "004017cc01050e1c"),
            ("gfx1100", "v_dot4_i32_iu8 v5, v1, v2, s3", "054016cc01050e18"),
            ("gfx1100", "v_dot4_i32_iu8 v5, v1, v2, s3 neg_lo:[1,1,0]", "054016cc01050e78"),
            ("gfx1201", "v_dot4_i32_iu8 v5, v1, v2, s3", "054016cc01050e18"),
            ("gfx1201", "v_dot4_i32_iu8 v5, v1, v2, s3 neg_lo:[1,1,0]", "054016cc01050e78"),
            // LLVM's v_dot4_i32_i8 on gfx11 and gfx12: v_dot4_i32_iu8 with both sources signed.
            ("gfx1100", "v_dot4_i32_i8 v5, v1, v2, s3", "054016cc01050e78"),
            ("gfx1201", "v_dot4_i32_i8 v5, v1, v2, s3", "054016cc01050e78"),
        ];
        foreach (var (cpu, text, bytes) in encoded)
        {
            var isa = GcnIsaVersion.Parse(cpu);
            string got = Convert.ToHexStringLower(AssembleGcn(KernelTarget(isa), isa, text));
            Check(got == bytes, $"{cpu}: {text} is {got}, llvm-mc's {bytes}");
        }

        foreach (var (cpu, version) in (ReadOnlySpan<(string, string)>)[("gfx90c:xnack-", "9.0.12"), ("gfx1010", "10.1.0")])
        {
            var isa = GcnIsaVersion.Parse(cpu);
            ThrowsNaming<GcnSyntaxException>(() => AssembleGcn(KernelTarget(isa), isa, "v_dot4_i32_i8 v0, v1, v2, v3"), $"v_dot4_i32_i8 on {cpu}", "packed dot products", version);
        }

        var random = new Random(37);
        uint[] Words() => [.. Enumerable.Range(0, 64).Select(_ => (uint)random.Next() << 1 ^ (uint)random.Next())];
        uint[] a = Words(), b = Words(), c = Words();
        static uint Expected(uint x, uint y, uint z, bool signedX, bool signedY)
        {
            int sum = (int)z;
            for (int k = 0; k < 4; k++)
            {
                sum += (signedX ? (sbyte)(x >> 8 * k) : (byte)(x >> 8 * k)) * (signedY ? (sbyte)(y >> 8 * k) : (byte)(y >> 8 * k));
            }

            return (uint)sum;
        }

        (string Cpu, string Dot, string Modifiers, bool SignedA, bool SignedB)[] runs =
        [
            ("gfx906", "v_dot4_i32_i8", "", true, true), ("gfx906", "v_dot4_u32_u8", "", false, false),
            ("gfx1030", "v_dot4_i32_i8", "", true, true), ("gfx1030", "v_dot4_u32_u8", "", false, false),
            ("gfx1100", "v_dot4_i32_iu8", " neg_lo:[1,1,0]", true, true), ("gfx1100", "v_dot4_i32_iu8", " neg_lo:[0,1,0]", false, true),
            ("gfx1100", "v_dot4_i32_iu8", "", false, false), ("gfx1100", "v_dot4_u32_u8", "", false, false),
            ("gfx1201", "v_dot4_i32_iu8", " neg_lo:[1,1,0]", true, true), ("gfx1201", "v_dot4_i32_iu8", " neg_lo:[1,0,0]", true, false),
            ("gfx1201", "v_dot4_u32_u8", "", false, false),
        ];
        foreach (var (cpu, dot, modifiers, signedA, signedB) in runs)
        {
            var isa = GcnIsaVersion.Parse(cpu);
            var target = KernelTarget(isa);
            using var asm = new GcnAssembler(target, isa);
            var code = asm.AssembleKernel(Encoding.UTF8.GetBytes(DotKernel.Replace("DOT", dot, StringComparison.Ordinal).Replace("MODIFIERS", modifiers, StringComparison.Ordinal)), null);
            var image = GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), "dots");
            var memory = new GcnMemory();
            ulong pa = memory.Map<uint>("a", a), pb = memory.Map<uint>("b", b), pc = memory.Map<uint>("c", c), output = memory.Map("out", 64 * 4);
            var arguments = new byte[32];
            BinaryPrimitives.WriteUInt64LittleEndian(arguments, pa);
            BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(8), pb);
            BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(16), pc);
            BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(24), output);
            GcnInterpreter.Run(image, memory, new GcnDispatch { Workgroups = (1, 1, 1), WorkgroupSize = (64, 1, 1), Arguments = arguments });
            var got = memory.Read<uint>(output, 64);
            int bad = Enumerable.Range(0, 64).Count(lane => got[lane] != Expected(a[lane], b[lane], c[lane], signedA, signedB));
            Check(bad == 0, $"{cpu}: {dot}{modifiers}: {bad} of 64 lanes differ (lane 0: {got[0]:x8}, {Expected(a[0], b[0], c[0], signedA, signedB):x8} expected)");
        }
    }

    internal static void GcnDeviceScope(Device device)
    {
        _ = device;
        const string Release = "s_waitcnt vmcnt(0) vscnt(0)", Scope = " scope:SCOPE_DEV";
        string Text(string release, string load) => ScopeKernel.Replace("RELEASE", release, StringComparison.Ordinal).Replace("LOAD", load, StringComparison.Ordinal);
        (GcnKernelCode Code, GcnKernelImage Image, string Printed) Build(GcnIsaVersion isa, string text)
        {
            var target = KernelTarget(isa);
            using var asm = new GcnAssembler(target, isa);
            var code = asm.AssembleKernel(Encoding.UTF8.GetBytes(text), null);
            string printed = asm.PrintedText;
            Check(AssembleGcn(target, isa, printed).AsSpan().SequenceEqual(code.Code.Span), $"{isa}: the printed text reads back to other bytes:\n{printed}");
            return (code, GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), "scope"), printed);
        }

        uint[] Run(GcnKernelImage image, ulong seed)
        {
            var memory = new GcnMemory();
            ulong parts = memory.Map("parts", 128 * 4), counter = memory.Map("counter", 4), output = memory.Map("out", 64 * 4);
            var arguments = new byte[24];
            BinaryPrimitives.WriteUInt64LittleEndian(arguments, parts);
            BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(8), counter);
            BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(16), output);
            GcnInterpreter.Run(image, memory, new GcnDispatch { Workgroups = (2, 1, 1), WorkgroupSize = (64, 1, 1), Arguments = arguments, Seed = seed, ShuffleGroups = seed != 1 });
            return memory.Read<uint>(output, 64);
        }

        void Refused(string what, GcnKernelImage image, string naming)
        {
            try
            {
                Run(image, 1);
                Run(image, 2);
                Check(false, $"{what}: ran without a failure");
            }
            catch (GcnInterpreterException e)
            {
                Check(e.Kind == GcnFailure.Race && e.Message.Contains(naming, StringComparison.Ordinal), $"{what}: a race naming '{naming}', not {e.Kind}: {e.Message}");
            }
        }

        foreach (string cpu in (ReadOnlySpan<string>)["gfx90c", "gfx1030", "gfx1100", "gfx1201"])
        {
            var isa = GcnIsaVersion.Parse(cpu);
            var (code, image, printed) = Build(isa, Text(Release, Scope));
            foreach (ulong seed in (ReadOnlySpan<ulong>)[1, 2])
            {
                var sums = Run(image, seed);
                int bad = Enumerable.Range(0, 64).Count(lane => sums[lane] != (uint)(256 + 2 * lane));
                Check(bad == 0, $"{cpu}, seed {seed}: {bad} of 64 sums differ (lane 0: {sums[0]}, 256 expected)");
            }

            var lines = printed.Split('\n').Select(l => l.Split(';')[0].Trim()).Where(l => l.Length > 0).ToList();
            var loads = lines.Where(l => l.StartsWith("global_load", StringComparison.Ordinal)).ToList();
            int atomic = lines.FindIndex(l => l.StartsWith("global_atomic", StringComparison.Ordinal));
            if (cpu == "gfx90c")
            {
                // gfx9: the same bytes as its own spellings, vmcnt(0) for the stores and glc for the device's scope.
                var (old, _, _) = Build(isa, Text("s_waitcnt vmcnt(0)", " glc"));
                Check(old.Code.Span.SequenceEqual(code.Code.Span), $"gfx90c: vscnt(0) and scope:SCOPE_DEV give other bytes than vmcnt(0) and glc:\n{printed}");
                Check(loads.Count == 2 && loads.All(l => l.EndsWith(" glc", StringComparison.Ordinal)) && !printed.Contains("vscnt", StringComparison.Ordinal),
                    $"gfx90c: glc loads, no vscnt:\n{printed}");
                continue;
            }

            if (cpu == "gfx1201")
            {
                // ISA 12: the release waits for the stores by s_wait_storecnt, the loads carry their scope field, the atomic
                // its return and the device's scope; gfx9's vmcnt(0) retires no store (nothing released), glc on a load is
                // refused (ISA 12 has none).
                int stored = lines.FindIndex(l => l.StartsWith("global_store", StringComparison.Ordinal));
                Check(atomic > stored && stored >= 0 && lines.Skip(stored).Take(atomic - stored).Any(l => l == "s_wait_storecnt 0x0")
                      && lines[atomic].EndsWith(" th:TH_ATOMIC_RETURN scope:SCOPE_DEV", StringComparison.Ordinal),
                    $"{cpu}: the release waits for the stores (s_wait_storecnt 0x0) before the returning atomic at the device's scope:\n{printed}");
                Check(loads.Count == 2 && loads.All(l => l.EndsWith(" scope:SCOPE_DEV", StringComparison.Ordinal)), $"{cpu}: device-scope loads are scope:SCOPE_DEV:\n{printed}");
                Refused($"{cpu}: the release written vmcnt(0)", Build(isa, Text("s_waitcnt vmcnt(0)", Scope)).Image, "workgroups run in no set order");
                Refused($"{cpu}: the loads at the compute unit's scope", Build(isa, Text(Release, "")).Image, "no glc");
                Check(Throws<GcnSyntaxException>(() => Build(isa, Text(Release, " glc"))), $"{cpu}: a load's glc is refused");
                continue;
            }

            bool isa10 = cpu == "gfx1030";
            int store = lines.FindIndex(l => l.StartsWith("global_store", StringComparison.Ordinal));
            Check(atomic > store && store >= 0 && lines.Skip(store).Take(atomic - store).Any(l => l == "s_waitcnt_vscnt null, 0x0"),
                $"{cpu}: the release waits for the stores (s_waitcnt_vscnt null, 0x0) between the store and the atomic:\n{printed}");
            Check(loads.Count == 2 && loads.All(l => isa10 ? l.EndsWith(" glc dlc", StringComparison.Ordinal) : l.EndsWith(" glc", StringComparison.Ordinal)),
                $"{cpu}: device-scope loads are {(isa10 ? "glc dlc" : "glc")}:\n{printed}");

            // gfx9's spellings on RDNA: vmcnt(0) retires no store, so nothing is released; ISA 10's glc alone may read a
            // stale line of the shader array's L1 (ISA 11's glc is its device scope: the same bytes).
            Refused($"{cpu}: the release written vmcnt(0)", Build(isa, Text("s_waitcnt vmcnt(0)", Scope)).Image, "workgroups run in no set order");
            var glc = Build(isa, Text(Release, " glc"));
            if (isa10)
            {
                Refused($"{cpu}: the loads written glc", glc.Image, "no dlc");
            }
            else
            {
                Check(glc.Code.Code.Span.SequenceEqual(code.Code.Span), $"{cpu}: glc and scope:SCOPE_DEV give other bytes");
            }
        }

        // vscnt alone: on RDNA only s_waitcnt_vscnt, on gfx9 vmcnt; s_dcache_inv at the device's scope; the refusals.
        foreach (string cpu in (ReadOnlySpan<string>)["gfx90c", "gfx1030", "gfx1100"])
        {
            var isa = GcnIsaVersion.Parse(cpu);
            var target = KernelTarget(isa);
            bool rdna = cpu != "gfx90c";
            byte[] Bytes(string text) => AssembleGcn(target, isa, text);
            Check(Bytes("s_waitcnt vscnt(2)").AsSpan().SequenceEqual(Bytes(rdna ? "s_waitcnt_vscnt null, 2" : "s_waitcnt vmcnt(2)")), $"{cpu}: s_waitcnt vscnt(2) alone");
            Check(Bytes("s_waitcnt vmcnt(1) lgkmcnt(0) vscnt(0)").AsSpan().SequenceEqual(Bytes(rdna ? "s_waitcnt vmcnt(1) lgkmcnt(0)\ns_waitcnt_vscnt null, 0" : "s_waitcnt vmcnt(0) lgkmcnt(0)")),
                $"{cpu}: vmcnt(1) lgkmcnt(0) vscnt(0)");
            Check(Bytes("s_dcache_inv scope:SCOPE_DEV").AsSpan().SequenceEqual(Bytes(rdna ? "s_dcache_inv\nbuffer_gl1_inv" : "s_dcache_inv")), $"{cpu}: s_dcache_inv scope:SCOPE_DEV");
            Check(Bytes("s_dcache_inv scope:SCOPE_CU").AsSpan().SequenceEqual(Bytes("s_dcache_inv"))
                  && Bytes("global_load_dword v1, v0, s[0:1] scope:SCOPE_CU").AsSpan().SequenceEqual(Bytes("global_load_dword v1, v0, s[0:1]")),
                $"{cpu}: SCOPE_CU adds nothing");
            Check(Bytes("global_load_dword v1, v0, s[0:1] glc scope:SCOPE_DEV").AsSpan().SequenceEqual(Bytes("global_load_dword v1, v0, s[0:1] scope:SCOPE_DEV")),
                $"{cpu}: glc with the device's scope");
            foreach (var (bad, naming) in (ReadOnlySpan<(string, string)>)[
                         ("global_store_dword v0, v1, s[0:1] scope:SCOPE_DEV", "takes no scope"), ("global_atomic_add v2, v0, v1, s[0:1] glc scope:SCOPE_DEV", "takes no scope"),
                         ("global_load_dword v1, v0, s[0:1] scope:SCOPE_SYS", "'SCOPE_SYS' is not a scope"), ("s_waitcnt vscnt(0) vscnt(1)", "vscnt is named twice"),
                         ("s_waitcnt vscnt(64)", "vscnt is 0 to 63")])
            {
                ThrowsNaming<GcnSyntaxException>(() => Bytes(bad), $"{cpu}: {bad}", naming);
            }
        }

        // The property over GcnKernels.All, whatever kernels it holds (at least one writes the device's scope): every kernel
        // that writes it writes it so each family takes it. For gfx90c its text gives the bytes its text with gfx9's
        // spellings gives (the bytes before the scope was written), so gfx9's code is unchanged; for gfx1030 (ISA 10, the
        // strictest) every glc load is also dlc, a vscnt wait is an s_waitcnt_vscnt and a cache invalidate at the device's
        // scope adds buffer_gl1_inv. And no kernel writes gfx9's spellings alone where the scope is meant: no load with glc
        // (an atomic's glc returns its old value) and no s_dcache_inv without its scope.
        var gfx90c = GcnIsaVersion.Parse("gfx90c");
        var gfx1030 = GcnIsaVersion.Parse("gfx1030");
        var gfx9 = KernelTarget(gfx90c);
        var gfx10 = KernelTarget(gfx1030);
        var scoped = new List<string>();
        var bare = new List<string>();
        static List<string> Lines(string text) => [.. text.Split('\n').Select(l => l.Split(';')[0].Trim()).Where(l => l.Length > 0)];
        foreach (var kernel in GcnKernels.All)
        {
            string text = Encoding.UTF8.GetString(kernel.Text);
            foreach (string line in Lines(text))
            {
                bool load = line.StartsWith("global_load", StringComparison.Ordinal) || line.StartsWith("buffer_load", StringComparison.Ordinal)
                    || line.StartsWith("s_load", StringComparison.Ordinal) || line.StartsWith("flat_load", StringComparison.Ordinal);
                if (load && $" {line} ".Contains(" glc ", StringComparison.Ordinal) || line == "s_dcache_inv")
                {
                    bare.Add($"{kernel.Name}: {line}");
                }
            }

            string spelled = text.Replace("s_dcache_inv scope:SCOPE_DEV", "s_dcache_inv", StringComparison.Ordinal).Replace(" scope:SCOPE_DEV", " glc", StringComparison.Ordinal)
                .Replace(" vscnt(0)", "", StringComparison.Ordinal);
            if (spelled == text)
            {
                continue;
            }

            using var a = new GcnAssembler(gfx9, gfx90c);
            using var b = new GcnAssembler(gfx9, gfx90c);
            var now = a.AssembleKernel(kernel.Text, null);
            var before = b.AssembleKernel(Encoding.UTF8.GetBytes(spelled), null);
            Check(now.Code.Span.SequenceEqual(before.Code.Span), $"{kernel.Name} (gfx90c): the scope's spellings change its bytes");

            using var c = new GcnAssembler(gfx10, gfx1030);
            c.AssembleKernel(kernel.Text, null);
            var printed = Lines(c.PrintedText);
            var glcLoads = printed.Where(l => l.StartsWith("global_load", StringComparison.Ordinal) && $" {l} ".Contains(" glc ", StringComparison.Ordinal)).ToList();
            bool scopedLoads = Lines(text).Any(l => l.StartsWith("global_load", StringComparison.Ordinal) && l.Contains(" scope:SCOPE_DEV", StringComparison.Ordinal));
            Check(!scopedLoads || glcLoads.Count > 0, $"{kernel.Name} (gfx1030): its loads at the device's scope print no glc");
            Check(glcLoads.All(l => $" {l} ".Contains(" dlc ", StringComparison.Ordinal)), $"{kernel.Name} (gfx1030): a glc load without dlc: {glcLoads.FirstOrDefault(l => !l.Contains(" dlc", StringComparison.Ordinal))}");
            Check(!text.Contains("vscnt(", StringComparison.Ordinal) || printed.Any(l => l.StartsWith("s_waitcnt_vscnt", StringComparison.Ordinal)),
                $"{kernel.Name} (gfx1030): a vscnt wait without s_waitcnt_vscnt");
            Check(!text.Contains("s_dcache_inv scope:SCOPE_DEV", StringComparison.Ordinal) || printed.Contains("buffer_gl1_inv"),
                $"{kernel.Name} (gfx1030): s_dcache_inv at the device's scope without buffer_gl1_inv");
            scoped.Add(kernel.Name);
        }

        Check(bare.Count == 0, $"gfx9's spellings alone where the device's scope is meant: {string.Join("; ", bare.Take(8))}");
        Check(scoped.Count >= 1, "no kernel writes the device's scope: the check reaches nothing");
        Console.WriteLine($"    {scoped.Count} kernels write the device's scope, each gfx9's bytes on gfx90c and dlc, vscnt and gl1_inv on gfx1030: {string.Join(", ", scoped)}");
    }

    internal static void GcnInterpreterRdnaRun(Device device)
    {
        _ = device;
        const int Groups = 3, Block = 128, Count = Groups * Block;
        var random = new Random(35);
        var x = new float[Count + Block * 2];
        for (int k = 0; k < x.Length; k++)
        {
            x[k] = (float)(random.NextDouble() * 4 - 2);
        }

        foreach (var (target, cpu, names) in new[]
                 {
                     (GcnTargets.Gfx10Family, "gfx1030", (Load4: "s_load_dwordx4", Load2: "s_load_dwordx2", Load: "global_load_dword", Store: "global_store_dword", DsStore: "ds_write_b32", DsLoad: "ds_read_b32")),
                     (GcnTargets.Gfx11Family, "gfx1100", (Load4: "s_load_b128", Load2: "s_load_b64", Load: "global_load_b32", Store: "global_store_b32", DsStore: "ds_store_b32", DsLoad: "ds_load_b32")),
                     (GcnTargets.Gfx12Family, "gfx1201", (Load4: "s_load_b128", Load2: "s_load_b64", Load: "global_load_b32", Store: "global_store_b32", DsStore: "ds_store_b32", DsLoad: "ds_load_b32")),
                 })
        {
            var isa = GcnIsaVersion.Parse(cpu);
            string text = RdnaRunKernel.Replace("LOAD4", names.Load4, StringComparison.Ordinal).Replace("LOAD2", names.Load2, StringComparison.Ordinal).Replace("GLOAD", names.Load, StringComparison.Ordinal)
                .Replace("GSTORE", names.Store, StringComparison.Ordinal).Replace("DSTORE", names.DsStore, StringComparison.Ordinal).Replace("DLOAD", names.DsLoad, StringComparison.Ordinal);
            using var asm = new GcnAssembler(target, isa);
            var code = asm.AssembleKernel(Encoding.UTF8.GetBytes(text), null);
            string printed = asm.PrintedText;
            var image = GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), "stores");
            Check(image.Cpu.ToString().Equals(cpu, StringComparison.OrdinalIgnoreCase) && image.UsableSgprs == 106 && image.Descriptor.Vgprs % 8 == 0,
                $"{cpu}: the code object reads back as {image.Cpu}, {image.UsableSgprs} SGPRs, {image.Descriptor.Vgprs} VGPRs");

            // The decoder's text of every instruction is the assembler's printed line (LLVM's syntax both).
            var lines = printed.Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0 && l[0] is not ('.' or ';') && !l.EndsWith(':')).ToList();
            var decoded = new GcnDecoder(image.Cpu).DecodeAll(image.Code.AsSpan(image.Entry, code.Code.Length)).Select(i => i.Text).ToList();
            Check(decoded.SequenceEqual(lines), $"{cpu}: the decoder prints the kernel otherwise than the assembler:\n  decoded: {string.Join(" | ", decoded)}\n  printed: {string.Join(" | ", lines)}");
            Check(cpu == "gfx1201"
                    ? printed.Contains("s_wait_loadcnt 0x1", StringComparison.Ordinal) && printed.Contains("s_wait_storecnt 0x0", StringComparison.Ordinal)
                      && printed.Contains("s_barrier_signal -1", StringComparison.Ordinal)
                    : printed.Contains("s_waitcnt vmcnt(1)", StringComparison.Ordinal) && printed.Contains("s_waitcnt_vscnt null, ", StringComparison.Ordinal),
                $"{cpu}: the store waits on vscnt (ISA 12: storecnt), the first load's use vmcnt(1) (ISA 12: loadcnt):\n{printed}");

            var arguments = new byte[24];
            foreach (ulong seed in (ReadOnlySpan<ulong>)[1, 2])
            {
                var memory = new GcnMemory();
                ulong xAddress = memory.Map<float>("x", x);
                ulong outAddress = memory.Map("out", Count * 4);
                ulong resAddress = memory.Map("res", Count * 4);
                BinaryPrimitives.WriteUInt64LittleEndian(arguments, xAddress);
                BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(8), outAddress);
                BinaryPrimitives.WriteUInt64LittleEndian(arguments.AsSpan(16), resAddress);
                GcnInterpreter.Run(image, memory, new GcnDispatch { Workgroups = (Groups, 1, 1), WorkgroupSize = (Block, 1, 1), Arguments = arguments, Seed = seed, ShuffleGroups = seed != 1 });
                var offsets = memory.Read<uint>(outAddress, Count);
                var results = memory.Read<float>(resAddress, Count);
                int bad = 0;
                string first = "";
                for (int t = 0; t < Count; t++)
                {
                    int partner = t ^ 1;
                    float own = x[t] * x[t] + x[t + Block], other = x[partner] * x[partner] + x[partner + Block];
                    float expected = other + own;
                    if (offsets[t] != (uint)(4 * t) || BitConverter.SingleToInt32Bits(results[t]) != BitConverter.SingleToInt32Bits(expected))
                    {
                        first = bad++ == 0 ? $"element {t}: out {offsets[t]}, res {results[t]} where the CPU gives {4 * t} and {expected}" : first;
                    }
                }

                Check(bad == 0, $"{cpu}, seed {seed}: {bad} of {Count} elements differ: {first}");
            }

            // wave32 code is refused (the interpreter runs waves of 64).
            var wave32 = image with { Descriptor = image.Descriptor with { Properties = (ushort)(image.Descriptor.Properties | 0x400) } };
            ThrowsNaming<GcnInterpreterException>(() => GcnInterpreter.Run(wave32, new GcnMemory(), new GcnDispatch { Workgroups = (1, 1, 1), WorkgroupSize = (Block, 1, 1), Arguments = arguments }),
                $"{cpu}: wave32", "wave32");
        }
    }
}
