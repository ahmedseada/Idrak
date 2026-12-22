"""Makes the GCN interpreter's gfx12 opcode table (tests/Idrak.Tests.Library/Gcn/GcnInterpreter.Opcodes.Gfx12.cs) from its
gfx11 table and AMD's machine-readable RDNA 4 ISA (amdgpu_isa_rdna4.xml, https://gpuopen.com/machine-readable-isa/, MIT
licensed; not kept in the repository). Development only, as compare_isa_xml.py:
    python3 -I tools/gcn/make_gfx12_opcode_table.py tests/Idrak.Tests.Library/Gcn/GcnInterpreter.Opcodes.Gfx11.cs amdgpu_isa_rdna4.xml \
        tests/Idrak.Tests.Library/Gcn/GcnInterpreter.Opcodes.Gfx12.cs
No LLVM disassembler is at hand for gfx12, so each of gfx11's rows (its operand template, LLVM 18's) is kept where RDNA 4 has
the instruction: under its own name at the number RDNA 4 gives it in that encoding, or under the name gfx12 gives it
(RENAMED, LLVM's gfx12 mnemonics); a row RDNA 4 does not have is left out. Then the instructions gfx12 adds that Idrak's
kernels write (ADDED). Every row written is one RDNA 4 lists at that number.
"""
import re
import sys
import xml.etree.ElementTree as ET

ENCODINGS = {
    "sop1": ["ENC_SOP1"], "sop2": ["ENC_SOP2"], "sopk": ["ENC_SOPK"], "sopc": ["ENC_SOPC"], "sopp": ["ENC_SOPP"], "smem": ["ENC_SMEM"],
    "vop1": ["ENC_VOP1"], "vop2": ["ENC_VOP2"], "vopc": ["ENC_VOPC"], "vop3": ["ENC_VOP3", "VOP3_SDST_ENC"], "vop3p": ["ENC_VOP3P"],
    "ds": ["ENC_VDS"], "flat": ["ENC_VFLAT"], "global": ["ENC_VGLOBAL"], "scratch": ["ENC_VSCRATCH"], "mubuf": ["ENC_VBUFFER"],
}

# gfx11's mnemonic to gfx12's for the instructions gfx12 renames (LLVM's gfx12 names; the float minimum and maximum are
# IEEE 754-2019's minimumNumber and maximumNumber there).
RENAMED = {
    "s_add_u32": "s_add_co_u32", "s_sub_u32": "s_sub_co_u32", "s_add_i32": "s_add_co_i32", "s_sub_i32": "s_sub_co_i32",
    "s_addc_u32": "s_add_co_ci_u32", "s_subb_u32": "s_sub_co_ci_u32", "s_waitcnt_depctr": "s_wait_alu",
    "v_max_f32": "v_max_num_f32", "v_min_f32": "v_min_num_f32", "v_max_f16": "v_max_num_f16", "v_min_f16": "v_min_num_f16",
    "v_max_f64": "v_max_num_f64", "v_min_f64": "v_min_num_f64", "v_med3_f32": "v_med3_num_f32", "v_med3_f16": "v_med3_num_f16",
    "v_max3_f32": "v_max3_num_f32", "v_min3_f32": "v_min3_num_f32", "v_max3_f16": "v_max3_num_f16", "v_min3_f16": "v_min3_num_f16",
    "v_pk_max_f16": "v_pk_max_num_f16", "v_pk_min_f16": "v_pk_min_num_f16",
}

# gfx12's own instructions Idrak's kernels write, in the table's form (format, number, name, template).
ADDED = [
    ("sop1", 0x4E, "s_barrier_signal", "S0:s1"),
    ("sopp", 0x14, "s_barrier_wait", "K:hex16"),
    ("sopp", 0x40, "s_wait_loadcnt", "K:hex16"),
    ("sopp", 0x41, "s_wait_storecnt", "K:hex16"),
    ("sopp", 0x44, "s_wait_expcnt", "K:hex16"),
    ("sopp", 0x46, "s_wait_dscnt", "K:hex16"),
    ("sopp", 0x47, "s_wait_kmcnt", "K:hex16"),
    ("global", 0x2B, "global_inv", "-"),
]


def read(path):
    root = ET.parse(path).getroot()
    by_name, by_code = {}, {}
    for i in root.iter("Instruction"):
        name = i.findtext("InstructionName").lower()
        for ie in i.iter("InstructionEncoding"):
            enc, code = ie.findtext("EncodingName"), int(ie.findtext("Opcode"))
            by_name.setdefault((name, enc), set()).add(code)
            by_code.setdefault((enc, code), set()).add(name)
    return by_name, by_code


def main(gfx11_cs, xml, out_cs):
    by_name, by_code = read(xml)
    text = open(gfx11_cs, encoding="utf-8").read()
    rows = re.findall(r"^        (\w+) ([0-9a-f]{3}) (\d+) (\S+)(.*)$", text, re.M)
    kept, renamed, renumbered, dropped = [], 0, 0, []
    for fmt, code, _, name, template in rows:
        suffix = name[-4:] if name.endswith(("_e32", "_e64")) else ""
        stem = name[: len(name) - len(suffix)]
        new = RENAMED.get(stem, stem)
        codes = set()
        for enc in ENCODINGS[fmt]:
            codes |= by_name.get((new, enc), set())
        if not codes:
            dropped.append(f"{fmt} {code} {name}")
            continue
        number = int(code, 16)
        if number not in codes:
            if len(codes) != 1:
                dropped.append(f"{fmt} {code} {name} (RDNA 4 numbers {sorted(codes)})")
                continue
            number = codes.pop()
            renumbered += 1
        renamed += new != stem
        kept.append((fmt, number, new + suffix, template.strip()))
    for fmt, number, name, template in ADDED:
        assert any(number in by_name.get((name, enc), set()) for enc in ENCODINGS[fmt]), (fmt, number, name)
        assert not any(r[0] == fmt and r[1] == number for r in kept), (fmt, number, name)
        kept.append((fmt, number, name, template))
    order = list(ENCODINGS)
    kept.sort(key=lambda r: (order.index(r[0]), r[1]))
    lines = [f"        {fmt} {number:03x} 11 {name} {template}".rstrip() for fmt, number, name, template in kept]
    out = f"""// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Tests.Gcn;

// Made by tools/gcn/make_gfx12_opcode_table.py from the gfx11 table and AMD's machine-readable RDNA 4 ISA; do not edit,
// rerun the script. One opcode a line, as the gfx11 table (the CPUs: gfx1200, gfx1201). No LLVM disassembler for gfx12 was
// at hand: each gfx11 row RDNA 4 has, at RDNA 4's number and in gfx12's name, with gfx11's operand template; then the
// instructions gfx12 adds that Idrak's kernels write. {len(kept)} rows ({renamed} renamed, {renumbered} renumbered; {len(dropped)} of
// gfx11's left out).
// The gfx12 family in wave64, in its own word layouts.
internal static partial class GcnOpcodeTable
{{
    internal const string Gfx12Cpus = "gfx1200 gfx1201";

    internal const string Gfx12Text = \"\"\"
{chr(10).join(lines)}
        \"\"\";
}}
"""
    open(out_cs, "w", encoding="utf-8", newline="\r\n").write(out)
    print(f"{len(kept)} rows: {renamed} renamed, {renumbered} renumbered, {len(dropped)} of gfx11's left out")
    for d in dropped[:400]:
        print("  left out:", d)


if __name__ == "__main__":
    main(*sys.argv[1:4])
