"""Checks a GCN family's instructions against AMD's machine-readable ISA specifications (the XML files of
https://gpuopen.com/machine-readable-isa/, MIT licensed; not kept in the repository). Development only, as
make_gcn_golden.py:
    python3 -I tools/gcn/compare_isa_xml.py family src/Idrak.Gpu/Hip/GcnTargets.Gfx11.Instructions.cs amdgpu_isa_rdna3.xml amdgpu_isa_rdna3_5.xml
        every row's (mnemonic, encoding, opcode) found in each file, and every encoding the rows use laid out alike
        (its bits, identifier mask and fields) in the first two files;
    python3 -I tools/gcn/compare_isa_xml.py table tests/Idrak.Tests.Library/Gcn/GcnInterpreter.Opcodes.Gfx11.cs amdgpu_isa_rdna3_5.xml
        each of the interpreter's opcode table rows named at its number in each file (the same name, another, or none).
On 2026-12-22 (the files released 2026-02-20): the gfx11 family's 145 rows the same in RDNA 3's and RDNA 3.5's, its 14
encodings laid out alike; the gfx10 family's 144 rows the same in RDNA 2's and RDNA 1's, its 14 encodings alike; the
interpreter's gfx11 table 1,223 of 1,232 rows the same name in RDNA 3.5's, the other 9 not listed there (s_setreg_imm32_b32,
v_fmamk_f32 and others the files list under encodings of their own, and s_nop), none another name.
The gfx12 family's 148 rows (python3 -I tools/gcn/compare_isa_xml.py family src/Idrak.Gpu/Hip/GcnTargets.Gfx12.Instructions.cs
amdgpu_isa_rdna4.xml): every one at its number in RDNA 4's; gfx11's table there 130 of 145, the others the ones gfx12 renames,
renumbers or drops (the scalar adds' s_add_co_*, v_max_num_f32, v_min_num_f32, v_med3_num_f32, v_add_f64 at 0x102, s_waitcnt,
s_waitcnt_vscnt, s_barrier, the buffer_gl*_inv).
"""
import re
import sys
import xml.etree.ElementTree as ET

FAMILY_ENCODINGS = {
    "Sop1": ["ENC_SOP1"], "Sop2": ["ENC_SOP2"], "Sopk": ["ENC_SOPK"], "Sopc": ["ENC_SOPC"], "Sopp": ["ENC_SOPP"], "Smem": ["ENC_SMEM"],
    "Vop1": ["ENC_VOP1"], "Vop2": ["ENC_VOP2"], "Vopc": ["ENC_VOPC"], "Vop3": ["ENC_VOP3", "VOP3_SDST_ENC"], "Vop3p": ["ENC_VOP3P"],
    "Ds": ["ENC_DS", "ENC_VDS"], "Flat": ["ENC_FLAT", "ENC_VFLAT"], "Global": ["ENC_FLAT_GLOBAL", "ENC_FLAT_GLBL", "ENC_VGLOBAL"],
    "Scratch": ["ENC_FLAT_SCRATCH", "ENC_VSCRATCH"], "Mubuf": ["ENC_MUBUF", "ENC_VBUFFER"],
}
TABLE_ENCODINGS = {
    "sop1": "ENC_SOP1", "sop2": "ENC_SOP2", "sopk": "ENC_SOPK", "sopc": "ENC_SOPC", "sopp": "ENC_SOPP", "smem": "ENC_SMEM",
    "vop1": "ENC_VOP1", "vop2": "ENC_VOP2", "vopc": "ENC_VOPC", "vop3": "ENC_VOP3", "vop3p": "ENC_VOP3P", "ds": "ENC_DS",
    "flat": "ENC_FLAT", "global": "ENC_FLAT_GLOBAL", "scratch": "ENC_FLAT_SCRATCH", "mubuf": "ENC_MUBUF",
}


def read(path):
    """(name, encoding) -> opcodes, and encoding -> (bits, identifier mask, identifiers, fields)."""
    root = ET.parse(path).getroot()
    ops, encodings = {}, {}
    for e in root.iter("Encoding"):
        fields = []
        for f in e.iter("Field"):
            r = f.find("BitLayout/Range")
            if r is not None:
                fields.append((f.findtext("FieldName"), r.findtext("BitOffset"), r.findtext("BitCount")))
        ids = tuple(sorted(i.text for i in e.iter("EncodingIdentifier")))
        encodings[e.findtext("EncodingName")] = (e.findtext("BitCount"), e.findtext("EncodingIdentifierMask"), ids, tuple(sorted(fields)))
    for i in root.iter("Instruction"):
        name = i.findtext("InstructionName")
        for ie in i.iter("InstructionEncoding"):
            ops.setdefault((name, ie.findtext("EncodingName")), set()).add(int(ie.findtext("Opcode")))
    return ops, encodings


def family(table, xmls):
    rows = re.findall(r'Row\(GcnOp\.\w+, "([\w.]+)", (\w+), (0x[0-9A-Fa-f]+|\d+)', open(table, encoding="utf-8").read())
    print(f"{len(rows)} rows in {table}")
    read_xmls = [(x, *read(x)) for x in xmls]
    for path, ops, _ in read_xmls:
        bad = []
        for mnemonic, fmt, code in rows:
            want = int(code, 0)
            found = [(enc, sorted(ops[(mnemonic.upper(), enc)])) for enc in FAMILY_ENCODINGS[fmt] if (mnemonic.upper(), enc) in ops]
            if not any(want in codes for _, codes in found):
                bad.append(f"{mnemonic} {fmt} 0x{want:X}: {found or 'not in the file'}")
        print(f"{path}: {len(rows) - len(bad)} of {len(rows)} rows match" + "".join(f"\n  {b}" for b in bad))
    if len(read_xmls) >= 2:
        (a, _, ea), (b, _, eb) = read_xmls[0], read_xmls[1]
        used = sorted({e for _, fmt, _ in rows for e in FAMILY_ENCODINGS[fmt] if e in ea})
        for enc in used:
            if enc not in eb:
                print(f"encoding {enc}: in {a}, not in {b}")
            elif ea[enc][:2] != eb[enc][:2] or ea[enc][3] != eb[enc][3]:
                print(f"encoding {enc} differs:\n  {a} {ea[enc][0]} bits, mask {ea[enc][1]}, fields {ea[enc][3]}\n  {b} {eb[enc][0]} bits, mask {eb[enc][1]}, fields {eb[enc][3]}")
            else:
                print(f"encoding {enc}: the same bits, identifier mask and fields in both")


def table(path, xmls):
    body = open(path, encoding="utf-8").read().split('"""')[1]
    rows = [line.split() for line in body.split("\n") if line.strip()]
    for x in xmls:
        by_code = {}
        for (name, enc), codes in read(x)[0].items():
            for code in codes:
                by_code.setdefault((enc, code), set()).add(name)
        same = other = missing = 0
        notes = []
        for r in rows:
            fmt, code, name = r[0], int(r[1], 16), r[3]
            stem = name[:-4] if name.endswith(("_e32", "_e64")) else name
            enc = TABLE_ENCODINGS.get(fmt)
            if enc == "ENC_VOP3" and (enc, code) not in by_code and ("VOP3_SDST_ENC", code) in by_code:
                enc = "VOP3_SDST_ENC"
            names = by_code.get((enc, code))
            if names is None:
                missing += 1
                notes.append(f"{fmt} {code:03x} {name}: none there")
            elif stem.upper() in names:
                same += 1
            else:
                other += 1
                notes.append(f"{fmt} {code:03x} {name}: {sorted(names)}")
        print(f"{x}: {len(rows)} rows, {same} the same name, {other} another name, {missing} none" + "".join(f"\n  {n}" for n in notes))


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("family", "table"):
        sys.exit(__doc__)
    (family if sys.argv[1] == "family" else table)(sys.argv[2], sys.argv[3:])
