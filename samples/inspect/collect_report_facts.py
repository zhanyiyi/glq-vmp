#!/usr/bin/env python3
"""collect_report_facts.py - Extract exact verified stats, handler family tallies (sum=256),
representative handler disassemblies, and annotated fn_arith_mba bytecode ranges for Report #02."""
import json
import struct
from collections import Counter, defaultdict
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

# 1. Exact 256-handler family grouping for case0_virt.exe and case0_ultra.exe
for label, jpath in [
    ("case0_virt.exe", r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"),
    ("case0_ultra.exe", r"F:\0-工具集\vmp研究\samples\inspect\ultra_isa_z3.json"),
]:
    d = json.load(open(jpath, encoding="utf-8"))
    counts = d["counts"]
    assert sum(counts.values()) == 256, f"Sum != 256: {sum(counts.values())}"
    fams = defaultdict(list)
    for cat, cnt in sorted(counts.items()):
        if cat.startswith(("vPushImm",)): fam = "1_PushImm"
        elif cat.startswith(("vPushVReg", "vPopVReg")): fam = "2_VReg_Ctx"
        elif cat.startswith(("vPushVSP", "vPopVSP", "vPopFlags")): fam = "3_VSP_Flags"
        elif cat.startswith(("vReadMem", "vWriteMem")): fam = "4_Memory_Seg"
        elif cat.startswith(("vAdd", "vSub", "vNor", "vNand")): fam = "5_ALU_AddSubNorNand"
        elif cat.startswith(("vShl", "vShr", "vSar", "vShld", "vShrd")): fam = "6_Shift_Rotate"
        elif cat.startswith(("vMul", "vImul", "vDiv", "vIdiv")): fam = "7_Mul_Div"
        elif cat in ("vJmp", "VM_EXIT"): fam = "8_Control_Exit"
        elif cat.startswith(("vCpuid", "vRdtsc", "vBranch_")): fam = "9_System_Special"
        else: fam = "X_OTHER"
        fams[fam].append((cat, cnt))
    print(f"=== {label} (table={d['table_rva']}, disp={d['disp_rva']}, total={sum(counts.values())}, classes={len(counts)}) ===")
    tot = 0
    for fam in sorted(fams):
        fc = sum(c for _, c in fams[fam])
        tot += fc
        items = ", ".join(f"{k}:{v}" for k, v in fams[fam])
        print(f"  {fam:22s} = {fc:3d}  [{items}]")
    assert tot == 256
    print(f"  SUM CHECK = {tot} (OK)")

# 2. Representative handlers raw+dejunked disassembly in case0_virt.exe
PE_V = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
insp = StaticVmpInspector(PE_V)
isa_v = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
samples = [0x18, 0x0b, 0x51, 0x2c, 0x40, 0x16, 0x57, 0x38, 0x1d, 0x47, 0x2f, 0x3e, 0x19]
print("\n=== REPRESENTATIVE HANDLER DISASSEMBLIES (case0_virt.exe) ===")
for op in samples:
    info = isa_v[op]
    hrva = int(info["rva"], 16)
    tr, br = insp.trace_linear_block(hrva, max_insns=60)
    dj = insp.filter_trivial_junk(tr)
    print(f"\n--- op=0x{op:02x} {info['cat']} @ {hex(hrva)} ({len(tr)} raw / {len(dj)} dejunk) ---")
    print(format_trace(dj[:25], show_bytes=True))

# 3. Check fn_arith_mba decoded trace sections (map vOp index ranges to C lines!)
print("\n=== fn_arith_mba DECODED TRACE LANDMARKS (0xb65c7..0xb683a) ===")
lines = open(r"F:\0-工具集\vmp研究\samples\inspect\fn_arith_mba_virt_decoded.txt", encoding="utf-8").read().splitlines()
data_lines = [l for l in lines if l.startswith("[")]
print(f"Total decoded vOps: {len(data_lines)}")
for idx in range(len(data_lines)):
    l = data_lines[idx]
    if any(k in l for k in ("vPushImm64", "vImul64", "vDiv64", "vShld64", "vShr64", "vShl64", "vSub64", "vAdd64", "vAdd32", "VM_EXIT", "0xb65c7")):
        print(" ", l)
