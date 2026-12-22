#!/usr/bin/env python3
"""inspect_branch_and_mut_sw.py - Print fn_branch_loop conditional branch synthesis,
verify case0_mut.exe's relocated switch table @ 0xe88c, and test VMExecutorCount=2 in scratch."""
import json
import os
import shutil
import struct
import subprocess
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

# 1. Verify case0_mut.exe relocated switch table at 0x5000 + 0x988c = 0xe88c!
pe_m = pefile.PE(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_mut.exe", fast_load=False)
vals = struct.unpack("<8i", pe_m.get_data(0xe88c, 32))
print("=== 1. case0_mut.exe RELOCATED SWITCH TABLE @ 0xe88c (base 0x5000) ===")
for i, v in enumerate(vals):
    tgt = 0x5000 + v
    sec = pe_m.get_section_by_rva(tgt)
    sname = sec.Name.rstrip(b"\x00").decode() if sec else "?"
    print(f"  case[{i}]: delta={hex(v & 0xffffffff)} -> RVA {hex(tgt)} ({sname})")

# 2. Decode fn_branch_loop core conditional branch synthesis (0x1d323) & loop back-edge (0x78565)!
pe_v = pefile.PE(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe", fast_load=False)
isa = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}

def dump_vbb(start_rva, label):
    pc = start_rva
    print(f"\n=== {label} @ {hex(start_rva)} ===")
    for i in range(200):
        op = pe_v.get_data(pc, 1)[0]
        info = isa[op]
        sz = info["op_bytes"]
        ob = pe_v.get_data(pc + 1, sz) if sz else b""
        ov = int.from_bytes(ob, "little") if sz else None
        ostr = f"0x{ov:x}" if ov is not None else ""
        if i >= 45 or info["cat"] in ("vPushImm64_stk64", "vShr64", "vShr32", "vJmp", "VM_EXIT"):
            print(f"  [{i:3d}] {hex(pc):>8s}: {(bytes([op])+ob).hex():20s} {info['cat']:20s} {ostr}")
        pc += 1 + sz
        if info["cat"] in ("vJmp", "VM_EXIT"):
            break

dump_vbb(0x1d323, "2a. fn_branch_loop loop-body `if (crc & 1)` branch vBB")
dump_vbb(0x78565, "2b. fn_branch_loop loop-tail `i < rounds` back-edge vBB")

# 3. Probe VMProtect_Con.exe with VMExecutorCount="2" AND Options="0" vs Options="1" (MemoryProtection)
#    in our own scratch folder F:\0-工具集\vmp研究\samples\inspect\opt_probe\
probe_dir = r"F:\0-工具集\vmp研究\samples\inspect\opt_probe"
os.makedirs(probe_dir, exist_ok=True)
src_exe = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_orig.exe"
src_map = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_orig.map"
shutil.copy2(src_exe, os.path.join(probe_dir, "case0_orig.exe"))
shutil.copy2(src_map, os.path.join(probe_dir, "case0_orig.map"))

vmp_con = r"F:\0-工具集\vmp研究\samples\vmp_demo\extracted\app\VMProtect_Con.exe"
xml_multi = """<?xml version="1.0" encoding="UTF-8"?>
<Document>
    <Protection InputFileName="case0_orig.exe" Options="0" CheckKernelDebugger="false" CompressionMode="0" VMCodeSectionName=".vmp" VMExecutorCount="2" LicenseDataFileName="" OutputFileName="case0_virt_vm2.exe" WaterMarkName="" RunParameters="">
        <Folders/>
        <Procedures>
            <Procedure MapAddress="fn_arith_mba" IncludedInCompilation="true" Options="0" CompilationType="0"/>
            <Procedure MapAddress="fn_branch_loop" IncludedInCompilation="true" Options="0" CompilationType="0"/>
        </Procedures>
    </Protection>
    <DLLBox/>
    <Script IncludedInCompilation="false"></Script>
</Document>
"""
pf_path = os.path.join(probe_dir, "case0_virt_vm2.vmp")
with open(pf_path, "w", encoding="utf-8") as f:
    f.write(xml_multi)

proc = subprocess.run([vmp_con, os.path.join(probe_dir, "case0_orig.exe"), "-pf", pf_path],
                      cwd=probe_dir, capture_output=True, text=True)
print("\n=== 3. MULTI-VM PROBE (VMExecutorCount=2) ===")
print("  rc=", proc.returncode, proc.stdout.strip().splitlines()[-3:] if proc.stdout else proc.stderr)
vm2_exe = os.path.join(probe_dir, "case0_virt_vm2.exe")
if os.path.exists(vm2_exe):
    insp2 = StaticVmpInspector(vm2_exe)
    pe2 = pefile.PE(vm2_exe, fast_load=False)
    for fn, rva in [("fn_arith_mba", 0x1490), ("fn_branch_loop", 0x1520)]:
        tr0, _ = insp2.trace_linear_block(rva, max_insns=4)
        print(f"  {fn} @ {hex(rva)} -> stub:")
        for x in tr0[:3]:
            print(f"    {hex(x['rva'])}: {x['mnemonic']} {x['op_str']}")
        # Follow VM_ENTRY to dispatcher!
        tr1, _ = insp2.trace_linear_block(rva, max_insns=140, follow_calls=True)
        dj = insp2.filter_trivial_junk(tr1)
        print(f"    VM_ENTRY tail (last 10 de-junked insns):")
        for x in dj[-10:]:
            print(f"      {hex(x['rva'])}: {x['mnemonic']:8s} {x['op_str']}")
