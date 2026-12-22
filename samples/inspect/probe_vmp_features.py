#!/usr/bin/env python3
"""probe_vmp_features.py - Compile our own case0_orig.exe with VMExecutorCount=4
and Complexity/Options in samples/inspect/opt_probe to observe multi-VM and handler complexity
directly on our own Case 0 binary."""
import os
import struct
import subprocess
import pefile
from vmp_trace_static import StaticVmpInspector

probe_dir = r"F:\0-工具集\vmp研究\samples\inspect\opt_probe"
vmp_con = r"F:\0-工具集\vmp研究\samples\vmp_demo\extracted\app\VMProtect_Con.exe"

xml = """<?xml version="1.0" encoding="UTF-8"?>
<Document>
    <Protection InputFileName="case0_orig.exe" Options="3" CheckKernelDebugger="false" CompressionMode="0" VMCodeSectionName=".vmp" VMExecutorCount="4" LicenseDataFileName="" OutputFileName="case0_vm4_opt3.exe" WaterMarkName="" RunParameters="">
        <Folders/>
        <Procedures>
            <Procedure MapAddress="fn_arith_mba" IncludedInCompilation="true" Options="0" CompilationType="0"/>
            <Procedure MapAddress="fn_branch_loop" IncludedInCompilation="true" Options="0" CompilationType="0"/>
            <Procedure MapAddress="fn_switch" IncludedInCompilation="true" Options="0" CompilationType="0"/>
            <Procedure MapAddress="fn_mem_struct" IncludedInCompilation="true" Options="0" CompilationType="0"/>
            <Procedure MapAddress="fn_call_chain" IncludedInCompilation="true" Options="0" CompilationType="0"/>
        </Procedures>
    </Protection>
    <DLLBox/>
    <Script IncludedInCompilation="false"></Script>
</Document>
"""
pf = os.path.join(probe_dir, "case0_vm4_opt3.vmp")
with open(pf, "w", encoding="utf-8") as f:
    f.write(xml)

p = subprocess.run([vmp_con, os.path.join(probe_dir, "case0_orig.exe"), "-pf", pf],
                   cwd=probe_dir, capture_output=True)
print("rc =", p.returncode)
out_exe = os.path.join(probe_dir, "case0_vm4_opt3.exe")
pe = pefile.PE(out_exe, fast_load=False)
insp = StaticVmpInspector(out_exe)
print(f"Output size: {os.path.getsize(out_exe):,} B | Imports: {sum(len(d.imports) for d in pe.DIRECTORY_ENTRY_IMPORT)} funcs")

funcs = [
    ("fn_arith_mba",   0x1490),
    ("fn_branch_loop", 0x1520),
    ("fn_switch",      0x15c0),
    ("fn_mem_struct",  0x1700),
    ("fn_call_chain",  0x1800),
]
vm_entries = set()
for fn, rva in funcs:
    tr0, _ = insp.trace_linear_block(rva, max_insns=4)
    # tr0[0] = jmp stub, tr0[1] = push imm, tr0[2] = call vm_entry
    call_rva = tr0[2].get("call_target_rva") if len(tr0) > 2 else None
    vm_entries.add(call_rva)
    tr1, _ = insp.trace_linear_block(rva, max_insns=140, follow_calls=True)
    dj = insp.filter_trivial_junk(tr1)
    # Find lea reg, [rip + ...] (table base) and dispatcher tail
    tail = [f"{hex(x['rva'])}:{x['mnemonic']} {x['op_str']}" for x in dj[-9:]]
    print(f"  {fn:16s}: stub={hex(tr0[1]['rva'])} -> VM_ENTRY={call_rva} | disp_tail={tail[-5:]}")
print(f"Distinct VM_ENTRY routines observed across 5 functions (VMExecutorCount=4): {len(vm_entries)} -> {sorted(vm_entries)}")
