#!/usr/bin/env python3
"""inspect_virt_details.py - Search constants in .vmp0, inspect OTHER/vJmp/VM_EXIT handlers,
and statically decode fn_arith_mba bytecode around 0xe3301..0xe3600!"""
import json
import struct
import pefile

pe = pefile.PE(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe", fast_load=False)
vmp0 = next(s for s in pe.sections if s.Name.startswith(b".vmp0"))
data = vmp0.get_data()
base = vmp0.VirtualAddress

print("=== SEARCH FOR CASE0 CONSTANTS IN case0_virt.exe .vmp0 ===")
consts = [
    ("fn_arith_mba: 0x9E3779B97F4A7C15", struct.pack("<Q", 0x9E3779B97F4A7C15)),
    ("fn_arith_mba: 0xBF58476D1CE4E5B9", struct.pack("<Q", 0xBF58476D1CE4E5B9)),
    ("fn_branch_loop: 0xEDB88320", struct.pack("<I", 0xEDB88320)),
    ("fn_branch_loop: 0x45D9F3B", struct.pack("<I", 0x045D9F3B)),
    ("fn_branch_loop: 0xA5A55A5A", struct.pack("<I", 0xA5A55A5A)),
    ("fn_switch: 0x13579BDF", struct.pack("<I", 0x13579BDF)),
    ("fn_switch: 0x27D4EB2D", struct.pack("<I", 0x27D4EB2D)),
    ("fn_switch: 0xDEADBEEF", struct.pack("<I", 0xDEADBEEF)),
    ("fn_call_chain: 0x123456789ABCDEF0", struct.pack("<Q", 0x123456789ABCDEF0)),
    ("fn_helper RVA 0x1400017c0", struct.pack("<Q", 0x1400017c0)),
]
for label, pat in consts:
    pos = 0
    hits = []
    while True:
        p = data.find(pat, pos)
        if p == -1:
            break
        hits.append(hex(base + p))
        pos = p + 1
    print(f"  {label:38s}: {hits[:8]} (total {len(hits)})")

# Also check case0_ultra.exe!
pe_u = pefile.PE(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_ultra.exe", fast_load=False)
vmp0_u = next(s for s in pe_u.sections if s.Name.startswith(b".vmp0"))
data_u = vmp0_u.get_data()
base_u = vmp0_u.VirtualAddress
print("\n=== SEARCH FOR CASE0 CONSTANTS IN case0_ultra.exe .vmp0 ===")
for label, pat in consts:
    pos = 0
    hits = []
    while True:
        p = data_u.find(pat, pos)
        if p == -1:
            break
        hits.append(hex(base_u + p))
        pos = p + 1
    print(f"  {label:38s}: {hits[:8]} (total {len(hits)})")

# Inspect OTHER handlers and vJmp and VM_EXIT in virt_256_handlers.json
hmap = json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_256_handlers.json"))["handlers"]
print("\n=== SAMPLE OTHER / vJmp / VM_EXIT HANDLERS IN case0_virt.exe ===")
for op_s, h in hmap.items():
    if h["category"] in ("vJmp", "VM_EXIT") or (h["category"] == "OTHER" and int(op_s) < 90):
        print(f"\n  opcode {h['opcode']} @ {h['rva']} [{h['category']}] opB={h['operand_bytes']} rbp_d={h['rbp_delta']} branches={h['branches']}")
        for t in h["insns_text"][:25]:
            print("    ", t)
