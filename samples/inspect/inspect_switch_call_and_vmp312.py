#!/usr/bin/env python3
"""
inspect_switch_call_and_vmp312.py:
  1. Inspect fn_call_chain's return-to-VM stub at 0x5260d and its continuation bytecode!
  2. Inspect fn_switch's virtualized jump-table block at 0xc21a2..0xc2270!
  3. Verify case0_ultra.exe's VIP decryption formula across all 5 Case 0 functions!
  4. Verify case0_mut.exe's fn_mem_struct & fn_branch_loop for any instruction splitting/MBA/opaque predicates!
  5. Inspect case0_virt_packed.exe's .vmp2 entry point and VM architecture!
"""
import json
import struct
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

VIRT_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ULTRA_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_ultra.exe"
PACKED_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt_packed.exe"
MUT_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_mut.exe"
ORIG_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_orig.exe"

VIRT_ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
ULTRA_ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\ultra_isa_z3.json"))["isa"].items()}

pe_v = pefile.PE(VIRT_PE, fast_load=False)
insp_v = StaticVmpInspector(VIRT_PE)

def decode_vblock(pe, isa, start_rva, max_ops=200):
    pc = start_rva
    ops = []
    for idx in range(max_ops):
        op = pe.get_data(pc, 1)[0]
        info = isa[op]
        opsz = info["op_bytes"]
        ob = pe.get_data(pc + 1, opsz) if opsz else b""
        oval = None
        if opsz == 1: oval = ob[0]
        elif opsz == 2: oval = struct.unpack("<H", ob)[0]
        elif opsz == 4: oval = struct.unpack("<I", ob)[0]
        elif opsz == 8: oval = struct.unpack("<Q", ob)[0]
        ops.append((idx, pc, bytes([op]) + ob, op, info["cat"], oval))
        pc += 1 + opsz
        if info["cat"] in ("VM_EXIT", "vJmp"):
            break
    return ops, pc

def decrypt_virt_vip(u32):
    x = ((u32 << 1) | (u32 >> 31)) & 0xFFFFFFFF
    x = (x - 0x26A39B19) & 0xFFFFFFFF
    x = ((-x) + 1) & 0xFFFFFFFF
    return (0x100000000 + x) - 0x140000000

def decrypt_ultra_vip(u32):
    x = (~u32) & 0xFFFFFFFF
    x = (x - 1) & 0xFFFFFFFF
    x = int.from_bytes(x.to_bytes(4, "little"), "big")
    x = (~x) & 0xFFFFFFFF
    return (0x100000000 + x) - 0x140000000

print("=== 1. fn_call_chain RETURN-TO-VM STUB @ 0x5260d ===")
tr, _ = insp_v.trace_linear_block(0x5260d, max_insns=6)
print(format_trace(tr))
raw_st = pe_v.get_data(0x5260d, 10)
if raw_st[0] == 0x68:
    imm = struct.unpack_from("<I", raw_st, 1)[0]
    vip2 = decrypt_virt_vip(imm)
    print(f"  Re-entry push 0x{imm:08x} -> VIP2 = {hex(vip2)}")
    ops2, end2 = decode_vblock(pe_v, VIRT_ISA, vip2, 160)
    print(f"  Decoded continuation @ {hex(vip2)}..{hex(end2)} ({len(ops2)} vOps, term={ops2[-1][4]}):")
    for idx, pc, raw, op, cat, oval in ops2:
        if cat == "vPushImm64_stk64" or idx >= len(ops2) - 22 or idx < 22:
            print(f"    [{idx:3d}] {hex(pc):>8s}: {cat:20s} {hex(oval) if oval is not None else ''}")
    # Check second return stub if any!
    for idx, pc, raw, op, cat, oval in ops2:
        if cat == "vPushImm64_stk64" and oval and 0x14000c000 <= oval < 0x1400f0000 and oval != 0x140043900:
            r2 = oval - 0x140000000
            raw2 = pe_v.get_data(r2, 10)
            if raw2[0] == 0x68 and raw2[5] == 0xE8:
                imm2 = struct.unpack_from("<I", raw2, 1)[0]
                vip3 = decrypt_virt_vip(imm2)
                ops3, end3 = decode_vblock(pe_v, VIRT_ISA, vip3, 200)
                print(f"  Second return stub @ {hex(r2)} -> push 0x{imm2:08x} -> VIP3 = {hex(vip3)}..{hex(end3)} ({len(ops3)} vOps, term={ops3[-1][4]})")

print("\n=== 2. fn_switch VIRTUALIZED JUMP TABLE BLOCK @ 0xc21a2 ===")
ops_sw, end_sw = decode_vblock(pe_v, VIRT_ISA, 0xc21a2, 120)
for idx, pc, raw, op, cat, oval in ops_sw:
    print(f"  [{idx:3d}] {hex(pc):>8s}: {raw.hex():20s} {cat:20s} {hex(oval) if oval is not None else ''}")
# Check if an 8-entry jump table sits in .vmp0 (e.g. referenced by a vPushImm64 in 0xc21a2)!
for idx, pc, raw, op, cat, oval in ops_sw:
    if cat == "vPushImm64_stk64" and oval and 0x14000c000 <= oval < 0x1400f2000:
        tbl_rva = oval - 0x140000000
        print(f"  >>> Inspecting virtual switch table @ RVA {hex(tbl_rva)}:")
        vals8 = struct.unpack("<8Q", pe_v.get_data(tbl_rva, 64))
        for i, v in enumerate(vals8):
            print(f"      case[{i}]: VA={hex(v)} (RVA={hex(v - 0x140000000)})")

print("\n=== 3. VERIFY case0_ultra.exe VIP DECRYPT FOR ALL 5 FUNCTIONS ===")
pe_u = pefile.PE(ULTRA_PE, fast_load=False)
u_stubs = [
    ("fn_arith_mba",   0x2072c),
    ("fn_branch_loop", 0x19030),
    ("fn_switch",      0x1f050),
    ("fn_mem_struct",  0x2259d),
    ("fn_call_chain",  0x164b8),
]
for name, srva in u_stubs:
    raw = pe_u.get_data(srva, 10)
    imm = struct.unpack_from("<I", raw, 1)[0]
    call_rva = srva + 10 + struct.unpack_from("<i", raw, 6)[0]
    vip = decrypt_ultra_vip(imm)
    b0 = pe_u.get_data(vip, 1)[0]
    print(f"  {name:16s}: stub={hex(srva)} push 0x{imm:08x} call {hex(call_rva)} ==> VIP={hex(vip)} (first op=0x{b0:02x} {ULTRA_ISA[b0]['cat']})")

print("\n=== 4. case0_mut.exe DETAILED MUTATION PATTERN AUDIT (ALL 5 FUNCTIONS) ===")
insp_m = StaticVmpInspector(MUT_PE)
insp_o = StaticVmpInspector(ORIG_PE)
mut_funcs = [
    ("fn_arith_mba",   0x1490, 0x4e63a),
    ("fn_branch_loop", 0x1520, 0x4e161),
    ("fn_switch",      0x15c0, 0x521da),
    ("fn_mem_struct",  0x1700, 0x523fb),
    ("fn_call_chain",  0x1800, 0x51243),
]
for name, orva, mrva in mut_funcs:
    co = insp_o.explore_cfg(orva, max_blocks=30)
    cm = insp_m.explore_cfg(mrva, max_blocks=60)
    o_ins = sum(b["insn_count"] for b in co.values())
    m_ins = sum(b["insn_count"] for b in cm.values())
    o_jcc = sum(len(b["branches"]) for b in co.values())
    m_jcc = sum(len(b["branches"]) for b in cm.values())
    m_jmps = sum(1 for b in cm.values() for x in b["trace"] if x.get("mnemonic") == "jmp")
    m_flagjunk = sum(1 for b in cm.values() for x in b["trace"] if x.get("mnemonic") in ("clc","stc","cmc","cld","std","lahf","sahf"))
    m_cmptest = sum(1 for b in cm.values() for x in b["trace"] if x.get("mnemonic") in ("cmp","test"))
    o_cmptest = sum(1 for b in co.values() for x in b["trace"] if x.get("mnemonic") in ("cmp","test"))
    print(f"  {name:16s}: orig={o_ins:3d}i ({len(co)}BB, {o_jcc}Jcc, {o_cmptest}cmp/test) -> mut={m_ins:3d}i ({len(cm)}BB, {m_jcc}Jcc, {m_jmps}jmp, {m_flagjunk}flgJnk, {m_cmptest}cmp/test) [{m_ins/o_ins:.2f}x]")

print("\n=== 5. case0_virt_packed.exe .vmp2 ENTRY & VM ===")
pe_p = pefile.PE(PACKED_PE, fast_load=False)
ep_p = pe_p.OPTIONAL_HEADER.AddressOfEntryPoint
insp_p = StaticVmpInspector(PACKED_PE)
tr_p, _ = insp_p.trace_linear_block(ep_p, max_insns=130, follow_calls=True)
print(f"  Packed EP = {hex(ep_p)} (.vmp2), first 6 + last 15 de-junked insns:")
dj = insp_p.filter_trivial_junk(tr_p)
print(format_trace(dj[:6] + dj[-15:], show_bytes=True))
