#!/usr/bin/env python3
"""
inspect_specials_and_fn_arith.py:
  1. Disassemble full CFG of `vBranch_je_op0B` (0x4b951) and `vBranch_jbe_op1B` (0x4b0c5)
     in case0_virt.exe so all 256/256 opcodes are 100% understood.
  2. Decode fn_arith_mba's entry prologue (`0xe3301`..first vJmp) AND its body around `0xb6654`
     using the Z3-proven 256-opcode table (`virt_isa_z3.json`)!
  3. Decode the start of ALL 5 Case 0 virtualized functions (`fn_arith_mba`, `fn_branch_loop`,
     `fn_switch`, `fn_mem_struct`, `fn_call_chain`) to verify their exact entry VIPs!
"""
import json
import struct
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

PE_PATH = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ISA_RAW = json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"]
ISA = {int(k): v for k, v in ISA_RAW.items()}

pe = pefile.PE(PE_PATH, fast_load=False)
insp = StaticVmpInspector(PE_PATH)

print("=== 1. FULL CFG OF vBranch_je_op0B (op=0x11 @ 0x4b951) ===")
cfg1 = insp.explore_cfg(0x4b951, max_blocks=8, max_insns_per_block=60)
for brva, b in cfg1.items():
    print(f"--- Block {b['start_rva']} branches={b['branches']} ---")
    print(format_trace(insp.filter_trivial_junk(b["trace"]), show_bytes=False))

print("\n=== 2. FULL CFG OF vBranch_jbe_op1B (op=0x59 @ 0x4b0c5) ===")
cfg2 = insp.explore_cfg(0x4b0c5, max_blocks=8, max_insns_per_block=80)
for brva, b in cfg2.items():
    print(f"--- Block {b['start_rva']} branches={b['branches']} ---")
    print(format_trace(insp.filter_trivial_junk(b["trace"]), show_bytes=False))

# Helper to compute entry VIP from VM_ENTRY formula in case0_virt.exe:
# esi = rol32(pushed_imm32, 1) - 0x26a39b19; esi = (-esi + 1) & 0xffffffff; va = 0x100000000 + esi
def decrypt_virt_entry_vip(pushed_u32):
    x = ((pushed_u32 << 1) | (pushed_u32 >> 31)) & 0xFFFFFFFF
    x = (x - 0x26A39B19) & 0xFFFFFFFF
    x = ((-x) + 1) & 0xFFFFFFFF
    va = 0x100000000 + x
    return va - pe.OPTIONAL_HEADER.ImageBase

print("\n=== 3. ALL 5 CASE 0 FUNCTIONS ENTRY STUBS -> DECRYPTED INITIAL VIP ===")
stubs = [
    ("fn_arith_mba",   0x1490, 0x16183),
    ("fn_branch_loop", 0x1520, 0x11608),
    ("fn_switch",      0x15c0, 0x1fac8),
    ("fn_mem_struct",  0x1700, 0x11325),
    ("fn_call_chain",  0x1800, 0x12444),
]
for name, orig_rva, stub_rva in stubs:
    raw = pe.get_data(stub_rva, 10)
    assert raw[0] == 0x68 and raw[5] == 0xE8, f"Unexpected stub at {hex(stub_rva)}: {raw.hex()}"
    imm = struct.unpack_from("<I", raw, 1)[0]
    call_rel = struct.unpack_from("<i", raw, 6)[0]
    vm_entry_rva = stub_rva + 10 + call_rel
    vip_rva = decrypt_virt_entry_vip(imm)
    print(f"  {name:16s}: orig={hex(orig_rva)} -> stub={hex(stub_rva)} push 0x{imm:08x}; call {hex(vm_entry_rva)}  ==>  VIP_RVA = {hex(vip_rva)}")

def decode_z3(start_rva, max_ops=120):
    pc = start_rva
    out = []
    for idx in range(max_ops):
        op = pe.get_data(pc, 1)[0]
        info = ISA[op]
        opsz = info["op_bytes"]
        ob = pe.get_data(pc + 1, opsz) if opsz else b""
        if opsz == 1: oval = f"0x{ob[0]:02x}"
        elif opsz == 2: oval = f"0x{struct.unpack('<H', ob)[0]:04x}"
        elif opsz == 4: oval = f"0x{struct.unpack('<I', ob)[0]:08x}"
        elif opsz == 8: oval = f"0x{struct.unpack('<Q', ob)[0]:016x}"
        else: oval = ""
        out.append(f"  [{idx:3d}] {hex(pc):>8s}: {(bytes([op])+ob).hex():20s} op=0x{op:02x} {info['cat']:20s} {oval}")
        pc += 1 + opsz
        if info["cat"] in ("VM_EXIT", "vJmp"):
            break
    return out, pc

print("\n=== 4. fn_arith_mba PROLOGUE FROM 0xe3449 (just before 0x43900 + 0x20 read) TO FIRST vJmp ===")
lines, end_pc = decode_z3(0xe3449, max_ops=120)
print("\n".join(lines))

print("\n=== 5. fn_arith_mba BODY FROM 0xb6653 TO VM_EXIT / vJmp ===")
lines2, end_pc2 = decode_z3(0xb6653, max_ops=260)
print("\n".join(lines2[:120]))
print(f"... total {len(lines2)} ops to {hex(end_pc2)} ...")
if len(lines2) > 120:
    print("\n".join(lines2[-40:]))
