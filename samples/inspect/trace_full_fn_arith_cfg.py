#!/usr/bin/env python3
"""
trace_full_fn_arith_cfg.py:
  1. Decode 0xe3550..0xe3620 and 0xb12c7.. (following vJmp targets!)
  2. Search .vmp0 for any 8-byte pointers into [0xb6400..0xb6660] to locate the exact
     start RVA of fn_arith_mba's core virtualized body!
  3. Inspect what .vmp2 EntryPoint & TLS callback do (do they use a different VM or
     initialize 0x140043900?).
"""
import json
import struct
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

PE_PATH = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
pe = pefile.PE(PE_PATH, fast_load=False)
ib = pe.OPTIONAL_HEADER.ImageBase
vmp0 = next(s for s in pe.sections if s.Name.startswith(b".vmp0"))
vmp0_data = vmp0.get_data()
vmp0_base = vmp0.VirtualAddress


def decode_block(start_rva, max_ops=150):
    pc = start_rva
    rows = []
    for idx in range(max_ops):
        op = pe.get_data(pc, 1)[0]
        info = ISA[op]
        opsz = info["op_bytes"]
        ob = pe.get_data(pc + 1, opsz) if opsz else b""
        oval = None
        if opsz == 1: oval = ob[0]
        elif opsz == 2: oval = struct.unpack("<H", ob)[0]
        elif opsz == 4: oval = struct.unpack("<I", ob)[0]
        elif opsz == 8: oval = struct.unpack("<Q", ob)[0]
        rows.append((idx, pc, bytes([op]) + ob, op, info["cat"], oval))
        pc += 1 + opsz
        if info["cat"] in ("VM_EXIT", "vJmp"):
            break
    return rows, pc


def print_block(title, start_rva, max_ops=150):
    rows, end_pc = decode_block(start_rva, max_ops)
    print(f"\n=== {title}: {hex(start_rva)} .. {hex(end_pc)} ({len(rows)} vOps) ===")
    for idx, pc, raw, op, cat, oval in rows:
        ostr = f"0x{oval:x}" if oval is not None else ""
        print(f"  [{idx:3d}] {hex(pc):>8s}: {raw.hex():20s} op=0x{op:02x} {cat:20s} {ostr}")
    return rows, end_pc


# 1. Decode 0xe355f onwards to vJmp
rows_e3, _ = print_block("fn_arith_mba prologue tail", 0xe3540, 80)

# 2. Decode 0xb12c7 onwards
rows_b1, _ = print_block("target 0xb12c7", 0xb12c7, 80)

# 3. Search .vmp0 for 8-byte VAs in [0x1400b6400..0x1400b6660]
print("\n=== POINTERS INTO [0x1400b6400..0x1400b6660] IN .vmp0 ===")
for off in range(0, len(vmp0_data) - 8):
    v = struct.unpack_from("<Q", vmp0_data, off)[0]
    if 0x1400b6400 <= v <= 0x1400b6660:
        print(f"  at {hex(vmp0_base + off)}: points to VA {hex(v)} (RVA {hex(v - ib)})")

# Also search pointers into [0x1400b1200..0x1400b1400] or references to 0x1400b6...
print("\n=== POINTERS INTO [0x1400b6000..0x1400b6653] IN .vmp0 (exact 8B VAs) ===")
for off in range(0, len(vmp0_data) - 8):
    v = struct.unpack_from("<Q", vmp0_data, off)[0]
    if 0x1400b6000 <= v < 0x1400b6400:
        print(f"  at {hex(vmp0_base + off)}: points to VA {hex(v)} (RVA {hex(v - ib)})")

# 4. Also check 0x140043900 in .vmp2!
ep_rva = pe.OPTIONAL_HEADER.AddressOfEntryPoint
print(f"\n=== case0_virt.exe EP={hex(ep_rva)} ===")
insp = StaticVmpInspector(PE_PATH)
tr, br = insp.trace_linear_block(ep_rva, max_insns=40, follow_calls=True)
print(format_trace(insp.filter_trivial_junk(tr)[:30]))

# TLS callbacks
if hasattr(pe, "DIRECTORY_ENTRY_TLS") and pe.DIRECTORY_ENTRY_TLS:
    cb_va = pe.DIRECTORY_ENTRY_TLS.struct.AddressOfCallBacks
    cb_rva = cb_va - ib
    for i in range(4):
        v = struct.unpack_from("<Q", pe.get_data(cb_rva + i * 8, 8))[0]
        if not v: break
        print(f"TLS[{i}] = {hex(v - ib)}")
        if i == 0:
            tr2, _ = insp.trace_linear_block(v - ib, max_insns=40, follow_calls=True)
            print(format_trace(insp.filter_trivial_junk(tr2)[:25]))
