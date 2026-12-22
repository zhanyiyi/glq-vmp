#!/usr/bin/env python3
"""analyze_handler_table.py - Dump and statically analyze VMP 3.12.0 handler table
and trace references to 0x43900 + steps 40..70 of virt_arith_150.txt."""
import json
import struct
from collections import Counter

import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from vmp_trace_static import StaticVmpInspector

def dump_table(pe_path, table_rva, label):
    pe = pefile.PE(pe_path, fast_load=False)
    ib = pe.OPTIONAL_HEADER.ImageBase
    raw = pe.get_data(table_rva, 256 * 4)
    entries = struct.unpack("<256i", raw)
    targets = [table_rva + delta for delta in entries]
    uniq = sorted(set(targets))
    counts = Counter(targets)
    print(f"=== {label}: table_rva={hex(table_rva)} ===")
    print(f"  256 entries -> {len(uniq)} unique target RVAs")
    print(f"  target range: {hex(min(uniq))} .. {hex(max(uniq))}")
    print(f"  most shared targets (top 10): {[(hex(k), v) for k, v in counts.most_common(10)]}")
    return targets, uniq

t_virt, u_virt = dump_table(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe", 0x4bafc, "case0_virt.exe")
t_ultra, u_ultra = dump_table(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_ultra.exe", 0x4be40, "case0_ultra.exe")

# Check steps 40..70 of virt_arith_150.txt
print("\n=== STEPS 40..72 OF emu_virt_arith ===")
lines = open(r"F:\0-工具集\vmp研究\samples\inspect\virt_arith_150.txt", encoding="utf-8").read().splitlines()
idx = next(i for i, l in enumerate(lines) if "FULL STEP LOG" in l)
for l in lines[idx+41:idx+74]:
    print(l)

# Check what happened at steps 50..69 (which handler generated 0x306c4 and 0x800?)
d = json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\emu_virt_arith.json", encoding="utf-8"))
print("\n=== HANDLERS AT STEPS 46..69 ===")
for st in d["handler_steps"][46:70]:
    h = d["unique_handlers"][st["entry_rva"]]
    mnems = [i["text"] for i in h["insns"] if not i["text"].startswith(("jmp ", "clc", "stc", "cmc", "cmp ", "test "))]
    print(f"  [{st['step_idx']:2d}] {st['entry_rva']} ({st['insn_count']:2d}i): " + " ; ".join(mnems[:10]))

# Check references to 0x43900 in case0_virt.exe (.vmp0, .vmp2)
pe = pefile.PE(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe", fast_load=False)
ib = pe.OPTIONAL_HEADER.ImageBase
print("\n=== SEARCH FOR 0x140043900 (8B) OR RIP-REL TO 0x43900 IN case0_virt.exe ===")
needle = struct.pack("<Q", ib + 0x43900)
for s in pe.sections:
    sname = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
    data = s.get_data()
    pos = 0
    hits = []
    while True:
        p = data.find(needle, pos)
        if p == -1:
            break
        hits.append(hex(s.VirtualAddress + p))
        pos = p + 1
    if hits:
        print(f"  8B abs ref in {sname}: {hits[:20]} (total {len(hits)})")

# Also check RIP-relative lea/mov in .vmp2 and .vmp0 pointing to 0x43900 (48 8d / 48 8b / 48 89)
md = Cs(CS_ARCH_X86, CS_MODE_64)
for s in pe.sections:
    sname = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
    if sname not in (".vmp0", ".vmp2"):
        continue
    data = s.get_data()
    base = s.VirtualAddress
    # Search 4-byte displacement matching target 0x43900: base + i + 4 + disp == 0x43900 => disp = 0x43900 - (base + i + 4)
    rip_hits = []
    for i in range(3, len(data) - 4):
        disp = struct.unpack_from("<i", data, i)[0]
        if base + i + 4 + disp == 0x43900:
            # Verify it's a valid RIP-rel instruction starting 2..4 bytes earlier
            for back in (3, 2, 4):
                insns = list(md.disasm(data[i-back:i+5], ib + base + i - back))
                if insns and insns[0].size == back + 4 and "rip" in insns[0].op_str:
                    rip_hits.append((hex(base + i - back), f"{insns[0].mnemonic} {insns[0].op_str}"))
                    break
    if rip_hits:
        print(f"  RIP-rel ref in {sname}: {rip_hits[:20]} (total {len(rip_hits)})")
