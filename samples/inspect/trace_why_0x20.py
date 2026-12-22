#!/usr/bin/env python3
"""trace_why_0x20.py - Inspect steps 0..149 of emu_virt_arith.json to understand
what executes inside fn_arith_mba and where 0x30ec0 and 0x20 come from."""
import json
from vmp_handler_sym import analyze_handler

d = json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\emu_virt_arith.json", "r", encoding="utf-8"))

# First symbolically summarize ALL 44 unique handlers!
print(f"=== SYMBOLIC SUMMARY OF ALL {len(d['unique_handlers'])} UNIQUE HANDLERS ===")
h_summary = {}
for hrva, h in d["unique_handlers"].items():
    if h["kind"] in ("ENTRY_STUB", "VM_ENTRY"):
        continue
    sym = analyze_handler(h["insns"])
    h_summary[hrva] = sym
    loads = [(m["sym"], m["size"], m["addr"]) for m in sym["mem_loads"]]
    stores = [(m["size"], m["addr"], m["val"]) for m in sym["mem_stores"]]
    # Compact print
    rsi_e = sym["changed_regs"].get("rsi", "rsi")
    rbp_e = sym["changed_regs"].get("rbp", "rbp")
    rsp_e = sym["changed_regs"].get("rsp", "rsp")
    print(f"{hrva} ({h['insn_count']:2d}i): rsi'={rsi_e} | rbp'={rbp_e} | rsp'={rsp_e}")
    for l in loads:
        if "r11" not in l[2] and l[2] != "rsi":
            print(f"    LOAD  {l[0]}({l[1]}B) = *({l[2]})")
    for s in stores:
        if not s[1].startswith("rsp + 18446744073709551608") and "4294967295" not in s[1] and "rsp - 8" not in s[1]:
            print(f"    STORE *({s[1]})[{s[0]}B] = {s[2]}")
    if sym["unsupported"]:
        print(f"    UNSUP: {sym['unsupported']}")

print("\n=== FULL STEP LOG 0..149 ===")
for st in d["handler_steps"]:
    vr = [f"{m['rva']}[{m['size']}B]={m['val']}" for m in st["mem_reads"] if m["region"].startswith(".vmp") and not m["rva"].startswith("0x4b")]
    oth_r = [f"{m['region']}:{m['addr']}[{m['size']}B]={m['val']}" for m in st["mem_reads"] if m["region"] not in ("STACK", ".vmp0", ".vmp1", ".vmp2")]
    oth_w = [f"{m['region']}:{m['addr']}[{m['size']}B]={m['val']}" for m in st["mem_writes"] if m["region"] not in ("STACK", ".vmp0", ".vmp1", ".vmp2")]
    # Check vmp1 accesses too!
    vmp1_rw = [f"{m['region']}:{m['rva']}[{m['size']}B]={m['val']}" for m in st["mem_reads"] + st["mem_writes"] if m["region"] in (".vmp1", ".vmp2", ".rdata", ".data", ".text")]
    stk_vals = []
    for m in st["mem_writes"]:
        if m["region"] == "STACK" and m["pc_rva"] not in ("0x4ccfd",):
            off_rsp = int(m["addr"], 16) - int(st["regs_before"]["rsp"], 16)
            off_rbp = int(m["addr"], 16) - int(st["regs_before"]["rbp"], 16)
            if 0 <= off_rsp < 0x120:
                stk_vals.append(f"vCtx[{hex(off_rsp)}]={m['val']}")
            else:
                stk_vals.append(f"vStk[{off_rbp:+d}]={m['val']}")
    print(f"[{st['step_idx']:3d}] {st['entry_rva']} ({st['insn_count']:2d}i) bc={vr} w={stk_vals} ext={oth_r+oth_w+vmp1_rw}")
