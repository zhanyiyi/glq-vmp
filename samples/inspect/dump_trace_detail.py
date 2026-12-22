#!/usr/bin/env python3
"""dump_trace_detail.py - Inspect VM_ENTRY, handlers, and fault steps from emu trace JSON."""
import json
import sys

path = sys.argv[1]
d = json.load(open(path, "r", encoding="utf-8"))

keys = list(d["unique_handlers"].keys())
print(f"File: {path} | stopped={d['stopped_reason']} | RAX={d['return_rax']} | steps={d['handler_step_count']} | unique_handlers={d['unique_handler_count']}")
if d.get("unmapped_error"):
    print("UNMAPPED:", d["unmapped_error"])

# Print first 5 unique handlers
for k in keys[:6]:
    h = d["unique_handlers"][k]
    print(f"\n=== {h['kind']} {k} ({h['insn_count']} insns, end='{h['end_insn']}') ===")
    for ins in h["insns"]:
        print(f"  {ins['rva']:>8s}: {ins['bytes']:22s} {ins['text']}")

print("\n=== LAST 3 STEPS ===")
for st in d["handler_steps"][-3:]:
    print(f"\nSTEP {st['step_idx']}: {st['kind']} {st['entry_rva']} -> {st['next_rva']} ({st['insn_count']} insns, end='{st['end_insn']}')")
    print("  regs_before:", {k: st["regs_before"][k] for k in ("rax","rbx","rcx","rdx","rsi","rdi","rbp","rsp","r8","r9","r10","r11","r12","r13","r14","r15")})
    print("  regs_after :", {k: st["regs_after"][k] for k in ("rax","rbx","rcx","rdx","rsi","rdi","rbp","rsp","r8","r9","r10","r11","r12","r13","r14","r15")})
    print("  mem_reads  :", st["mem_reads"])
    print("  mem_writes :", st["mem_writes"])
    if st["entry_rva"] in d["unique_handlers"]:
        print("  insns:")
        for ins in d["unique_handlers"][st["entry_rva"]]["insns"]:
            print(f"    {ins['rva']:>8s}: {ins['bytes']:22s} {ins['text']}")
