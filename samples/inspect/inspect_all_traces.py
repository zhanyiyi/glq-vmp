#!/usr/bin/env python3
"""inspect_all_traces.py - Summarize all emu traces and inspect fault root cause + Ultra VM_ENTRY."""
import json
import glob

for path in [
    r"F:\0-工具集\vmp研究\samples\inspect\emu_virt_arith.json",
    r"F:\0-工具集\vmp研究\samples\inspect\emu_virt_loop2.json",
    r"F:\0-工具集\vmp研究\samples\inspect\emu_virt_call.json",
    r"F:\0-工具集\vmp研究\samples\inspect\emu_ultra_arith.json",
]:
    d = json.load(open(path, "r", encoding="utf-8"))
    print("=" * 84)
    print(f"{path.split('\\')[-1]}: stopped={d['stopped_reason']} RAX={d['return_rax']} insns={d['total_insns']} steps={d['handler_step_count']} uniq_h={d['unique_handler_count']}")
    if d.get("unmapped_error"):
        print("  UNMAPPED:", d["unmapped_error"])
    # Check last 6 steps
    print("  Last 6 steps:")
    for st in d["handler_steps"][-6:]:
        vr = [f"{m['rva']}[{m['size']}B]={m['val']}" for m in st["mem_reads"] if m["region"].startswith(".vmp")]
        sr = [f"{m['addr']}[{m['size']}B]={m['val']}" for m in st["mem_reads"] if m["region"] == "STACK"]
        sw = [f"{m['addr']}[{m['size']}B]={m['val']}" for m in st["mem_writes"] if m["region"] == "STACK"]
        other = [f"{m['region']}:{m['addr']}[{m['size']}B]={m['val']}" for m in st["mem_reads"] + st["mem_writes"] if m["region"] not in ("STACK", ".vmp0", ".vmp1", ".vmp2")]
        print(f"    [{st['step_idx']:3d}] {st['kind']:8s} {st['entry_rva']} -> {st['next_rva']} ({st['insn_count']:2d}i) vmp_r={vr[:3]} stk_r={sr[:2]} stk_w={sw[:2]} oth={other}")

print("\n" + "=" * 84)
print("ULTRA VM_ENTRY + first 3 handlers:")
du = json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\emu_ultra_arith.json", "r", encoding="utf-8"))
for k in list(du["unique_handlers"].keys())[:5]:
    h = du["unique_handlers"][k]
    print(f"\n--- {h['kind']} {k} ({h['insn_count']} insns) ---")
    for ins in h["insns"]:
        print(f"  {ins['rva']:>8s}: {ins['bytes']:22s} {ins['text']}")
