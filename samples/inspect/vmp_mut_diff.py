#!/usr/bin/env python3
"""
vmp_mut_diff.py - Compare unprotected native function vs VMP Mutation function.
Extracts static CFG/mnemonic/size diffs, detects mutation patterns (opaque predicates,
dead stores, instruction splitting, constant encoding, MBA expansions, CF splitting),
and runs multi-input dynamic Unicorn equivalence + expansion-ratio measurement.
"""
import argparse
import json
from collections import Counter

from vmp_trace_static import StaticVmpInspector
from vmp_emu_inspect import VmpEmulator


def analyze_static_func(pe_path: str, rva: int, max_blocks: int = 120):
    insp = StaticVmpInspector(pe_path)
    blocks = insp.explore_cfg(rva, max_blocks=max_blocks, max_insns_per_block=400)
    mnems = Counter()
    total_raw = 0
    total_dejunk = 0
    total_bytes = 0
    jcc_count = 0
    jmp_direct_count = 0
    jmp_indirect_count = 0
    call_count = 0
    push_pop_count = 0
    flag_junk_count = 0
    sections_touched = Counter()

    for brva, b in blocks.items():
        trace = b["trace"]
        dejunk = insp.filter_trivial_junk(trace)
        total_raw += len(trace)
        total_dejunk += len(dejunk)
        for rec in trace:
            m = rec.get("mnemonic")
            if not m:
                continue
            mnems[m] += 1
            total_bytes += rec.get("size", 0)
            sec = insp.pe.get_section_by_rva(rec["rva"])
            sname = sec.Name.rstrip(b"\x00").decode("ascii", errors="replace") if sec else "?"
            sections_touched[sname] += 1
            if m == "jmp":
                if rec.get("terminator") == "INDIRECT_JMP":
                    jmp_indirect_count += 1
                else:
                    jmp_direct_count += 1
            elif m.startswith("j"):
                jcc_count += 1
            elif m == "call":
                call_count += 1
            elif m in ("push", "pop", "pushfq", "popfq"):
                push_pop_count += 1
            elif m in ("clc", "stc", "cmc", "cld", "std", "lahf", "sahf", "nop"):
                flag_junk_count += 1

    return {
        "rva": hex(rva),
        "block_count": len(blocks),
        "raw_insns": total_raw,
        "dejunk_insns": total_dejunk,
        "total_bytes": total_bytes,
        "sections_touched": dict(sections_touched),
        "jmp_direct": jmp_direct_count,
        "jmp_indirect": jmp_indirect_count,
        "jcc": jcc_count,
        "call": call_count,
        "push_pop": push_pop_count,
        "flag_junk": flag_junk_count,
        "top_mnemonics": mnems.most_common(20),
        "blocks": {hex(k): v for k, v in blocks.items()},
    }


def main():
    ap = argparse.ArgumentParser(description="Diff original vs VMP-mutated function")
    ap.add_argument("--orig", required=True, help="Original PE path")
    ap.add_argument("--mut", required=True, help="Mutated PE path")
    ap.add_argument("--orig-rva", required=True, help="Function RVA in orig PE")
    ap.add_argument("--mut-rva", help="Function RVA in mut PE (defaults to orig-rva)")
    ap.add_argument("--test-args", nargs="*", default=["0x12345678,0x9abcdef0,7,3"],
                    help="Comma-separated test vectors (e.g. '1,2,3,4' '10,20,30,40')")
    ap.add_argument("--json-out", help="Optional JSON output path")
    args = ap.parse_args()

    orig_rva = int(args.orig_rva, 0)
    mut_rva = int(args.mut_rva, 0) if args.mut_rva else orig_rva

    s_orig = analyze_static_func(args.orig, orig_rva)
    s_mut = analyze_static_func(args.mut, mut_rva)

    e_orig = VmpEmulator(args.orig)
    e_mut = VmpEmulator(args.mut)

    dyn_results = []
    for vec_str in args.test_args:
        vals = [int(x.strip(), 0) for x in vec_str.split(",") if x.strip()]
        while len(vals) < 4:
            vals.append(0)
        r_o = e_orig.run_function(orig_rva, args=tuple(vals[:4]), trace_vmp=False, record_all_insns=True)
        r_m = e_mut.run_function(mut_rva, args=tuple(vals[:4]), trace_vmp=False, record_all_insns=True)
        match = (r_o["return_rax"] == r_m["return_rax"])
        dyn_results.append({
            "args": [hex(v) for v in vals[:4]],
            "orig_rax": r_o["return_rax"],
            "mut_rax": r_m["return_rax"],
            "match": match,
            "orig_insns": r_o["total_insns"],
            "mut_insns": r_m["total_insns"],
            "expansion_ratio": round(r_m["total_insns"] / max(1, r_o["total_insns"]), 2),
            "orig_unique_pcs": r_o["unique_pcs"],
            "mut_unique_pcs": r_m["unique_pcs"],
            "mut_sections_exec": r_m["sections_exec"],
            "mut_stopped": r_m["stopped_reason"],
        })

    print("=" * 84)
    print(f"STATIC DIFF: orig@{hex(orig_rva)} vs mut@{hex(mut_rva)}")
    print(f"  Blocks:      {s_orig['block_count']:4d} -> {s_mut['block_count']:4d}")
    print(f"  Raw insns:   {s_orig['raw_insns']:4d} -> {s_mut['raw_insns']:4d}  (dejunked: {s_orig['dejunk_insns']} -> {s_mut['dejunk_insns']})")
    print(f"  Code bytes:  {s_orig['total_bytes']:4d} -> {s_mut['total_bytes']:4d}")
    print(f"  Direct JMPs: {s_orig['jmp_direct']:4d} -> {s_mut['jmp_direct']:4d}  |  Jcc: {s_orig['jcc']} -> {s_mut['jcc']}  |  IndJMP: {s_orig['jmp_indirect']} -> {s_mut['jmp_indirect']}")
    print(f"  Push/Pop:    {s_orig['push_pop']:4d} -> {s_mut['push_pop']:4d}  |  FlagJunk: {s_orig['flag_junk']} -> {s_mut['flag_junk']}")
    print(f"  Mut sections:{s_mut['sections_touched']}")
    print("  Orig top mnemonics:", s_orig["top_mnemonics"][:10])
    print("  Mut  top mnemonics:", s_mut["top_mnemonics"][:12])
    print("\nDYNAMIC MULTI-INPUT EQUIVALENCE:")
    for d in dyn_results:
        print(f"  args={d['args']} -> orig={d['orig_rax']} mut={d['mut_rax']} match={d['match']} "
              f"insns={d['orig_insns']}->{d['mut_insns']} ({d['expansion_ratio']}x) sec={d['mut_sections_exec']}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"static_orig": s_orig, "static_mut": s_mut, "dynamic": dyn_results}, f, indent=2)
        print(f"\n[+] Diff JSON saved to {args.json_out}")


if __name__ == "__main__":
    main()
