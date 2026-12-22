#!/usr/bin/env python3
"""
vmp_trace_static.py - Static VMP disassembler, jump-chain follower, indirect-jump scanner,
and lightweight dead-code/junk filter for x86-64 VMP-protected PE binaries.
"""
import argparse
import json
import re
from collections import defaultdict

import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG


class StaticVmpInspector:
    def __init__(self, pe_path: str):
        self.pe = pefile.PE(pe_path, fast_load=False)
        self.image_base = self.pe.OPTIONAL_HEADER.ImageBase
        self.md = Cs(CS_ARCH_X86, CS_MODE_64)
        self.md.detail = True

    def va_to_rva(self, va: int) -> int:
        return va - self.image_base

    def read_va(self, va: int, size: int) -> bytes:
        rva = va - self.image_base
        if rva < 0:
            return b""
        try:
            return self.pe.get_data(rva, size)
        except Exception:
            return b""

    def disasm_one(self, va: int):
        buf = self.read_va(va, 15)
        if not buf:
            return None
        for insn in self.md.disasm(buf, va):
            return insn
        return None

    def trace_linear_block(self, start_rva: int, max_insns: int = 300, follow_calls: bool = False):
        """
        Follow a VMP de-chained basic block (collapsing direct `jmp rel32` chains and
        optionally single `call` into VM_ENTRY) until an indirect jump, `ret`,
        conditional branch (unless opaque-ignored), or max_insns.
        """
        va = self.image_base + start_rva
        visited = set()
        trace = []
        branches = []

        for _ in range(max_insns):
            if va in visited:
                trace.append({"va": va, "rva": va - self.image_base, "note": "LOOP_REVISIT"})
                break
            visited.add(va)
            insn = self.disasm_one(va)
            if insn is None:
                trace.append({"va": va, "rva": va - self.image_base, "note": "DECODE_FAIL"})
                break

            rec = {
                "va": insn.address,
                "rva": insn.address - self.image_base,
                "size": insn.size,
                "bytes": insn.bytes.hex(),
                "mnemonic": insn.mnemonic,
                "op_str": insn.op_str,
            }
            trace.append(rec)

            m = insn.mnemonic
            # Unconditional direct jmp -> follow seamlessly
            if m == "jmp":
                if len(insn.operands) == 1 and insn.operands[0].type == X86_OP_IMM:
                    va = insn.operands[0].imm
                    continue
                else:
                    rec["terminator"] = "INDIRECT_JMP"
                    break

            # Direct call: VMP uses `push imm; call vm_entry` or `call rel32` as obfuscated jump
            if m == "call":
                if follow_calls and len(insn.operands) == 1 and insn.operands[0].type == X86_OP_IMM:
                    va = insn.operands[0].imm
                    rec["note"] = "FOLLOWED_CALL"
                    continue
                elif len(insn.operands) == 1 and insn.operands[0].type == X86_OP_IMM:
                    # Check if call target is right after or in .vmp*
                    tgt = insn.operands[0].imm
                    sec = self.pe.get_section_by_rva(tgt - self.image_base)
                    sname = sec.Name.rstrip(b"\x00").decode("ascii", errors="replace") if sec else ""
                    rec["call_target_rva"] = hex(tgt - self.image_base)
                    rec["call_target_sec"] = sname
                    va = insn.address + insn.size
                    continue

            if m in ("ret", "retn", "iretq", "ud2", "int3"):
                rec["terminator"] = m.upper()
                break

            # Conditional jump: record both targets, stop linear trace unless target == fallthrough
            if m.startswith("j") and m != "jmp":
                if len(insn.operands) == 1 and insn.operands[0].type == X86_OP_IMM:
                    tgt = insn.operands[0].imm
                    ft = insn.address + insn.size
                    if tgt == ft:
                        # Trivial jump-to-next junk
                        va = ft
                        rec["note"] = "JCC_TO_NEXT"
                        continue
                    branches.append({
                        "at_rva": hex(insn.address - self.image_base),
                        "mnemonic": m,
                        "taken_rva": hex(tgt - self.image_base),
                        "fallthrough_rva": hex(ft - self.image_base),
                    })
                    rec["terminator"] = f"JCC({m} -> {hex(tgt - self.image_base)} / ft {hex(ft - self.image_base)})"
                    break

            va = insn.address + insn.size

        return trace, branches

    def explore_cfg(self, start_rva: int, max_blocks: int = 80, max_insns_per_block: int = 200):
        """Explore reachable CFG blocks from start_rva (for mutated functions or handler subgraphs)."""
        worklist = [start_rva]
        blocks = {}
        while worklist and len(blocks) < max_blocks:
            brva = worklist.pop(0)
            if brva in blocks:
                continue
            trace, branches = self.trace_linear_block(brva, max_insns=max_insns_per_block, follow_calls=False)
            blocks[brva] = {
                "start_rva": hex(brva),
                "insn_count": len(trace),
                "trace": trace,
                "branches": branches,
            }
            for b in branches:
                t_rva = int(b["taken_rva"], 16)
                f_rva = int(b["fallthrough_rva"], 16)
                if t_rva not in blocks:
                    worklist.append(t_rva)
                if f_rva not in blocks:
                    worklist.append(f_rva)
        return blocks

    def scan_vmp_dispatch_sites(self):
        """
        Scan executable .vmp* sections for indirect jumps (`jmp r64`, `jmp [mem]`),
        `pushfq` (VM_ENTRY signature), and `popfq` (VM_EXIT signature).
        """
        results = {
            "sections_scanned": [],
            "pushfq_rvas": [],
            "popfq_rvas": [],
            "indirect_jmps": [],
            "ret_sites_count": 0,
        }
        for sec in self.pe.sections:
            name = sec.Name.rstrip(b"\x00").decode("ascii", errors="replace")
            if not (sec.Characteristics & 0x20000000):
                continue
            if not (name.startswith(".vmp") or name not in (".text", "INIT")):
                continue
            raw = sec.get_data()
            base_rva = sec.VirtualAddress
            results["sections_scanned"].append({"name": name, "rva": hex(base_rva), "size": len(raw)})

            # Byte scan for common VMP patterns:
            # 0x9c = pushfq, 0x9d = popfq
            # 0xff 0xe0..0xe7 = jmp rax..rdi; 0x41 0xff 0xe0..0xe7 = jmp r8..r15
            # 0x48 0x87 0x04 0x24 = xchg [rsp], rax (common in VM_ENTRY / dispatcher)
            for i in range(len(raw)):
                b = raw[i]
                if b == 0x9C:
                    results["pushfq_rvas"].append(hex(base_rva + i))
                elif b == 0x9D:
                    results["popfq_rvas"].append(hex(base_rva + i))
                elif b == 0xFF and i + 1 < len(raw) and 0xE0 <= raw[i + 1] <= 0xE7:
                    # Check REX prefix before 0xFF
                    has_rex = (i > 0 and 0x40 <= raw[i - 1] <= 0x4F)
                    start = i - 1 if has_rex else i
                    insn = self.disasm_one(self.image_base + base_rva + start)
                    if insn and insn.mnemonic == "jmp":
                        results["indirect_jmps"].append({
                            "rva": hex(base_rva + start),
                            "text": f"{insn.mnemonic} {insn.op_str}",
                            "bytes": insn.bytes.hex(),
                        })
                elif b == 0xC3:
                    results["ret_sites_count"] += 1
        return results

    @staticmethod
    def filter_trivial_junk(trace):
        """
        Lightweight static filter removing unconditional direct jumps (`jmp rel32`)
        and obvious single-instruction flag-only / nop junk (`clc`, `stc`, `cmc`, `nop`, `fnop`, `xchg r, r`).
        NOTE: Keeps all stateful ALU/mem/stack instructions so nothing semantically significant is hidden.
        """
        out = []
        skip_mnems = {"jmp", "nop", "clc", "stc", "cmc", "cld", "std"}
        for rec in trace:
            m = rec.get("mnemonic", "")
            op = rec.get("op_str", "")
            if m in skip_mnems and not rec.get("terminator"):
                continue
            if m == "xchg":
                parts = [p.strip() for p in op.split(",")]
                if len(parts) == 2 and parts[0] == parts[1]:
                    continue
            if m == "mov":
                parts = [p.strip() for p in op.split(",")]
                if len(parts) == 2 and parts[0] == parts[1]:
                    continue
            if rec.get("note") == "JCC_TO_NEXT":
                continue
            out.append(rec)
        return out


def format_trace(trace, show_bytes=True):
    lines = []
    for rec in trace:
        if "mnemonic" not in rec:
            lines.append(f"  [!] {hex(rec['rva'])}: {rec.get('note', '')}")
            continue
        bstr = f"{rec['bytes']:22s} " if show_bytes else ""
        extra = ""
        if "terminator" in rec:
            extra += f"   ; <-- {rec['terminator']}"
        if "note" in rec:
            extra += f"   ; [{rec['note']}]"
        if "call_target_rva" in rec:
            extra += f"   ; target={rec['call_target_rva']} ({rec['call_target_sec']})"
        lines.append(f"  {hex(rec['rva']):>10s}: {bstr}{rec['mnemonic']:8s} {rec['op_str']}{extra}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Static VMP trace & CFG/dispatch inspector")
    ap.add_argument("pe", help="Path to PE64 binary")
    ap.add_argument("--rva", help="Start RVA in hex (e.g. 0x1560)")
    ap.add_argument("--mode", choices=["linear", "cfg", "scan"], default="linear")
    ap.add_argument("--follow-calls", action="store_true", help="Follow direct call rel32 in linear mode")
    ap.add_argument("--max-insns", type=int, default=250)
    ap.add_argument("--dejunk", action="store_true", help="Filter trivial jmp-chain/flag-only junk")
    ap.add_argument("--json-out", help="Optional JSON output path")
    args = ap.parse_args()

    insp = StaticVmpInspector(args.pe)
    if args.mode == "scan":
        res = insp.scan_vmp_dispatch_sites()
        print(json.dumps({
            "sections_scanned": res["sections_scanned"],
            "pushfq_count": len(res["pushfq_rvas"]),
            "pushfq_sample": res["pushfq_rvas"][:20],
            "popfq_count": len(res["popfq_rvas"]),
            "popfq_sample": res["popfq_rvas"][:20],
            "indirect_jmp_count": len(res["indirect_jmps"]),
            "indirect_jmps_sample": res["indirect_jmps"][:40],
            "ret_sites_count": res["ret_sites_count"],
        }, indent=2))
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
    elif args.mode == "linear":
        rva = int(args.rva, 16)
        trace, branches = insp.trace_linear_block(rva, max_insns=args.max_insns, follow_calls=args.follow_calls)
        shown = insp.filter_trivial_junk(trace) if args.dejunk else trace
        print(f"=== Linear trace from {hex(rva)} ({len(trace)} raw insns, {len(shown)} shown) ===")
        print(format_trace(shown))
        if branches:
            print("Branches:", json.dumps(branches, indent=2))
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({"start_rva": hex(rva), "trace": trace, "dejunked": shown, "branches": branches}, f, indent=2)
    elif args.mode == "cfg":
        rva = int(args.rva, 16)
        blocks = insp.explore_cfg(rva, max_blocks=60, max_insns_per_block=args.max_insns)
        print(f"=== CFG from {hex(rva)}: {len(blocks)} blocks ===")
        for brva, b in blocks.items():
            shown = insp.filter_trivial_junk(b["trace"]) if args.dejunk else b["trace"]
            print(f"\n--- Block {b['start_rva']} ({b['insn_count']} raw / {len(shown)} shown) ---")
            print(format_trace(shown[:60]))
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({hex(k): v for k, v in blocks.items()}, f, indent=2)


if __name__ == "__main__":
    main()
