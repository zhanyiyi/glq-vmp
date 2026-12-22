#!/usr/bin/env python3
"""
vmp_emu_inspect.py - Unicorn x86-64 PE64 function & VMP VM_ENTRY/handler concrete tracer.

Maps a self-compiled PE64 binary into Unicorn, executes a target function RVA with given
arguments, and records:
  - Total executed instructions, unique PCs, return value (RAX)
  - All memory reads/writes tagged by region (VMP_SECTION, STACK, DATA, TEXT)
  - Handler transition boundaries (indirect `jmp r64`/`jmp [mem]` and `ret` into .vmp*)
  - Per-step register snapshots (before/after each handler) and bytecode/stack/context accesses
  - Deduplicated instruction slices for every unique VM handler RVA encountered
"""
import argparse
import json
import struct
from collections import defaultdict

import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM
from unicorn import (
    Uc,
    UC_ARCH_X86,
    UC_MODE_64,
    UC_HOOK_CODE,
    UC_HOOK_MEM_READ,
    UC_HOOK_MEM_WRITE,
    UC_HOOK_MEM_UNMAPPED,
    UC_PROT_ALL,
)
from unicorn.x86_const import (
    UC_X86_REG_RAX, UC_X86_REG_RBX, UC_X86_REG_RCX, UC_X86_REG_RDX,
    UC_X86_REG_RSI, UC_X86_REG_RDI, UC_X86_REG_RBP, UC_X86_REG_RSP,
    UC_X86_REG_R8, UC_X86_REG_R9, UC_X86_REG_R10, UC_X86_REG_R11,
    UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15,
    UC_X86_REG_RIP, UC_X86_REG_EFLAGS, UC_X86_REG_GS_BASE,
)

GPRS = [
    ("rax", UC_X86_REG_RAX), ("rbx", UC_X86_REG_RBX),
    ("rcx", UC_X86_REG_RCX), ("rdx", UC_X86_REG_RDX),
    ("rsi", UC_X86_REG_RSI), ("rdi", UC_X86_REG_RDI),
    ("rbp", UC_X86_REG_RBP), ("rsp", UC_X86_REG_RSP),
    ("r8", UC_X86_REG_R8),   ("r9", UC_X86_REG_R9),
    ("r10", UC_X86_REG_R10), ("r11", UC_X86_REG_R11),
    ("r12", UC_X86_REG_R12), ("r13", UC_X86_REG_R13),
    ("r14", UC_X86_REG_R14), ("r15", UC_X86_REG_R15),
    ("rflags", UC_X86_REG_EFLAGS),
]

STACK_BASE = 0x000000007FF00000
STACK_SIZE = 0x00100000  # 1 MiB
INIT_RSP   = 0x000000007FFF0000
RET_SENTINEL = 0x00000000DEAD0000
TEB_BASE   = 0x000000007FE00000
SCRATCH_BASE = 0x0000000060000000


def align_up(v: int, a: int = 0x1000) -> int:
    return (v + a - 1) & ~(a - 1)


def align_down(v: int, a: int = 0x1000) -> int:
    return v & ~(a - 1)


class VmpEmulator:
    def __init__(self, pe_path: str):
        self.pe_path = pe_path
        self.pe = pefile.PE(pe_path, fast_load=False)
        self.image_base = self.pe.OPTIONAL_HEADER.ImageBase
        self.image_size = align_up(self.pe.OPTIONAL_HEADER.SizeOfImage, 0x1000)
        self.md = Cs(CS_ARCH_X86, CS_MODE_64)
        self.md.detail = True

        self.sections = []
        self.vmp_ranges = []
        for s in self.pe.sections:
            name = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
            start = self.image_base + s.VirtualAddress
            end = start + max(s.Misc_VirtualSize, s.SizeOfRawData)
            self.sections.append((name, start, end, s.Characteristics))
            if name.startswith(".vmp"):
                self.vmp_ranges.append((name, start, end))

        self.mu = Uc(UC_ARCH_X86, UC_MODE_64)
        self._map_pe()

    def _map_pe(self):
        # Map full image region
        self.mu.mem_map(self.image_base, self.image_size, UC_PROT_ALL)
        # Write headers
        hdr_size = self.pe.OPTIONAL_HEADER.SizeOfHeaders
        with open(self.pe_path, "rb") as f:
            raw_file = f.read()
        self.mu.mem_write(self.image_base, raw_file[:hdr_size])
        # Write each section
        for s in self.pe.sections:
            sec_data = s.get_data()
            if sec_data:
                self.mu.mem_write(self.image_base + s.VirtualAddress, sec_data)

        # Map stack, return sentinel, TEB, and optional scratch buffer
        self.mu.mem_map(STACK_BASE, STACK_SIZE, UC_PROT_ALL)
        self.mu.mem_map(RET_SENTINEL, 0x1000, UC_PROT_ALL)
        self.mu.mem_write(RET_SENTINEL, b"\x90\xcc")
        self.mu.mem_map(TEB_BASE, 0x4000, UC_PROT_ALL)
        self.mu.mem_map(SCRATCH_BASE, 0x10000, UC_PROT_ALL)

        # Populate minimal Windows x64 TEB fields at GS:[...]
        # gs:[0x08] = StackBase, gs:[0x10] = StackLimit, gs:[0x30] = Self (TEB), gs:[0x60] = PEB
        self.mu.mem_write(TEB_BASE + 0x08, struct.pack("<Q", STACK_BASE + STACK_SIZE))
        self.mu.mem_write(TEB_BASE + 0x10, struct.pack("<Q", STACK_BASE))
        self.mu.mem_write(TEB_BASE + 0x30, struct.pack("<Q", TEB_BASE))
        self.mu.mem_write(TEB_BASE + 0x60, struct.pack("<Q", TEB_BASE + 0x1000))
        # PEB + 0x10 = ImageBaseAddress
        self.mu.mem_write(TEB_BASE + 0x1010, struct.pack("<Q", self.image_base))
        self.mu.reg_write(UC_X86_REG_GS_BASE, TEB_BASE)

    def in_vmp(self, addr: int) -> bool:
        for _, s, e in self.vmp_ranges:
            if s <= addr < e:
                return True
        return False

    def classify_addr(self, addr: int) -> str:
        if STACK_BASE <= addr < STACK_BASE + STACK_SIZE:
            return "STACK"
        if SCRATCH_BASE <= addr < SCRATCH_BASE + 0x10000:
            return "SCRATCH"
        if TEB_BASE <= addr < TEB_BASE + 0x4000:
            return "TEB"
        for name, s, e, _ in self.sections:
            if s <= addr < e:
                return name
        return "OTHER"

    def snapshot_regs(self):
        return {name: self.mu.reg_read(reg) for name, reg in GPRS}

    def run_function(self, func_rva: int, args=(0, 0, 0, 0), max_insns=200000,
                     trace_vmp=True, record_all_insns=False, scratch_init=None):
        """
        Execute function at `func_rva` with Windows x64 ABI (rcx, rdx, r8, r9).
        If scratch_init is bytes, write to SCRATCH_BASE.
        """
        if scratch_init:
            self.mu.mem_write(SCRATCH_BASE, scratch_init)

        # Reset stack and registers cleanly
        self.mu.reg_write(UC_X86_REG_RSP, INIT_RSP)
        self.mu.reg_write(UC_X86_REG_RBP, INIT_RSP + 0x200)
        self.mu.reg_write(UC_X86_REG_RAX, 0)
        self.mu.reg_write(UC_X86_REG_RBX, 0x1111111111111111)
        self.mu.reg_write(UC_X86_REG_RSI, 0x2222222222222222)
        self.mu.reg_write(UC_X86_REG_RDI, 0x3333333333333333)
        self.mu.reg_write(UC_X86_REG_R12, 0x4444444444444444)
        self.mu.reg_write(UC_X86_REG_R13, 0x5555555555555555)
        self.mu.reg_write(UC_X86_REG_R14, 0x6666666666666666)
        self.mu.reg_write(UC_X86_REG_R15, 0x7777777777777777)
        self.mu.reg_write(UC_X86_REG_RCX, args[0] if len(args) > 0 else 0)
        self.mu.reg_write(UC_X86_REG_RDX, args[1] if len(args) > 1 else 0)
        self.mu.reg_write(UC_X86_REG_R8,  args[2] if len(args) > 2 else 0)
        self.mu.reg_write(UC_X86_REG_R9,  args[3] if len(args) > 3 else 0)
        self.mu.reg_write(UC_X86_REG_EFLAGS, 0x202)
        # Push return sentinel on stack
        self.mu.mem_write(INIT_RSP, struct.pack("<Q", RET_SENTINEL))

        state = {
            "insn_count": 0,
            "unique_pcs": set(),
            "sections_exec": defaultdict(int),
            "all_insns": [],
            "handler_steps": [],
            "unique_handlers": {},  # handler_rva -> list of executed insns (first occurrence)
            "cur_step": None,
            "pending_dispatch": False,
            "pending_end_info": None,
            "stopped_reason": "COMPLETED",
            "unmapped_error": None,
        }

        def start_new_step(entry_va, kind="HANDLER"):
            step = {
                "step_idx": len(state["handler_steps"]),
                "kind": kind,
                "entry_rva": entry_va - self.image_base,
                "regs_before": self.snapshot_regs(),
                "insns": [],
                "mem_reads": [],
                "mem_writes": [],
            }
            state["cur_step"] = step
            return step

        def finish_cur_step(end_info, next_va):
            step = state["cur_step"]
            if step is None:
                return
            step["regs_after"] = self.snapshot_regs()
            step["end_rva"] = end_info["rva"]
            step["end_insn"] = end_info["text"]
            step["next_rva"] = next_va - self.image_base
            step["insn_count"] = len(step["insns"])

            hrva = step["entry_rva"]
            if hrva not in state["unique_handlers"]:
                state["unique_handlers"][hrva] = {
                    "kind": step["kind"],
                    "entry_rva": hex(hrva),
                    "end_rva": hex(step["end_rva"]),
                    "end_insn": step["end_insn"],
                    "insn_count": step["insn_count"],
                    "insns": list(step["insns"]),
                    "sample_mem_reads": step["mem_reads"][:20],
                    "sample_mem_writes": step["mem_writes"][:20],
                }
            # Compact the per-step record (omit raw insns to keep JSON reasonable)
            compact = {
                "step_idx": step["step_idx"],
                "kind": step["kind"],
                "entry_rva": hex(step["entry_rva"]),
                "end_rva": hex(step["end_rva"]),
                "end_insn": step["end_insn"],
                "next_rva": hex(step["next_rva"]),
                "insn_count": step["insn_count"],
                "regs_before": {k: hex(v) for k, v in step["regs_before"].items()},
                "regs_after": {k: hex(v) for k, v in step["regs_after"].items()},
                "mem_reads": step["mem_reads"],
                "mem_writes": step["mem_writes"],
            }
            state["handler_steps"].append(compact)
            state["cur_step"] = None

        def hook_mem_read(uc, access, address, size, value, user_data):
            if trace_vmp and state["cur_step"] is not None:
                try:
                    raw = uc.mem_read(address, size)
                    val = int.from_bytes(raw, "little")
                except Exception:
                    val = value
                reg = self.classify_addr(address)
                entry = {
                    "addr": hex(address),
                    "rva": hex(address - self.image_base) if self.image_base <= address < self.image_base + self.image_size else None,
                    "region": reg,
                    "size": size,
                    "val": hex(val),
                    "pc_rva": hex(uc.reg_read(UC_X86_REG_RIP) - self.image_base),
                }
                state["cur_step"]["mem_reads"].append(entry)

        def hook_mem_write(uc, access, address, size, value, user_data):
            if trace_vmp and state["cur_step"] is not None:
                reg = self.classify_addr(address)
                entry = {
                    "addr": hex(address),
                    "rva": hex(address - self.image_base) if self.image_base <= address < self.image_base + self.image_size else None,
                    "region": reg,
                    "size": size,
                    "val": hex(value & ((1 << (size * 8)) - 1)),
                    "pc_rva": hex(uc.reg_read(UC_X86_REG_RIP) - self.image_base),
                }
                state["cur_step"]["mem_writes"].append(entry)

        def hook_unmapped(uc, access, address, size, value, user_data):
            state["stopped_reason"] = "UNMAPPED_MEM"
            state["unmapped_error"] = {
                "access": access,
                "address": hex(address),
                "size": size,
                "rip": hex(uc.reg_read(UC_X86_REG_RIP)),
                "rip_rva": hex(uc.reg_read(UC_X86_REG_RIP) - self.image_base),
            }
            return False

        def hook_code(uc, address, size, user_data):
            if address == RET_SENTINEL:
                if trace_vmp and state["cur_step"] is not None:
                    finish_cur_step(
                        state["pending_end_info"] or {"rva": address - self.image_base, "text": "RETURN_SENTINEL"},
                        address,
                    )
                uc.emu_stop()
                return

            if state["insn_count"] >= max_insns:
                state["stopped_reason"] = "MAX_INSNS"
                uc.emu_stop()
                return

            # If previous instruction was a VMP indirect dispatch, close previous step and open new step
            if trace_vmp and state["pending_dispatch"]:
                finish_cur_step(state["pending_end_info"], address)
                state["pending_dispatch"] = False
                state["pending_end_info"] = None
                if self.in_vmp(address):
                    start_new_step(address, kind="HANDLER")
                else:
                    start_new_step(address, kind="NATIVE_AFTER_VMP")

            if trace_vmp and state["cur_step"] is None:
                kind = "VM_ENTRY" if self.in_vmp(address) else "ENTRY_STUB"
                start_new_step(address, kind=kind)

            state["insn_count"] += 1
            state["unique_pcs"].add(address)
            sec_name = self.classify_addr(address)
            state["sections_exec"][sec_name] += 1

            raw = bytes(uc.mem_read(address, size))
            insns = list(self.md.disasm(raw, address))
            if insns:
                ins = insns[0]
                m = ins.mnemonic
                op = ins.op_str
                text = f"{m} {op}".strip()
                is_indirect_jmp = (m == "jmp" and not (len(ins.operands) == 1 and ins.operands[0].type == X86_OP_IMM))
                is_ret = m in ("ret", "retn")
            else:
                m, op, text = "??", "", raw.hex()
                is_indirect_jmp = False
                is_ret = False

            rec = {
                "rva": hex(address - self.image_base),
                "bytes": raw.hex(),
                "text": text,
            }
            if record_all_insns:
                state["all_insns"].append(rec)

            if trace_vmp and state["cur_step"] is not None:
                # Transition ENTRY_STUB -> VM_ENTRY when first entering .vmp*
                if state["cur_step"]["kind"] == "ENTRY_STUB" and self.in_vmp(address):
                    finish_cur_step({"rva": address - self.image_base, "text": "ENTER_VMP"}, address)
                    start_new_step(address, kind="VM_ENTRY")
                state["cur_step"]["insns"].append(rec)

                # Detect VMP handler dispatch boundary:
                # 1) Indirect jump inside .vmp* (`jmp r64`, `jmp [mem]`)
                # 2) `ret` inside .vmp* (VMP threaded dispatch via `push target; ret` or `VM_EXIT` via `ret`)
                if self.in_vmp(address) and (is_indirect_jmp or is_ret):
                    state["pending_dispatch"] = True
                    state["pending_end_info"] = {"rva": address - self.image_base, "text": text}

        h_code = self.mu.hook_add(UC_HOOK_CODE, hook_code)
        h_mr = self.mu.hook_add(UC_HOOK_MEM_READ, hook_mem_read)
        h_mw = self.mu.hook_add(UC_HOOK_MEM_WRITE, hook_mem_write)
        h_unm = self.mu.hook_add(UC_HOOK_MEM_UNMAPPED, hook_unmapped)

        try:
            self.mu.emu_start(self.image_base + func_rva, RET_SENTINEL)
        except Exception as e:
            if state["stopped_reason"] == "COMPLETED":
                state["stopped_reason"] = f"EXCEPTION: {e}"
        finally:
            self.mu.hook_del(h_code)
            self.mu.hook_del(h_mr)
            self.mu.hook_del(h_mw)
            self.mu.hook_del(h_unm)

        if trace_vmp and state["cur_step"] is not None:
            finish_cur_step({"rva": self.mu.reg_read(UC_X86_REG_RIP) - self.image_base, "text": "END"}, self.mu.reg_read(UC_X86_REG_RIP))

        ret_rax = self.mu.reg_read(UC_X86_REG_RAX)
        return {
            "func_rva": hex(func_rva),
            "args": [hex(a) for a in args],
            "return_rax": hex(ret_rax),
            "return_rax_u32": hex(ret_rax & 0xFFFFFFFF),
            "stopped_reason": state["stopped_reason"],
            "unmapped_error": state["unmapped_error"],
            "total_insns": state["insn_count"],
            "unique_pcs": len(state["unique_pcs"]),
            "sections_exec": dict(state["sections_exec"]),
            "handler_step_count": len(state["handler_steps"]),
            "unique_handler_count": len(state["unique_handlers"]),
            "handler_steps": state["handler_steps"],
            "unique_handlers": {hex(k): v for k, v in state["unique_handlers"].items()},
            "all_insns": state["all_insns"] if record_all_insns else None,
        }


def parse_int(s: str) -> int:
    return int(s, 0)


def main():
    ap = argparse.ArgumentParser(description="Unicorn PE64 & VMP handler tracer")
    ap.add_argument("pe", help="Path to PE64 binary")
    ap.add_argument("--rva", required=True, help="Target function RVA (hex)")
    ap.add_argument("--args", nargs="*", default=[], help="Up to 4 integer args (rcx rdx r8 r9)")
    ap.add_argument("--max-insns", type=int, default=200000)
    ap.add_argument("--record-all", action="store_true", help="Record every executed instruction")
    ap.add_argument("--json-out", help="Write full trace JSON to path")
    ap.add_argument("--print-steps", type=int, default=30, help="Number of handler steps to summarize")
    args = ap.parse_args()

    arg_vals = [parse_int(a) for a in args.args]
    while len(arg_vals) < 4:
        arg_vals.append(0)

    emu = VmpEmulator(args.pe)
    res = emu.run_function(
        parse_int(args.rva),
        args=tuple(arg_vals[:4]),
        max_insns=args.max_insns,
        trace_vmp=True,
        record_all_insns=args.record_all,
    )

    print(f"=== EMU TRACE {args.pe} @ {res['func_rva']} args={res['args']} ===")
    print(f"Stopped: {res['stopped_reason']}  |  RAX={res['return_rax']} (u32={res['return_rax_u32']})")
    print(f"Total insns: {res['total_insns']}  |  Unique PCs: {res['unique_pcs']}  |  Sections: {res['sections_exec']}")
    print(f"Handler steps: {res['handler_step_count']}  |  Unique handlers: {res['unique_handler_count']}")
    if res["unmapped_error"]:
        print("UNMAPPED:", res["unmapped_error"])

    print(f"\nFirst {min(args.print_steps, len(res['handler_steps']))} steps:")
    for st in res["handler_steps"][:args.print_steps]:
        vmp_reads = [m for m in st["mem_reads"] if m["region"].startswith(".vmp")]
        stk_reads = [m for m in st["mem_reads"] if m["region"] == "STACK"]
        stk_writes = [m for m in st["mem_writes"] if m["region"] == "STACK"]
        # Find registers that changed
        changed = [
            k for k in ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
            if st["regs_before"][k] != st["regs_after"][k]
        ]
        vmp_r_str = ",".join(f"{m['rva']}[{m['size']}B]={m['val']}" for m in vmp_reads[:3])
        print(
            f"  [{st['step_idx']:3d}] {st['kind']:10s} {st['entry_rva']} -> {st['next_rva']} "
            f"({st['insn_count']:3d} insns, end='{st['end_insn']}') "
            f"vmp_r=[{vmp_r_str}] stk_r={len(stk_reads)} stk_w={len(stk_writes)} chg={changed}"
        )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\n[+] Trace JSON written to {args.json_out}")


if __name__ == "__main__":
    main()
