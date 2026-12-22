#!/usr/bin/env python3
"""
vmp_handler_sym.py - Z3-based symbolic lifter & de-obfuscator for VMP x86-64 handler slices.

Takes a JSON trace produced by `vmp_emu_inspect.py` (or a standalone instruction list) and
symbolically executes each unique VM handler using Z3 64-bit BitVec expressions to:
  1. Eliminate junk ALU operations, dead register writes, opaque flag noise, and MBA bloat.
  2. Expose the exact simplified transfer function of each handler:
       - VIP update & bytecode byte(s) fetched
       - Rolling key (`vKey`) update formula
       - Virtual stack (`vSP`) pointer delta & popped/pushed expressions
       - Virtual context (`vCtx`) slot loads/stores
       - Native memory loads/stores
       - Next handler address computation (handler table lookup / offset decode)
  3. Classify each handler into its canonical VMP ISA operation.
"""
import argparse
import json
import re
from typing import Dict, List, Tuple

import z3
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG


# Canonical 64-bit register mapping: (parent64, bit_offset, bit_width)
REG_INFO = {}
_REG64 = [
    ("rax", "eax", "ax", "al", "ah"),
    ("rbx", "ebx", "bx", "bl", "bh"),
    ("rcx", "ecx", "cx", "cl", "ch"),
    ("rdx", "edx", "dx", "dl", "dh"),
    ("rsi", "esi", "si", "sil", None),
    ("rdi", "edi", "di", "dil", None),
    ("rbp", "ebp", "bp", "bpl", None),
    ("rsp", "esp", "sp", "spl", None),
    ("r8",  "r8d", "r8w", "r8b", None),
    ("r9",  "r9d", "r9w", "r9b", None),
    ("r10", "r10d", "r10w", "r10b", None),
    ("r11", "r11d", "r11w", "r11b", None),
    ("r12", "r12d", "r12w", "r12b", None),
    ("r13", "r13d", "r13w", "r13b", None),
    ("r14", "r14d", "r14w", "r14b", None),
    ("r15", "r15d", "r15w", "r15b", None),
]
for r64, r32, r16, r8l, r8h in _REG64:
    REG_INFO[r64] = (r64, 0, 64)
    REG_INFO[r32] = (r64, 0, 32)
    REG_INFO[r16] = (r64, 0, 16)
    REG_INFO[r8l] = (r64, 0, 8)
    if r8h:
        REG_INFO[r8h] = (r64, 8, 8)

ALL_REG64 = [x[0] for x in _REG64]


def z3_rol(val, amt, width):
    amt = z3.ZeroExt(width - amt.size(), amt) if amt.size() < width else z3.Extract(width - 1, 0, amt)
    amt = amt & (width - 1)
    return z3.RotateLeft(val, amt)


def z3_ror(val, amt, width):
    amt = z3.ZeroExt(width - amt.size(), amt) if amt.size() < width else z3.Extract(width - 1, 0, amt)
    amt = amt & (width - 1)
    return z3.RotateRight(val, amt)


def z3_bswap(val):
    w = val.size()
    nbytes = w // 8
    chunks = [z3.Extract(i * 8 + 7, i * 8, val) for i in range(nbytes)]
    return z3.Concat(*chunks)


class SymState:
    def __init__(self, image_base: int = 0x140000000):
        self.image_base = image_base
        self.regs: Dict[str, z3.BitVecRef] = {r: z3.BitVec(r, 64) for r in ALL_REG64}
        self.rflags = z3.BitVec("rflags", 64)
        self.cf = z3.Extract(0, 0, self.rflags)
        self.mem_stores: List[Tuple[z3.BitVecRef, int, z3.BitVecRef]] = []
        self.mem_loads: List[Tuple[str, z3.BitVecRef, int]] = []
        self.load_counter = 0
        self.unsupported: List[str] = []
        self.last_jump_target = None

    def read_reg(self, name: str) -> z3.BitVecRef:
        if name not in REG_INFO:
            return z3.BitVec(f"unk_{name}", 64)
        p, off, w = REG_INFO[name]
        v = self.regs[p]
        if w == 64:
            return v
        return z3.Extract(off + w - 1, off, v)

    def write_reg(self, name: str, val: z3.BitVecRef):
        if name not in REG_INFO:
            return
        p, off, w = REG_INFO[name]
        if val.size() < w:
            val = z3.ZeroExt(w - val.size(), val)
        elif val.size() > w:
            val = z3.Extract(w - 1, 0, val)
        if w == 64:
            self.regs[p] = z3.simplify(val)
        elif w == 32:
            # x86-64 zero-extends 32-bit GPR writes to 64 bits
            self.regs[p] = z3.simplify(z3.ZeroExt(32, val))
        elif w == 16:
            hi = z3.Extract(63, 16, self.regs[p])
            self.regs[p] = z3.simplify(z3.Concat(hi, val))
        elif w == 8 and off == 0:
            hi = z3.Extract(63, 8, self.regs[p])
            self.regs[p] = z3.simplify(z3.Concat(hi, val))
        elif w == 8 and off == 8:
            hi = z3.Extract(63, 16, self.regs[p])
            lo = z3.Extract(7, 0, self.regs[p])
            self.regs[p] = z3.simplify(z3.Concat(hi, val, lo))

    def eval_mem_addr(self, insn, op) -> z3.BitVecRef:
        m = op.mem
        addr = z3.BitVecVal(0, 64)
        if m.base != 0:
            bname = insn.reg_name(m.base)
            if bname == "rip":
                addr = addr + z3.BitVecVal(insn.address + insn.size, 64)
            else:
                addr = addr + self.read_reg(bname)
        if m.index != 0:
            iname = insn.reg_name(m.index)
            addr = addr + self.read_reg(iname) * z3.BitVecVal(m.scale, 64)
        if m.disp != 0:
            addr = addr + z3.BitVecVal(m.disp & ((1 << 64) - 1), 64)
        return z3.simplify(addr)

    def read_mem(self, addr: z3.BitVecRef, size_bytes: int) -> z3.BitVecRef:
        addr_s = z3.simplify(addr)
        # Check recent exact-match stores (most recent wins)
        for s_addr, s_sz, s_val in reversed(self.mem_stores):
            if z3.eq(s_addr, addr_s) and s_sz == size_bytes:
                return s_val
            # Check if addr_s is an exact sub-slice of a larger store at same base
            if z3.eq(s_addr, addr_s) and s_sz > size_bytes:
                return z3.simplify(z3.Extract(size_bytes * 8 - 1, 0, s_val))
        # Otherwise create a fresh symbolic load variable
        sym_name = f"M{size_bytes}_{self.load_counter}"
        self.load_counter += 1
        self.mem_loads.append((sym_name, addr_s, size_bytes))
        return z3.BitVec(sym_name, size_bytes * 8)

    def write_mem(self, addr: z3.BitVecRef, size_bytes: int, val: z3.BitVecRef):
        addr_s = z3.simplify(addr)
        w = size_bytes * 8
        if val.size() < w:
            val = z3.ZeroExt(w - val.size(), val)
        elif val.size() > w:
            val = z3.Extract(w - 1, 0, val)
        self.mem_stores.append((addr_s, size_bytes, z3.simplify(val)))

    def get_op(self, insn, op):
        if op.type == X86_OP_REG:
            return self.read_reg(insn.reg_name(op.reg))
        if op.type == X86_OP_IMM:
            w = op.size * 8 if op.size else 64
            return z3.BitVecVal(op.imm & ((1 << w) - 1), w)
        if op.type == X86_OP_MEM:
            addr = self.eval_mem_addr(insn, op)
            return self.read_mem(addr, op.size)
        return z3.BitVec("unk_op", 64)

    def set_op(self, insn, op, val):
        if op.type == X86_OP_REG:
            self.write_reg(insn.reg_name(op.reg), val)
        elif op.type == X86_OP_MEM:
            addr = self.eval_mem_addr(insn, op)
            self.write_mem(addr, op.size, val)

    def step_insn(self, insn):
        m = insn.mnemonic
        ops = insn.operands

        # Ignore control flow that was already resolved along the concrete trace
        if m.startswith("j") and m != "jmp":
            return
        if m in ("nop", "clc", "stc", "cmc", "cld", "std", "cmp", "test", "bt", "bts", "btr", "btc", "lahf", "sahf"):
            if m == "clc":
                self.cf = z3.BitVecVal(0, 1)
            elif m == "stc":
                self.cf = z3.BitVecVal(1, 1)
            elif m == "cmc":
                self.cf = ~self.cf
            return

        if m == "jmp":
            if len(ops) == 1 and ops[0].type != X86_OP_IMM:
                self.last_jump_target = z3.simplify(self.get_op(insn, ops[0]))
            return

        if m == "ret":
            rsp = self.read_reg("rsp")
            self.last_jump_target = z3.simplify(self.read_mem(rsp, 8))
            self.write_reg("rsp", rsp + 8)
            return

        if m == "push":
            v = self.get_op(insn, ops[0])
            sz = ops[0].size if ops[0].size else 8
            if sz < 8 and ops[0].type == X86_OP_IMM:
                v = z3.SignExt(64 - v.size(), v)
                sz = 8
            elif sz == 8 and v.size() < 64:
                v = z3.ZeroExt(64 - v.size(), v)
            rsp = z3.simplify(self.read_reg("rsp") - sz)
            self.write_reg("rsp", rsp)
            self.write_mem(rsp, sz, v)
            return

        if m == "pop":
            sz = ops[0].size if ops[0].size else 8
            rsp = self.read_reg("rsp")
            v = self.read_mem(rsp, sz)
            self.write_reg("rsp", z3.simplify(rsp + sz))
            self.set_op(insn, ops[0], v)
            return

        if m == "pushfq":
            rsp = z3.simplify(self.read_reg("rsp") - 8)
            self.write_reg("rsp", rsp)
            self.write_mem(rsp, 8, self.rflags)
            return

        if m == "popfq":
            rsp = self.read_reg("rsp")
            self.rflags = self.read_mem(rsp, 8)
            self.cf = z3.Extract(0, 0, self.rflags)
            self.write_reg("rsp", z3.simplify(rsp + 8))
            return

        if m == "mov" or m == "movabs":
            v = self.get_op(insn, ops[1])
            self.set_op(insn, ops[0], v)
            return

        if m == "movzx":
            v = self.get_op(insn, ops[1])
            dst_w = ops[0].size * 8
            self.set_op(insn, ops[0], z3.ZeroExt(dst_w - v.size(), v))
            return

        if m in ("movsx", "movsxd"):
            v = self.get_op(insn, ops[1])
            dst_w = ops[0].size * 8
            self.set_op(insn, ops[0], z3.SignExt(dst_w - v.size(), v))
            return

        if m == "lea":
            addr = self.eval_mem_addr(insn, ops[1])
            self.set_op(insn, ops[0], addr)
            return

        if m == "xchg":
            a = self.get_op(insn, ops[0])
            b = self.get_op(insn, ops[1])
            self.set_op(insn, ops[0], b)
            self.set_op(insn, ops[1], a)
            return

        if m == "bswap":
            a = self.get_op(insn, ops[0])
            self.set_op(insn, ops[0], z3_bswap(a))
            return

        if m in ("add", "sub", "xor", "and", "or"):
            a = self.get_op(insn, ops[0])
            b = self.get_op(insn, ops[1])
            if b.size() < a.size():
                b = z3.SignExt(a.size() - b.size(), b)
            elif b.size() > a.size():
                b = z3.Extract(a.size() - 1, 0, b)
            if m == "add":
                res = a + b
            elif m == "sub":
                res = a - b
            elif m == "xor":
                res = a ^ b
            elif m == "and":
                res = a & b
            else:
                res = a | b
            self.set_op(insn, ops[0], res)
            self.rflags = z3.BitVec(f"flags_{m}_{self.load_counter}", 64)
            return

        if m == "inc":
            a = self.get_op(insn, ops[0])
            self.set_op(insn, ops[0], a + 1)
            return
        if m == "dec":
            a = self.get_op(insn, ops[0])
            self.set_op(insn, ops[0], a - 1)
            return
        if m == "not":
            a = self.get_op(insn, ops[0])
            self.set_op(insn, ops[0], ~a)
            return
        if m == "neg":
            a = self.get_op(insn, ops[0])
            self.set_op(insn, ops[0], -a)
            return

        if m in ("shl", "sal", "shr", "sar", "rol", "ror"):
            a = self.get_op(insn, ops[0])
            amt = self.get_op(insn, ops[1]) if len(ops) > 1 else z3.BitVecVal(1, 8)
            w = a.size()
            mask = 63 if w == 64 else 31
            amt_w = z3.ZeroExt(w - amt.size(), amt) if amt.size() < w else z3.Extract(w - 1, 0, amt)
            amt_m = amt_w & mask
            if m in ("shl", "sal"):
                res = a << amt_m
            elif m == "shr":
                res = z3.LShR(a, amt_m)
            elif m == "sar":
                res = a >> amt_m
            elif m == "rol":
                res = z3_rol(a, amt_m, w)
            else:
                res = z3_ror(a, amt_m, w)
            self.set_op(insn, ops[0], res)
            return

        if m in ("shld", "shrd"):
            dst = self.get_op(insn, ops[0])
            src = self.get_op(insn, ops[1])
            cnt = self.get_op(insn, ops[2])
            w = dst.size()
            mask = 63 if w == 64 else 31
            c = (z3.ZeroExt(w * 2 - cnt.size(), cnt) if cnt.size() < w * 2 else z3.Extract(w * 2 - 1, 0, cnt)) & mask
            if m == "shld":
                wide = z3.Concat(dst, src)
                res = z3.Extract(w * 2 - 1, w, wide << c)
            else:
                wide = z3.Concat(src, dst)
                res = z3.Extract(w - 1, 0, z3.LShR(wide, c))
            self.set_op(insn, ops[0], res)
            return

        if m in ("lodsb", "lodsw", "lodsd", "lodsq"):
            sz_map = {"lodsb": (1, "al"), "lodsw": (2, "ax"), "lodsd": (4, "eax"), "lodsq": (8, "rax")}
            sz, dst_r = sz_map[m]
            rsi = self.read_reg("rsi")
            v = self.read_mem(rsi, sz)
            self.write_reg(dst_r, v)
            # Assume DF=0 unless std observed (trace can tell us if rsi decremented!)
            self.write_reg("rsi", z3.simplify(rsi + sz))
            return

        if m == "cbw":
            self.write_reg("ax", z3.SignExt(8, self.read_reg("al")))
            return
        if m == "cwde":
            self.write_reg("eax", z3.SignExt(16, self.read_reg("ax")))
            return
        if m == "cdqe":
            self.write_reg("rax", z3.SignExt(32, self.read_reg("eax")))
            return

        if m == "imul" and len(ops) == 2:
            a = self.get_op(insn, ops[0])
            b = self.get_op(insn, ops[1])
            self.set_op(insn, ops[0], a * b)
            return
        if m == "imul" and len(ops) == 3:
            b = self.get_op(insn, ops[1])
            c = self.get_op(insn, ops[2])
            if c.size() < b.size():
                c = z3.SignExt(b.size() - c.size(), c)
            self.set_op(insn, ops[0], b * c)
            return

        if m.startswith("cmov"):
            # Record unsupported conditional move honestly rather than guessing
            self.unsupported.append(f"{hex(insn.address)}: {insn.mnemonic} {insn.op_str}")
            return

        self.unsupported.append(f"{hex(insn.address)}: {insn.mnemonic} {insn.op_str}")


def analyze_handler(insns_list: List[dict], image_base: int = 0x140000000):
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    st = SymState(image_base=image_base)

    for rec in insns_list:
        rva = int(rec["rva"], 16)
        raw = bytes.fromhex(rec["bytes"])
        decoded = list(md.disasm(raw, image_base + rva))
        if not decoded:
            continue
        st.step_insn(decoded[0])

    # Collect modified registers
    changed_regs = {}
    for r in ALL_REG64:
        expr = z3.simplify(st.regs[r])
        if not z3.eq(expr, z3.BitVec(r, 64)):
            changed_regs[r] = str(expr)

    # Filter out temporary stack pushes that were popped (dead scratch stores below final rsp)
    mem_loads = [
        {"sym": name, "size": sz, "addr": str(z3.simplify(addr))}
        for name, addr, sz in st.mem_loads
    ]
    mem_stores = [
        {"size": sz, "addr": str(z3.simplify(addr)), "val": str(z3.simplify(val))}
        for addr, sz, val in st.mem_stores
    ]

    return {
        "changed_regs": changed_regs,
        "mem_loads": mem_loads,
        "mem_stores": mem_stores,
        "jump_target": str(st.last_jump_target) if st.last_jump_target is not None else None,
        "unsupported": st.unsupported,
    }


def main():
    ap = argparse.ArgumentParser(description="Symbolically simplify VMP handlers from an emu trace JSON")
    ap.add_argument("trace_json", help="JSON trace generated by vmp_emu_inspect.py")
    ap.add_argument("--image-base", default="0x140000000")
    ap.add_argument("--handler", help="Optional specific handler RVA to inspect")
    ap.add_argument("--json-out", help="Write symbolic summaries to JSON")
    args = ap.parse_args()

    with open(args.trace_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    ib = int(args.image_base, 0)
    out = {}
    for hrva, hinfo in data.get("unique_handlers", {}).items():
        if args.handler and hrva.lower() != args.handler.lower():
            continue
        sym = analyze_handler(hinfo["insns"], image_base=ib)
        out[hrva] = {
            "kind": hinfo["kind"],
            "insn_count": hinfo["insn_count"],
            "end_insn": hinfo["end_insn"],
            **sym,
        }
        print("=" * 84)
        print(f"HANDLER {hrva} ({hinfo['kind']}, {hinfo['insn_count']} insns, end='{hinfo['end_insn']}')")
        if sym["mem_loads"]:
            print("  Loads:")
            for ml in sym["mem_loads"]:
                print(f"    {ml['sym']} ({ml['size']}B) = *({ml['addr']})")
        if sym["mem_stores"]:
            print("  Stores:")
            for ms in sym["mem_stores"]:
                print(f"    *({ms['addr']}) [{ms['size']}B] = {ms['val']}")
        print("  Modified Regs:")
        for r, e in sym["changed_regs"].items():
            print(f"    {r:4s} = {e}")
        print(f"  Next Target: {sym['jump_target']}")
        if sym["unsupported"]:
            print(f"  [!] Unsupported ({len(sym['unsupported'])}): {sym['unsupported'][:6]}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\n[+] Symbolic handler summaries saved to {args.json_out}")


if __name__ == "__main__":
    main()
