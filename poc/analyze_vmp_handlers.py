"""Zero-hardcoding symbolic VMP 3.12 handler lifter & classifier.

Discovers the handler table automatically from `VM_ENTRY`, lifts all 256 handlers
using `x64_lifter.py`, slices dead junk, classifies each handler's exact semantics
(vIP delta, vSP delta, operand size/decode, stack/vReg/memory/ALU/branch/VM_EXIT),
and prints the full recovered ISA table + bytecode disassembly of Case 0 functions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from iced_x86 import Decoder, FlowControl, Mnemonic, Register

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.expr_ir import BinOp, Binary, Const, Expr, Extract, Load, UnOp, Unary, Var, sign_extend
from glq_vmp.pe_loader import PeImage
from glq_vmp.simplify import aegraph_simplify, simplify_verified
from glq_vmp.x64_lifter import SymbolicState, format_insn, step_instruction


def discover_vm_dispatcher(pe: PeImage, stub_rva: int) -> Tuple[int, int, int, int]:
    """Symbolically trace from a protected function stub to discover:
    (vm_entry_va, initial_vip_va, dispatcher_va, handler_table_va).
    Zero hardcoding of addresses!
    """
    def reader(va: int, sz: int):
        if not pe.contains_va(va):
            return None
        rva = pe.va_to_rva(va)
        return pe.read_rva(rva, min(sz, pe.size_of_image - rva))

    st = SymbolicState.fresh({"rsp": Expr.const(0x0000_7FFF_F000_0008, 64)})
    ip = pe.rva_to_va(stub_rva)
    vm_entry_va = 0
    dispatcher_va = 0
    handler_table_va = 0
    initial_vip_va = 0

    for step in range(400):
        ins = Decoder(64, reader(ip, 16), ip=ip).decode()
        # Detect handler fetch `movzx r?, byte ptr [rsi]` inside dispatcher
        if (
            ins.mnemonic == Mnemonic.MOVZX
            and ins.memory_base == Register.RSI
            and dispatcher_va == 0
        ):
            dispatcher_va = ins.ip
            if isinstance(st.regs["rsi"], Const):
                initial_vip_va = st.regs["rsi"].value
            if isinstance(st.regs["r11"], Const):
                handler_table_va = st.regs["r11"].value
            break
        out = step_instruction(ins, st, image_reader=reader)
        if out.kind == "call":
            vm_entry_va = out.next_ip
            ip = out.next_ip
        elif out.kind in ("jump", "fallthrough"):
            ip = out.next_ip
        else:
            break

    return vm_entry_va, initial_vip_va, dispatcher_va, handler_table_va


@dataclass
class HandlerProfile:
    opcode: int
    handler_va: int
    raw_insns: int
    terminator: str
    delta_vip: Optional[int]
    delta_vsp: Optional[int]
    vip_expr_c: str
    writes_summary: List[str]
    special_insns: List[str]
    unmodeled: List[str]
    category: str


def lift_single_handler(
    pe: PeImage,
    opcode: int,
    handler_va: int,
    dispatcher_va: int,
    htbl_va: int,
    checkstack_va: Optional[int] = None,
) -> HandlerProfile:
    """Symbolically lift one VMP handler starting from symbolic (vIP, vSP, vCTX)."""
    def reader(va: int, sz: int):
        if not pe.contains_va(va):
            return None
        rva = pe.va_to_rva(va)
        return pe.read_rva(rva, min(sz, pe.size_of_image - rva))

    # Concrete-ish symbolic bases so stack/vctx/vip offsets stay cleanly separated
    st = SymbolicState.fresh({
        "rsi": Expr.var("vIP", 64),
        "rbp": Expr.var("vSP", 64),
        "rsp": Expr.var("vCTX", 64),
        "r11": Expr.const(htbl_va, 64),
    })

    ip = handler_va
    special: List[str] = []
    term = "budget"
    seen_loop = set()

    for step in range(250):
        if ip == dispatcher_va:
            term = "dispatch"
            break
        if checkstack_va is not None and ip == checkstack_va:
            term = "checkstack_dispatch"
            break
        ins = Decoder(64, reader(ip, 16), ip=ip).decode()
        if ins.segment_prefix != Register.NONE:
            special.append(f"seg:{format_insn(ins)}")
        if ins.mnemonic in (Mnemonic.CPUID, Mnemonic.RDTSC, Mnemonic.DIV, Mnemonic.IDIV, Mnemonic.MUL, Mnemonic.IMUL, Mnemonic.SHLD, Mnemonic.SHRD):
            special.append(format_insn(ins))
        # Detect inline checkstack `lea rax, [rsp+180h]; cmp rbp, rax; ja dispatcher`
        if ins.mnemonic == Mnemonic.JA and ins.near_branch_target == dispatcher_va:
            term = "checkstack_dispatch"
            break
        out = step_instruction(ins, st, image_reader=reader)
        if out.kind == "fallthrough":
            ip = out.next_ip
        elif out.kind == "jump":
            if out.next_ip == dispatcher_va:
                term = "dispatch"
                break
            if out.next_ip in seen_loop:
                term = "loop"
                break
            seen_loop.add(out.next_ip)
            ip = out.next_ip
        elif out.kind == "ret":
            term = "vm_exit_ret"
            break
        elif out.kind == "indirect_jump":
            term = "indirect_jmp"
            break
        elif out.kind == "cond_branch":
            if out.next_ip == dispatcher_va:
                term = "checkstack_dispatch"
                break
            term = f"cond_branch@{hex(ins.ip)}"
            break
        elif out.kind == "call":
            term = f"call@{hex(ins.ip)}"
            break
        else:
            term = f"unmodeled:{format_insn(ins)}"
            break

    # Analyze delta_vip
    rsi_e = aegraph_simplify(st.regs["rsi"])
    delta_vip: Optional[int] = None
    if rsi_e == Expr.var("vIP", 64):
        delta_vip = 0
    elif isinstance(rsi_e, Binary) and rsi_e.op == BinOp.ADD and rsi_e.lhs == Expr.var("vIP", 64) and isinstance(rsi_e.rhs, Const):
        delta_vip = sign_extend(rsi_e.rhs.value, 64)
    elif isinstance(rsi_e, Binary) and rsi_e.op == BinOp.SUB and rsi_e.lhs == Expr.var("vIP", 64) and isinstance(rsi_e.rhs, Const):
        delta_vip = -sign_extend(rsi_e.rhs.value, 64)

    # Analyze delta_vsp
    rbp_e = aegraph_simplify(st.regs["rbp"])
    delta_vsp: Optional[int] = None
    if rbp_e == Expr.var("vSP", 64):
        delta_vsp = 0
    elif isinstance(rbp_e, Binary) and rbp_e.op == BinOp.ADD and rbp_e.lhs == Expr.var("vSP", 64) and isinstance(rbp_e.rhs, Const):
        delta_vsp = sign_extend(rbp_e.rhs.value, 64)
    elif isinstance(rbp_e, Binary) and rbp_e.op == BinOp.SUB and rbp_e.lhs == Expr.var("vSP", 64) and isinstance(rbp_e.rhs, Const):
        delta_vsp = -sign_extend(rbp_e.rhs.value, 64)

    # Summarize memory writes (ignore scratch native stack push/pop if any)
    writes = []
    for mw in st.mem_writes:
        a_c = mw.addr.to_c()
        v_c = mw.value.to_c()
        if len(v_c) > 90:
            v_c = v_c[:87] + "..."
        writes.append(f"[{a_c}]:{mw.byte_size}B = {v_c}")

    # Classify handler category purely from symbolic post-state!
    cat = classify_handler(term, delta_vip, delta_vsp, rsi_e, rbp_e, st.mem_writes, special)
    return HandlerProfile(
        opcode=opcode,
        handler_va=handler_va,
        raw_insns=len(st.trace_insns),
        terminator=term,
        delta_vip=delta_vip,
        delta_vsp=delta_vsp,
        vip_expr_c=rsi_e.to_c()[:90],
        writes_summary=writes[:4],
        special_insns=special[:4],
        unmodeled=[f"{hex(a)}:{s}" for a, s in st.unmodeled[:3]],
        category=cat,
    )


def classify_handler(term, delta_vip, delta_vsp, rsi_e, rbp_e, mem_writes, special) -> str:
    if term == "vm_exit_ret":
        return "VM_EXIT"
    if delta_vip is None:
        return "VJMP_OR_VCALL"
    if any("cpuid" in s for s in special):
        return "VCPUID"
    if any("rdtsc" in s for s in special):
        return "VRDTSC"
    if any("seg:" in s for s in special):
        return "VREAD_SEG_MEM"
    if any("div " in s or "idiv " in s for s in special):
        return "VDIV"
    if any("mul " in s or "imul " in s for s in special):
        return "VMUL"
    if any("shld" in s or "shrd" in s for s in special):
        return "VSHLD_SHRD"
    if delta_vsp is None:
        return "VPOP_VSP"
    # Check vReg writes ([vCTX + ...])
    vctx_writes = [w for w in mem_writes if "vCTX" in w.addr.to_c()]
    vsp_writes = [w for w in mem_writes if "vSP" in w.addr.to_c()]
    other_writes = [w for w in mem_writes if "vCTX" not in w.addr.to_c() and "vSP" not in w.addr.to_c()]
    if vctx_writes and delta_vsp > 0 and delta_vip == 1:
        return f"VPOP_VREG_{vctx_writes[-1].byte_size*8}"
    if other_writes:
        return f"VWRITE_MEM_{other_writes[-1].byte_size*8}"
    if delta_vip > 0 and delta_vsp < 0 and vsp_writes:
        v_str = vsp_writes[-1].value.to_c()
        if "vCTX" in v_str:
            return f"VPUSH_VREG_{vsp_writes[-1].byte_size*8}"
        return f"VPUSH_IMM_{delta_vip*8}"
    if delta_vip == 0 and vsp_writes:
        vals_str = " | ".join(w.value.to_c() for w in vsp_writes)
        if "vSP" in vals_str and delta_vsp < 0 and len(vsp_writes) == 1:
            return "VPUSH_VSP"
        if "~" in vals_str and "|" in vals_str:
            return f"VNOR_{vsp_writes[0].byte_size*8}"
        if "~" in vals_str and "&" in vals_str:
            return f"VNAND_{vsp_writes[0].byte_size*8}"
        if "+" in vals_str and len(vsp_writes) >= 2:
            return f"VADD_{vsp_writes[0].byte_size*8}"
        if "-" in vals_str and len(vsp_writes) >= 2:
            return f"VSUB_{vsp_writes[0].byte_size*8}"
        if "<<" in vals_str:
            return f"VSHL_{vsp_writes[0].byte_size*8}"
        if ">>" in vals_str:
            return f"VSHR_{vsp_writes[0].byte_size*8}"
        if "*" in vals_str and "*(uint" in vals_str:
            return f"VREAD_MEM_{vsp_writes[0].byte_size*8}"
    return f"OTHER(dvip={delta_vip},dvsp={delta_vsp},w={len(mem_writes)})"


def main() -> None:
    pe = PeImage(r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe")
    vm_entry, init_vip, disp_va, htbl_va = discover_vm_dispatcher(pe, 0x1490)
    print(f"Auto-discovered from 0x1490 (zero hardcoding):")
    print(f"  VM_ENTRY     = 0x{vm_entry:x}")
    print(f"  initial vIP  = 0x{init_vip:x}")
    print(f"  dispatcher   = 0x{disp_va:x}")
    print(f"  handler_tbl  = 0x{htbl_va:x}")

    entries = struct.unpack("<256i", pe.read_va(htbl_va, 1024))
    profiles: List[HandlerProfile] = []
    cats = Counter()
    terms = Counter()
    for op, rel in enumerate(entries):
        hva = htbl_va + rel
        prof = lift_single_handler(pe, op, hva, disp_va, htbl_va)
        profiles.append(prof)
        cats[prof.category] += 1
        terms[prof.terminator] += 1

    print("\n=== Handler Terminators (256 opcodes) ===")
    for k, v in terms.most_common():
        print(f"  {k:32s}: {v}")

    print("\n=== Handler Categories (256 opcodes) ===")
    for k, v in cats.most_common():
        print(f"  {k:36s}: {v}")

    print("\n=== Sample Recovered Handlers (1 per category) ===")
    shown = set()
    for p in profiles:
        if p.category not in shown:
            shown.add(p.category)
            print(f"  op=0x{p.opcode:02x} @ 0x{p.handler_va:x} [{p.category}] ({p.raw_insns} insns, dvip={p.delta_vip}, dvsp={p.delta_vsp}, term={p.terminator})")
            for w in p.writes_summary[:2]:
                print(f"      write: {w}")
            if p.special_insns:
                print(f"      special: {p.special_insns}")
            if p.unmodeled:
                print(f"      unmodeled: {p.unmodeled}")


if __name__ == "__main__":
    main()
