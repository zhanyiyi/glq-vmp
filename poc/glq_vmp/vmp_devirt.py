"""GLQ-Modeled VMP Virtualization Devirtualizer (Experiment B).

Modular 6-stage pipeline directly modeled on GLQ's design philosophy:
  Stage 1: PE Entry Stub & VM_ENTRY Symbolic Context Discovery
           (maps native x64 registers -> initial virtual context slots, vIP, vSP, vKey, vScratch)
  Stage 2: Handler Lifting & Symbolic Normalization
           (x64_lifter + dead-flag/junk slicing + AEGraph + SiMBA + Z3 ProofGate)
  Stage 3: Stateful Rolling-Key Bytecode Decoder & Virtual CFG Recovery
           (follows concrete/symbolic vIP & rolling key across handlers & virtual branches)
  Stage 4: Virtual-Stack / Virtual-Register SSA Lowering
           (eliminates vSP stack pushes/pops & temporary vReg spills into pure SSA value DAG)
  Stage 5: Verified MBA / NOR / NAND / Dead-Flag Simplification -> C Pseudocode
           (AEGraph + SiMBA + Z3 ProofGate with atomic rollback)
  Stage 6: Dual Equivalence Verification
           (Unicorn concrete differential + Z3 universal bit-vector proof vs original binary)

Zero-hardcoding invariant:
  Every decoded virtual instruction, handler semantic, rolling-key step, and output expression
  is derived solely by analyzing the actual PE binary bytes. Any unrecognized handler or
  dynamic target produces an explicit `EpistemicTier::OpenFrontier` rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .epistemic import EpistemicTier, FrontierReason, ProofVerdict
from .expr_ir import BinOp, Const, Expr, Load, UnOp, Var, mask_bits
from .pe_loader import PeImage
from .simplify import aegraph_simplify, simplify_verified, verify_equivalence_z3
from .x64_lifter import BlockSummary, SymbolicState, lift_straight_block


class VmpOpKind(str, Enum):
    VPUSH_IMM = "VPUSH_IMM"
    VPUSH_VREG = "VPUSH_VREG"
    VPOP_VREG = "VPOP_VREG"
    VPUSH_VSP = "VPUSH_VSP"
    VPOP_VSP = "VPOP_VSP"
    VREAD_MEM = "VREAD_MEM"
    VWRITE_MEM = "VWRITE_MEM"
    VADD = "VADD"
    VNOR = "VNOR"
    VNAND = "VNAND"
    VSHL = "VSHL"
    VSHR = "VSHR"
    VSHLD = "VSHLD"
    VSHRD = "VSHRD"
    VMUL = "VMUL"
    VIMUL = "VIMUL"
    VDIV = "VDIV"
    VIDIV = "VIDIV"
    VJMP = "VJMP"
    VM_EXIT = "VM_EXIT"
    VNOP = "VNOP"
    VOPAQUE = "VOPAQUE"


@dataclass
class VmRegisterLayout:
    """Recovered mapping of VMP's architectural registers in a specific VM instance."""
    vip_reg: str               # e.g. "rsi"
    vsp_reg: str               # e.g. "rbp"
    vkey_reg: str              # e.g. "rbx"
    vcontext_base_reg: str     # e.g. "rsp"
    vip_direction: int         # +1 (forward) or -1 (backward)
    handler_table_va: Optional[int] = None
    entry_push_order: List[str] = field(default_factory=list)
    epistemic: EpistemicTier = field(
        default_factory=lambda: EpistemicTier.candidate(500, "uninitialized layout")
    )


@dataclass
class DecodedVInsn:
    """One decoded virtual instruction at a specific virtual IP & rolling-key state."""
    step_idx: int
    vip_va: int
    handler_va: int
    op_kind: VmpOpKind
    bit_width: int
    imm_value: Optional[int] = None
    vreg_offset: Optional[int] = None
    raw_handler_insns: int = 0
    vsp_delta: int = 0
    vip_next_va: Optional[int] = None
    semantic_summary: str = ""
    epistemic: EpistemicTier = field(
        default_factory=lambda: EpistemicTier.candidate(700, "decoded virtual insn")
    )


@dataclass
class VirtualBasicBlock:
    block_id: int
    start_vip: int
    start_key: int
    insns: List[DecodedVInsn] = field(default_factory=list)
    succs: List[int] = field(default_factory=list)
    branch_cond: Optional[Expr] = None
    is_exit: bool = False


@dataclass
class DevirtFunctionResult:
    function_name: str
    entry_rva: int
    vm_layout: Optional[VmRegisterLayout]
    blocks: List[VirtualBasicBlock]
    virtual_insns_decoded: int
    unique_handlers_seen: int
    simplified_return_expr: Optional[Expr]
    pseudocode_c: str
    frontiers: List[str]
    epistemic: EpistemicTier


class VirtualStackSsa:
    """Stage 4: Virtual-Stack & Virtual-Register SSA lowering engine.

    Maintains a clean symbolic virtual stack and virtual register file (keyed by
    byte offset from vContext base, mirroring GLQ's `StorageModel` disjoint intervals),
    turning raw VMP stack-machine operations (VPUSH/VPOP/VADD/VNOR/VNAND/VSHR/...)
    directly into simplified SSA expressions.
    """

    def __init__(self, initial_native_regs: Optional[Dict[str, Expr]] = None) -> None:
        self.vstack: List[Tuple[int, Expr]] = []  # list of (byte_width, expr)
        self.vregs: Dict[int, Expr] = {}          # context_offset -> 64-bit Expr
        self.mem_writes: List[Tuple[Expr, Expr, int]] = []
        self.ssa_stmts: List[str] = []
        self._tmp_id = 0
        if initial_native_regs:
            for idx, (rname, expr) in enumerate(initial_native_regs.items()):
                self.vregs[idx * 8] = expr

    def fresh_tmp(self, prefix: str = "v") -> str:
        self._tmp_id += 1
        return f"{prefix}{self._tmp_id}"

    def push(self, expr: Expr, byte_width: Optional[int] = None) -> None:
        bw = byte_width or max(1, expr.width // 8)
        self.vstack.append((bw, aegraph_simplify(expr)))

    def pop(self, byte_width: Optional[int] = None) -> Expr:
        if not self.vstack:
            w = (byte_width or 8) * 8
            return Expr.var(self.fresh_tmp("vsp_undef"), w)
        bw, val = self.vstack.pop()
        if byte_width is not None and bw != byte_width:
            target_w = byte_width * 8
            if val.width > target_w:
                val = aegraph_simplify(Expr.unary(UnOp.TRUNC, val, target_w))
            elif val.width < target_w:
                val = aegraph_simplify(Expr.unary(UnOp.ZEXT, val, target_w))
        return val

    def read_vreg(self, offset: int, byte_width: int) -> Expr:
        aligned = (offset // 8) * 8
        sub_off = offset - aligned
        base = self.vregs.get(aligned, Expr.var(f"vctx_0x{aligned:x}", 64))
        if sub_off == 0 and byte_width == 8:
            return base
        if sub_off == 0:
            return aegraph_simplify(Expr.unary(UnOp.TRUNC, base, byte_width * 8))
        return aegraph_simplify(Expr.extract(base, sub_off * 8, byte_width * 8))

    def write_vreg(self, offset: int, val: Expr, byte_width: int) -> None:
        aligned = (offset // 8) * 8
        sub_off = offset - aligned
        val = aegraph_simplify(val)
        w = byte_width * 8
        if val.width != w:
            val = aegraph_simplify(Expr.unary(UnOp.TRUNC if val.width > w else UnOp.ZEXT, val, w))
        if sub_off == 0 and byte_width == 8:
            self.vregs[aligned] = val
            return
        cur = self.vregs.get(aligned, Expr.var(f"vctx_0x{aligned:x}", 64))
        # Splice bit interval [sub_off*8 .. sub_off*8 + w) cleanly
        lo_bits = sub_off * 8
        hi_bits = 64 - (lo_bits + w)
        parts: List[Expr] = []
        if hi_bits > 0:
            parts.append(Expr.extract(cur, lo_bits + w, hi_bits))
        parts.append(val)
        if lo_bits > 0:
            parts.append(Expr.extract(cur, 0, lo_bits))
        acc = parts[0]
        for p in parts[1:]:
            acc = Expr.concat(acc, p)
        self.vregs[aligned] = aegraph_simplify(acc)

    def apply_binary_with_flags(
        self, op: BinOp, byte_width: int, push_flags: bool = True
    ) -> Expr:
        """Apply binary op popping (a, b), pushing (res, rflags) as VMP handlers do."""
        a = self.pop(byte_width)
        b = self.pop(byte_width)
        w = byte_width * 8
        res = aegraph_simplify(Expr.binary(op, a, b, w))
        self.push(res, byte_width)
        if push_flags:
            # Synthesize exact flags expression (ZF/SF/CF/OF) on top of vstack
            zf = Expr.binary(BinOp.EQ, res, Expr.const(0, w), 1)
            sf = Expr.extract(res, w - 1, 1)
            flags = Expr.binary(
                BinOp.OR,
                Expr.binary(BinOp.SHL, Expr.unary(UnOp.ZEXT, zf, 64), Expr.const(6, 64), 64),
                Expr.binary(BinOp.SHL, Expr.unary(UnOp.ZEXT, sf, 64), Expr.const(7, 64), 64),
                64,
            )
            if op == BinOp.ADD:
                cf = Expr.binary(BinOp.CARRY_ADD, a, b, 1)
                of = Expr.binary(BinOp.OF_ADD, a, b, 1)
                flags = Expr.binary(
                    BinOp.OR,
                    flags,
                    Expr.binary(
                        BinOp.OR,
                        Expr.unary(UnOp.ZEXT, cf, 64),
                        Expr.binary(BinOp.SHL, Expr.unary(UnOp.ZEXT, of, 64), Expr.const(11, 64), 64),
                        64,
                    ),
                    64,
                )
            self.push(aegraph_simplify(flags), 8)
        return res


def emit_c_pseudocode(
    fn_name: str,
    arg_names: Sequence[str],
    ret_expr: Optional[Expr],
    ret_type: str = "uint32_t",
    epistemic: Optional[EpistemicTier] = None,
    extra_notes: Sequence[str] = (),
) -> str:
    """Emit clean DisplayCtree-style C pseudocode with GLQ epistemic badge."""
    sig_args = ", ".join(f"uint64_t {a}" for a in arg_names)
    lines = []
    if epistemic is not None:
        lines.append(f"// Epistemic: {epistemic.badge()} ({epistemic.detail})")
    for note in extra_notes:
        lines.append(f"// {note}")
    lines.append(f"{ret_type} {fn_name}({sig_args}) {{")
    if ret_expr is not None:
        lines.append(f"    return ({ret_type})({ret_expr.to_c()});")
    else:
        lines.append("    /* OpenFrontier: return expression not recovered */")
    lines.append("}")
    return "\n".join(lines)
