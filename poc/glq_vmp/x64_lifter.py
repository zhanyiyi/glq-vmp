"""Bit-exact x86-64 symbolic lifter built on `iced_x86`, modeled on GLQ `StorageModel`.

Features:
- Disjoint sub-register interval slicing (`RAX`/`EAX`/`AX`/`AL`/`AH`, etc.)
- Individual RFLAGS bit tracking (`CF`, `PF`, `AF`, `ZF`, `SF`, `DF`, `OF`)
- Symbolic memory map (`Store`/`Load` with constant-offset stack/frame forwarding)
- Control-flow following across VMP handler/mutation junk:
  * direct `jmp` chaining
  * `push imm/reg; ret` obfuscated indirect jumps
  * Z3-proven opaque conditional branch collapsing
- Dead-code / dead-flag backward slicing against live exit registers & memory
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple
from iced_x86 import (
    Code,
    ConditionCode,
    Decoder,
    FlowControl,
    Formatter,
    FormatterSyntax,
    Instruction,
    MemorySizeInfo,
    Mnemonic,
    OpKind,
    Register,
)

from .epistemic import EpistemicTier, FrontierReason
from .expr_ir import BinOp, Binary, Const, Expr, UnOp, mask_bits, sign_extend
from .simplify import aegraph_simplify, check_opaque_predicate_z3, simplify_verified


# Canonical 64-bit GPR table: reg -> (canonical_name, bit_offset, bit_width)
_REG_INFO: Dict[int, Tuple[str, int, int]] = {}


def _init_reg_table() -> None:
    specs = [
        ("rax", Register.RAX, Register.EAX, Register.AX, Register.AL, Register.AH),
        ("rcx", Register.RCX, Register.ECX, Register.CX, Register.CL, Register.CH),
        ("rdx", Register.RDX, Register.EDX, Register.DX, Register.DL, Register.DH),
        ("rbx", Register.RBX, Register.EBX, Register.BX, Register.BL, Register.BH),
        ("rsp", Register.RSP, Register.ESP, Register.SP, Register.SPL, None),
        ("rbp", Register.RBP, Register.EBP, Register.BP, Register.BPL, None),
        ("rsi", Register.RSI, Register.ESI, Register.SI, Register.SIL, None),
        ("rdi", Register.RDI, Register.EDI, Register.DI, Register.DIL, None),
        ("r8", Register.R8, Register.R8D, Register.R8W, Register.R8L, None),
        ("r9", Register.R9, Register.R9D, Register.R9W, Register.R9L, None),
        ("r10", Register.R10, Register.R10D, Register.R10W, Register.R10L, None),
        ("r11", Register.R11, Register.R11D, Register.R11W, Register.R11L, None),
        ("r12", Register.R12, Register.R12D, Register.R12W, Register.R12L, None),
        ("r13", Register.R13, Register.R13D, Register.R13W, Register.R13L, None),
        ("r14", Register.R14, Register.R14D, Register.R14W, Register.R14L, None),
        ("r15", Register.R15, Register.R15D, Register.R15W, Register.R15L, None),
    ]
    for name, r64, r32, r16, r8l, r8h in specs:
        _REG_INFO[r64] = (name, 0, 64)
        _REG_INFO[r32] = (name, 0, 32)
        _REG_INFO[r16] = (name, 0, 16)
        _REG_INFO[r8l] = (name, 0, 8)
        if r8h is not None:
            _REG_INFO[r8h] = (name, 8, 8)
    for i in range(16):
        xmm_reg = getattr(Register, f"XMM{i}")
        _REG_INFO[xmm_reg] = (f"xmm{i}", 0, 128)


_init_reg_table()

GPR64_NAMES: Tuple[str, ...] = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
XMM_NAMES: Tuple[str, ...] = tuple(f"xmm{i}" for i in range(16))

FLAG_BITS: Dict[str, int] = {
    "cf": 0,
    "pf": 2,
    "af": 4,
    "zf": 6,
    "sf": 7,
    "df": 10,
    "of": 11,
}

_MEM_SIZE_BYTES: Dict[int, int] = {
    1: 1, 2: 2, 3: 4, 4: 8,  # fallback; we query instr.memory_size properly below
}


def reg_name_64(reg: int) -> Optional[str]:
    info = _REG_INFO.get(reg)
    return info[0] if info else None


def format_insn(ins: Instruction) -> str:
    fmt = Formatter(FormatterSyntax.INTEL)
    return fmt.format(ins)


@dataclass
class MemWrite:
    addr: Expr
    value: Expr
    byte_size: int
    ins_ip: int


@dataclass
class SymbolicState:
    """Symbolic machine state with StorageModel sub-register slicing & sparse memory."""

    regs: Dict[str, Expr] = field(default_factory=dict)
    flags: Dict[str, Expr] = field(default_factory=dict)
    mem_slots: Dict[Tuple[Expr, int], Expr] = field(default_factory=dict)
    mem_writes: List[MemWrite] = field(default_factory=list)
    global_stores: List[Tuple[Expr, Expr, int]] = field(default_factory=list)
    mem_version: int = 0
    trace_insns: List[Tuple[int, str]] = field(default_factory=list)
    unmodeled: List[Tuple[int, str]] = field(default_factory=list)
    opaque_folds: int = 0
    load_log: Optional[List[Tuple[Expr, int, int]]] = None

    @classmethod
    def fresh(cls, init_regs: Optional[Mapping[str, Expr]] = None) -> "SymbolicState":
        st = cls()
        for r in GPR64_NAMES:
            st.regs[r] = Expr.var(r, 64)
        for xr in XMM_NAMES:
            st.regs[xr] = Expr.var(xr, 128)
        for f in FLAG_BITS:
            st.flags[f] = Expr.var(f, 1)
        if init_regs:
            for k, v in init_regs.items():
                st.regs[k] = v
        return st

    def clone(self) -> "SymbolicState":
        return SymbolicState(
            regs=dict(self.regs),
            flags=dict(self.flags),
            mem_slots=dict(self.mem_slots),
            mem_writes=list(self.mem_writes),
            global_stores=list(self.global_stores),
            mem_version=self.mem_version,
            trace_insns=list(self.trace_insns),
            unmodeled=list(self.unmodeled),
            opaque_folds=self.opaque_folds,
        )

    def read_reg(self, reg: int) -> Expr:
        if reg == Register.RIP:
            raise ValueError("RIP must be resolved via instruction next_ip")
        info = _REG_INFO.get(reg)
        if info is None:
            return Expr.var(f"reg_{reg}", 64)
        name, lsb, width = info
        full = self.regs[name]
        if lsb == 0 and width == full.width:
            return full
        if lsb == 0:
            return aegraph_simplify(Expr.unary(UnOp.TRUNC, full, width))
        return aegraph_simplify(Expr.extract(full, lsb, width))

    def write_reg(self, reg: int, val: Expr) -> None:
        info = _REG_INFO.get(reg)
        if info is None:
            return
        name, lsb, width = info
        val = aegraph_simplify(val)
        if val.width != width:
            val = aegraph_simplify(
                Expr.unary(UnOp.TRUNC if val.width > width else UnOp.ZEXT, val, width)
            )
        if width in (64, 128):
            self.regs[name] = val
        elif width == 32:
            # x86-64 architectural rule: 32-bit write zero-extends to 64 bits!
            self.regs[name] = aegraph_simplify(Expr.unary(UnOp.ZEXT, val, 64))
        elif width == 16:
            hi = Expr.extract(self.regs[name], 16, 48)
            self.regs[name] = aegraph_simplify(Expr.concat(hi, val))
        elif width == 8 and lsb == 0:
            hi = Expr.extract(self.regs[name], 8, 56)
            self.regs[name] = aegraph_simplify(Expr.concat(hi, val))
        elif width == 8 and lsb == 8:
            hi = Expr.extract(self.regs[name], 16, 48)
            lo = Expr.extract(self.regs[name], 0, 8)
            self.regs[name] = aegraph_simplify(Expr.concat(hi, Expr.concat(val, lo)))

    def pack_rflags(self) -> Expr:
        # Fixed bit 1 = 1 in x86 RFLAGS (0x202 default mask for reserved+IF)
        acc: Expr = Expr.const(0x202, 64)
        for fname, bit in FLAG_BITS.items():
            fv = Expr.unary(UnOp.ZEXT, self.flags[fname], 64)
            shifted = Expr.binary(BinOp.SHL, fv, Expr.const(bit, 64), 64)
            acc = Expr.binary(BinOp.OR, acc, shifted, 64)
        return aegraph_simplify(acc)

    def unpack_rflags(self, val64: Expr) -> None:
        val64 = aegraph_simplify(val64)
        for fname, bit in FLAG_BITS.items():
            self.flags[fname] = aegraph_simplify(Expr.extract(val64, bit, 1))

    def load_mem(
        self,
        addr: Expr,
        byte_size: int,
        image_reader: Optional[Callable[[int, int], Optional[bytes]]] = None,
    ) -> Expr:
        addr = aegraph_simplify(addr)
        key = (addr, byte_size)
        if key in self.mem_slots:
            return self.mem_slots[key]
        # Match by normalized (base, signed_offset) — including GLQ StorageModel
        # composite stitching across adjacent narrow writes (e.g., two 4B writes -> one 8B read)!
        s_req = _split_base_offset(addr)
        if s_req is not None:
            req_base, req_off = s_req
            # Fast path: single slot fully covers [req_off, req_off + byte_size)
            for (s_addr, s_sz), s_val in self.mem_slots.items():
                s_cur = _split_base_offset(s_addr)
                if s_cur is not None and s_cur[0] == req_base:
                    delta = req_off - s_cur[1]
                    if delta == 0 and s_sz == byte_size:
                        return s_val
                    if 0 <= delta and delta + byte_size <= s_sz:
                        return aegraph_simplify(Expr.extract(s_val, delta * 8, byte_size * 8))
            # Composite stitch path: cover [req_off, req_off + byte_size) from contiguous slots
            if byte_size > 1:
                chunks: List[Expr] = []
                cur_off = req_off
                end_off = req_off + byte_size
                while cur_off < end_off:
                    found_piece: Optional[Tuple[int, Expr]] = None
                    for (s_addr, s_sz), s_val in self.mem_slots.items():
                        s_cur = _split_base_offset(s_addr)
                        if s_cur is not None and s_cur[0] == req_base:
                            if s_cur[1] <= cur_off < s_cur[1] + s_sz:
                                delta = cur_off - s_cur[1]
                                take = min(end_off - cur_off, s_sz - delta)
                                piece = (
                                    s_val
                                    if (delta == 0 and take == s_sz)
                                    else aegraph_simplify(Expr.extract(s_val, delta * 8, take * 8))
                                )
                                found_piece = (take, piece)
                                break
                    if found_piece is None:
                        chunks = []
                        break
                    chunks.append(found_piece[1])
                    cur_off += found_piece[0]
                if chunks:
                    # Little-endian stitch: higher offset is MSBs (`Concat(hi, lo)`)
                    acc = chunks[-1]
                    for p in reversed(chunks[:-1]):
                        acc = Expr.concat(acc, p)
                    return aegraph_simplify(acc)
        # Concrete static read from mapped PE image (e.g. .rdata / .vmp0 bytecode!)
        if isinstance(addr, Const) and image_reader is not None:
            raw = image_reader(addr.value, byte_size)
            if raw is not None and len(raw) == byte_size:
                if self.load_log is not None:
                    self.load_log.append((addr, byte_size, len(self.mem_writes)))
                return Expr.const(int.from_bytes(raw, "little"), byte_size * 8)
        if self.load_log is not None:
            self.load_log.append((addr, byte_size, len(self.mem_writes)))
        # Disjoint stack/global MemorySSA: stack stores never alias non-stack PE/heap reads!
        stores_t = () if _is_stack_addr(addr) else tuple(self.global_stores)
        return Expr.load(addr, byte_size, self.mem_version, stores=stores_t)

    def store_mem(
        self,
        addr: Expr,
        val: Expr,
        byte_size: int,
        ins_ip: int,
        is_init: bool = False,
    ) -> None:
        addr = aegraph_simplify(addr)
        val = aegraph_simplify(val)
        if val.width != byte_size * 8:
            val = aegraph_simplify(
                Expr.unary(
                    UnOp.TRUNC if val.width > byte_size * 8 else UnOp.ZEXT,
                    val,
                    byte_size * 8,
                )
            )
        # Disjoint interval update modeled on GLQ StorageModel:
        # split partially overlapping slots on same base so untouched bytes are preserved!
        s_new = _split_base_offset(addr)
        to_remove = []
        to_add: List[Tuple[Tuple[Expr, int], Expr]] = []
        for (s_addr, s_sz), s_val in self.mem_slots.items():
            if not _addrs_provably_disjoint(addr, byte_size, s_addr, s_sz):
                to_remove.append((s_addr, s_sz))
                s_old = _split_base_offset(s_addr)
                if s_new is not None and s_old is not None and s_new[0] == s_old[0]:
                    n0, n1 = s_new[1], s_new[1] + byte_size
                    o0, o1 = s_old[1], s_old[1] + s_sz
                    # Left remainder [o0, n0)
                    if o0 < n0 < o1:
                        l_sz = n0 - o0
                        l_addr = aegraph_simplify(Expr.binary(BinOp.ADD, s_old[0], Expr.const(o0, 64), 64)) if o0 >= 0 else aegraph_simplify(Expr.binary(BinOp.SUB, s_old[0], Expr.const(-o0, 64), 64))
                        to_add.append(((l_addr, l_sz), aegraph_simplify(Expr.extract(s_val, 0, l_sz * 8))))
                    # Right remainder [n1, o1)
                    if o0 < n1 < o1:
                        r_sz = o1 - n1
                        r_addr = aegraph_simplify(Expr.binary(BinOp.ADD, s_old[0], Expr.const(n1, 64), 64)) if n1 >= 0 else aegraph_simplify(Expr.binary(BinOp.SUB, s_old[0], Expr.const(-n1, 64), 64))
                        to_add.append(((r_addr, r_sz), aegraph_simplify(Expr.extract(s_val, (n1 - o0) * 8, r_sz * 8))))
        for k in to_remove:
            del self.mem_slots[k]
        for k, v in to_add:
            self.mem_slots[k] = v

        # Only non-stack, non-init stores affect the global Theory-of-Arrays memory state!
        if not is_init and not _is_stack_addr(addr):
            if len(self.global_stores) < 64:
                self.global_stores.append((addr, val, byte_size))
            else:
                self.mem_version += 1
                self.global_stores.clear()
        self.mem_slots[(addr, byte_size)] = val
        self.mem_writes.append(MemWrite(addr=addr, value=val, byte_size=byte_size, ins_ip=ins_ip))


def _is_stack_addr(expr: Expr) -> bool:
    """Return True if `expr` provably points into the symbolic/concrete VM stack window."""
    if isinstance(expr, Const):
        return 0x7FFF_EE00_0000 <= expr.value < 0x7FFF_F180_0000
    s = _split_base_offset(expr)
    if s is not None:
        base, off = s
        if base == Expr.var("rsp", 64) or base == Expr.var("__h_rsp", 64):
            return True
        if isinstance(base, Const) and base.value == 0:
            u = off & mask_bits(64)
            return 0x7FFF_EE00_0000 <= u < 0x7FFF_F180_0000
    return False


def _split_base_offset(expr: Expr) -> Optional[Tuple[Expr, int]]:
    """Split `base + const` or `base - const` into `(base, signed_offset)`."""
    if isinstance(expr, Const):
        return (Expr.const(0, expr.width), sign_extend(expr.value, expr.width))
    if isinstance(expr, Binary) and expr.op == BinOp.ADD and isinstance(expr.rhs, Const):
        return (expr.lhs, sign_extend(expr.rhs.value, expr.width))
    if isinstance(expr, Binary) and expr.op == BinOp.SUB and isinstance(expr.rhs, Const):
        return (expr.lhs, -sign_extend(expr.rhs.value, expr.width))
    return (expr, 0)


def _addrs_provably_disjoint(a1: Expr, sz1: int, a2: Expr, sz2: int) -> bool:
    # Concrete stack window is strictly disjoint from non-stack PE / caller-pointer addresses.
    # Soundness guard for HandlerSummaryCache templates: if either address references a
    # parameterized template variable (`__h_*`), NEVER assume `_is_stack_addr` disjointness
    # because `(__h_rsp + __h_rsi + C)` may resolve to the concrete stack window at runtime!
    has_tmpl = any(n.startswith("__h_") for n, _ in (a1.free_vars() | a2.free_vars()))
    if not has_tmpl:
        s1_stk = _is_stack_addr(a1)
        s2_stk = _is_stack_addr(a2)
        if s1_stk != s2_stk:
            return True
    s1 = _split_base_offset(a1)
    s2 = _split_base_offset(a2)
    if s1 is not None and s2 is not None and s1[0] == s2[0]:
        o1, o2 = s1[1], s2[1]
        return (o1 + sz1 <= o2) or (o2 + sz2 <= o1)
    return False


# ============================================================================
# X86-64 Instruction Semantics Lifter
# ============================================================================

_MEM_SIZE_BIT_CACHE: Dict[int, int] = {}


def _operand_bit_width(ins: Instruction, op_idx: int) -> int:
    kind = ins.op_kind(op_idx)
    if kind == OpKind.REGISTER:
        info = _REG_INFO.get(ins.op_register(op_idx))
        return info[2] if info else 64
    if kind == OpKind.MEMORY:
        msz = ins.memory_size
        bw = _MEM_SIZE_BIT_CACHE.get(msz)
        if bw is None:
            sz = MemorySizeInfo(msz).size
            bw = (sz * 8) if sz > 0 else 64
            _MEM_SIZE_BIT_CACHE[msz] = bw
        return bw
    if kind in (OpKind.IMMEDIATE8, OpKind.IMMEDIATE8_2ND):
        return 8
    if kind == OpKind.IMMEDIATE16:
        return 16
    if kind == OpKind.IMMEDIATE32:
        return 32
    if kind == OpKind.IMMEDIATE64:
        return 64
    if kind == OpKind.IMMEDIATE8TO16:
        return 16
    if kind == OpKind.IMMEDIATE8TO32:
        return 32
    if kind in (OpKind.IMMEDIATE8TO64, OpKind.IMMEDIATE32TO64):
        return 64
    return 64


def _effective_addr(ins: Instruction, st: SymbolicState) -> Expr:
    # In iced_x86, RIP-relative addressing already resolves `memory_displacement`
    # to the full absolute effective address (next_ip + disp32).
    if ins.memory_base == Register.RIP:
        return Expr.const(ins.memory_displacement & mask_bits(64), 64)
    parts: List[Expr] = []
    if ins.memory_base != Register.NONE:
        parts.append(st.read_reg(ins.memory_base))
    if ins.memory_index != Register.NONE:
        idx = st.read_reg(ins.memory_index)
        scale = ins.memory_index_scale
        if scale > 1:
            idx = Expr.binary(BinOp.MUL, idx, Expr.const(scale, 64), 64)
        parts.append(idx)
    disp = ins.memory_displacement
    if disp != 0 or not parts:
        parts.append(Expr.const(disp & mask_bits(64), 64))
    acc = parts[0]
    for p in parts[1:]:
        acc = Expr.binary(BinOp.ADD, acc, p, 64)
    return aegraph_simplify(acc)


def _read_op(
    ins: Instruction,
    op_idx: int,
    st: SymbolicState,
    image_reader: Optional[Callable[[int, int], Optional[bytes]]] = None,
    width_hint: Optional[int] = None,
) -> Expr:
    kind = ins.op_kind(op_idx)
    if kind == OpKind.REGISTER:
        return st.read_reg(ins.op_register(op_idx))
    if kind == OpKind.MEMORY:
        bw = _operand_bit_width(ins, op_idx)
        addr = _effective_addr(ins, st)
        return st.load_mem(addr, max(1, bw // 8), image_reader=image_reader)
    if kind in (
        OpKind.IMMEDIATE8, OpKind.IMMEDIATE8_2ND, OpKind.IMMEDIATE16,
        OpKind.IMMEDIATE32, OpKind.IMMEDIATE64, OpKind.IMMEDIATE8TO16,
        OpKind.IMMEDIATE8TO32, OpKind.IMMEDIATE8TO64, OpKind.IMMEDIATE32TO64,
    ):
        bw = width_hint or _operand_bit_width(ins, op_idx)
        val = ins.immediate(op_idx)
        return Expr.const(val & mask_bits(bw), bw)
    return Expr.var(f"unk_op_{ins.ip:x}_{op_idx}", width_hint or 64)


def _write_op(ins: Instruction, op_idx: int, val: Expr, st: SymbolicState) -> None:
    kind = ins.op_kind(op_idx)
    if kind == OpKind.REGISTER:
        st.write_reg(ins.op_register(op_idx), val)
    elif kind == OpKind.MEMORY:
        bw = _operand_bit_width(ins, op_idx)
        addr = _effective_addr(ins, st)
        st.store_mem(addr, val, max(1, bw // 8), ins.ip)


def _set_szp_flags(st: SymbolicState, res: Expr) -> None:
    w = res.width
    st.flags["zf"] = aegraph_simplify(Expr.binary(BinOp.EQ, res, Expr.const(0, w), 1))
    st.flags["sf"] = aegraph_simplify(Expr.extract(res, w - 1, 1))
    # PF: even parity of low 8 bits (rarely live; exact 1-bit XOR chain)
    low8 = Expr.unary(UnOp.TRUNC, res, 8) if w > 8 else res
    p: Expr = Expr.const(1, 1)
    for b in range(min(8, low8.width)):
        p = Expr.binary(BinOp.XOR, p, Expr.extract(low8, b, 1), 1)
    st.flags["pf"] = aegraph_simplify(p)


def eval_condition_code(cc: int, st: SymbolicState) -> Expr:
    cf, zf, sf, of, pf = (
        st.flags["cf"], st.flags["zf"], st.flags["sf"], st.flags["of"], st.flags["pf"]
    )
    not_ = lambda x: aegraph_simplify(Expr.unary(UnOp.BOOL_NOT, x, 1))
    or_ = lambda a, b: aegraph_simplify(Expr.binary(BinOp.OR, a, b, 1))
    xor_ = lambda a, b: aegraph_simplify(Expr.binary(BinOp.XOR, a, b, 1))

    table = {
        ConditionCode.O: of,
        ConditionCode.NO: not_(of),
        ConditionCode.B: cf,
        ConditionCode.AE: not_(cf),
        ConditionCode.E: zf,
        ConditionCode.NE: not_(zf),
        ConditionCode.BE: or_(cf, zf),
        ConditionCode.A: not_(or_(cf, zf)),
        ConditionCode.S: sf,
        ConditionCode.NS: not_(sf),
        ConditionCode.P: pf,
        ConditionCode.NP: not_(pf),
        ConditionCode.L: xor_(sf, of),
        ConditionCode.GE: not_(xor_(sf, of)),
        ConditionCode.LE: or_(zf, xor_(sf, of)),
        ConditionCode.G: not_(or_(zf, xor_(sf, of))),
    }
    return table.get(cc, Expr.var(f"cc_{cc}", 1))


@dataclass
class StepOutcome:
    kind: str  # "fallthrough" | "jump" | "cond_branch" | "ret" | "call" | "indirect_jump" | "unmodeled"
    next_ip: Optional[int] = None
    target_expr: Optional[Expr] = None
    cond_expr: Optional[Expr] = None
    fallthrough_ip: Optional[int] = None


def step_instruction(
    ins: Instruction,
    st: SymbolicState,
    image_reader: Optional[Callable[[int, int], Optional[bytes]]] = None,
) -> StepOutcome:
    """Symbolically execute one x86-64 instruction onto `st`."""
    m = ins.mnemonic
    st.trace_insns.append((ins.ip, format_insn(ins)))

    if m in (Mnemonic.NOP, Mnemonic.FNOP, Mnemonic.ENDBR64, Mnemonic.CLD, Mnemonic.STD):
        if m == Mnemonic.CLD:
            st.flags["df"] = Expr.const(0, 1)
        elif m == Mnemonic.STD:
            st.flags["df"] = Expr.const(1, 1)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.CLC:
        st.flags["cf"] = Expr.const(0, 1)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.STC:
        st.flags["cf"] = Expr.const(1, 1)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.CMC:
        st.flags["cf"] = aegraph_simplify(Expr.unary(UnOp.BOOL_NOT, st.flags["cf"], 1))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.CPUID:
        leaf = st.read_reg(Register.EAX)
        subleaf = st.read_reg(Register.ECX)
        tag = f"leaf{leaf.value:x}" if isinstance(leaf, Const) else f"ip{ins.ip:x}"
        st.write_reg(Register.EAX, Expr.var(f"cpuid_{tag}_eax", 32))
        st.write_reg(Register.EBX, Expr.var(f"cpuid_{tag}_ebx", 32))
        st.write_reg(Register.ECX, Expr.var(f"cpuid_{tag}_ecx", 32))
        st.write_reg(Register.EDX, Expr.var(f"cpuid_{tag}_edx", 32))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.RDTSC:
        st.write_reg(Register.EAX, Expr.var(f"rdtsc_{ins.ip:x}_lo", 32))
        st.write_reg(Register.EDX, Expr.var(f"rdtsc_{ins.ip:x}_hi", 32))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.MOV:
        w = _operand_bit_width(ins, 0)
        val = _read_op(ins, 1, st, image_reader, width_hint=w)
        _write_op(ins, 0, val, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.MOVZX, Mnemonic.MOVSX, Mnemonic.MOVSXD):
        dst_w = _operand_bit_width(ins, 0)
        src_val = _read_op(ins, 1, st, image_reader)
        ext_op = UnOp.ZEXT if m == Mnemonic.MOVZX else UnOp.SEXT
        _write_op(ins, 0, Expr.unary(ext_op, src_val, dst_w), st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.LEA:
        dst_w = _operand_bit_width(ins, 0)
        ea = _effective_addr(ins, st)
        if dst_w < 64:
            ea = Expr.unary(UnOp.TRUNC, ea, dst_w)
        _write_op(ins, 0, ea, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.XCHG:
        w = _operand_bit_width(ins, 0)
        ea = _effective_addr(ins, st) if (ins.op_kind(0) == OpKind.MEMORY or ins.op_kind(1) == OpKind.MEMORY) else None
        a = st.load_mem(ea, w // 8, image_reader=image_reader) if ins.op_kind(0) == OpKind.MEMORY else _read_op(ins, 0, st, image_reader, width_hint=w)
        b = st.load_mem(ea, w // 8, image_reader=image_reader) if ins.op_kind(1) == OpKind.MEMORY else _read_op(ins, 1, st, image_reader, width_hint=w)
        if ins.op_kind(0) == OpKind.MEMORY:
            st.store_mem(ea, b, w // 8, ins.ip)
        else:
            _write_op(ins, 0, b, st)
        if ins.op_kind(1) == OpKind.MEMORY:
            st.store_mem(ea, a, w // 8, ins.ip)
        else:
            _write_op(ins, 1, a, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.XADD:
        w = _operand_bit_width(ins, 0)
        ea0 = _effective_addr(ins, st) if ins.op_kind(0) == OpKind.MEMORY else None
        a = st.load_mem(ea0, w // 8, image_reader=image_reader) if ea0 is not None else _read_op(ins, 0, st, image_reader, width_hint=w)
        b = _read_op(ins, 1, st, image_reader, width_hint=w)
        res = aegraph_simplify(Expr.binary(BinOp.ADD, a, b, w))
        st.flags["cf"] = aegraph_simplify(Expr.binary(BinOp.CARRY_ADD, a, b, 1))
        st.flags["of"] = aegraph_simplify(Expr.binary(BinOp.OF_ADD, a, b, 1))
        _set_szp_flags(st, res)
        _write_op(ins, 1, a, st)
        if ea0 is not None:
            st.store_mem(ea0, res, w // 8, ins.ip)
        else:
            _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.CBW:
        st.write_reg(Register.AX, Expr.unary(UnOp.SEXT, st.read_reg(Register.AL), 16))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.CWD:
        ax = st.read_reg(Register.AX)
        s = Expr.unary(UnOp.SEXT, ax, 32)
        st.write_reg(Register.DX, Expr.extract(s, 16, 16))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.LAHF:
        # AH = SF:ZF:0:AF:0:PF:1:CF
        rf = st.pack_rflags()
        st.write_reg(Register.AH, Expr.unary(UnOp.TRUNC, rf, 8))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.SAHF:
        ah = st.read_reg(Register.AH)
        st.flags["cf"] = aegraph_simplify(Expr.extract(ah, 0, 1))
        st.flags["pf"] = aegraph_simplify(Expr.extract(ah, 2, 1))
        st.flags["af"] = aegraph_simplify(Expr.extract(ah, 4, 1))
        st.flags["zf"] = aegraph_simplify(Expr.extract(ah, 6, 1))
        st.flags["sf"] = aegraph_simplify(Expr.extract(ah, 7, 1))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.BSWAP:
        a = _read_op(ins, 0, st, image_reader)
        _write_op(ins, 0, Expr.unary(UnOp.BSWAP, a, a.width), st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.CDQ:
        eax = st.read_reg(Register.EAX)
        s = Expr.unary(UnOp.SEXT, eax, 64)
        st.write_reg(Register.EDX, Expr.extract(s, 32, 32))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.CDQE:
        st.write_reg(Register.RAX, Expr.unary(UnOp.SEXT, st.read_reg(Register.EAX), 64))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.CQO:
        rax = st.read_reg(Register.RAX)
        sign = Expr.extract(rax, 63, 1)
        st.write_reg(Register.RDX, Expr.unary(UnOp.SEXT, sign, 64))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.CWDE:
        st.write_reg(Register.EAX, Expr.unary(UnOp.SEXT, st.read_reg(Register.AX), 32))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Stack operations
    if m == Mnemonic.PUSH:
        val = _read_op(ins, 0, st, image_reader, width_hint=64)
        if val.width < 64:
            # 64-bit push of imm8/imm32 sign-extends to 64 bits
            val = Expr.unary(UnOp.SEXT, val, 64)
        new_rsp = aegraph_simplify(Expr.binary(BinOp.SUB, st.regs["rsp"], Expr.const(8, 64), 64))
        st.regs["rsp"] = new_rsp
        st.store_mem(new_rsp, val, 8, ins.ip)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.POP:
        old_rsp = st.regs["rsp"]
        val = st.load_mem(old_rsp, 8, image_reader=image_reader)
        st.regs["rsp"] = aegraph_simplify(Expr.binary(BinOp.ADD, old_rsp, Expr.const(8, 64), 64))
        _write_op(ins, 0, val, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.PUSHFQ:
        new_rsp = aegraph_simplify(Expr.binary(BinOp.SUB, st.regs["rsp"], Expr.const(8, 64), 64))
        st.regs["rsp"] = new_rsp
        st.store_mem(new_rsp, st.pack_rflags(), 8, ins.ip)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.POPFQ:
        old_rsp = st.regs["rsp"]
        val = st.load_mem(old_rsp, 8, image_reader=image_reader)
        st.regs["rsp"] = aegraph_simplify(Expr.binary(BinOp.ADD, old_rsp, Expr.const(8, 64), 64))
        st.unpack_rflags(val)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Arithmetic & Logic
    if m in (Mnemonic.ADD, Mnemonic.SUB, Mnemonic.CMP, Mnemonic.ADC, Mnemonic.SBB):
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        b = _read_op(ins, 1, st, image_reader, width_hint=w)
        if b.width < w:
            b = Expr.unary(UnOp.SEXT, b, w)
        if m == Mnemonic.ADD:
            res = aegraph_simplify(Expr.binary(BinOp.ADD, a, b, w))
            st.flags["cf"] = aegraph_simplify(Expr.binary(BinOp.CARRY_ADD, a, b, 1))
            st.flags["of"] = aegraph_simplify(Expr.binary(BinOp.OF_ADD, a, b, 1))
            _set_szp_flags(st, res)
            _write_op(ins, 0, res, st)
        elif m == Mnemonic.ADC:
            cf_ext = Expr.unary(UnOp.ZEXT, st.flags["cf"], w)
            res = aegraph_simplify(Expr.binary(BinOp.ADD, Expr.binary(BinOp.ADD, a, b, w), cf_ext, w))
            s_wide = Expr.binary(
                BinOp.ADD,
                Expr.binary(BinOp.ADD, Expr.unary(UnOp.ZEXT, a, w + 1), Expr.unary(UnOp.ZEXT, b, w + 1), w + 1),
                Expr.unary(UnOp.ZEXT, st.flags["cf"], w + 1),
                w + 1,
            )
            st.flags["cf"] = aegraph_simplify(Expr.extract(s_wide, w, 1))
            sa = Expr.extract(a, w - 1, 1)
            sb = Expr.extract(b, w - 1, 1)
            sr = Expr.extract(res, w - 1, 1)
            st.flags["of"] = aegraph_simplify(
                Expr.binary(BinOp.AND, Expr.binary(BinOp.EQ, sa, sb, 1), Expr.binary(BinOp.NE, sr, sa, 1), 1)
            )
            _set_szp_flags(st, res)
            _write_op(ins, 0, res, st)
        elif m in (Mnemonic.SUB, Mnemonic.CMP):
            res = aegraph_simplify(Expr.binary(BinOp.SUB, a, b, w))
            st.flags["cf"] = aegraph_simplify(Expr.binary(BinOp.BORROW_SUB, a, b, 1))
            st.flags["of"] = aegraph_simplify(Expr.binary(BinOp.OF_SUB, a, b, 1))
            _set_szp_flags(st, res)
            if m == Mnemonic.SUB:
                _write_op(ins, 0, res, st)
        elif m == Mnemonic.SBB:
            cf_ext = Expr.unary(UnOp.ZEXT, st.flags["cf"], w)
            res = aegraph_simplify(Expr.binary(BinOp.SUB, Expr.binary(BinOp.SUB, a, b, w), cf_ext, w))
            st.flags["cf"] = aegraph_simplify(
                Expr.binary(
                    BinOp.ULT,
                    Expr.unary(UnOp.ZEXT, a, w + 1),
                    Expr.binary(BinOp.ADD, Expr.unary(UnOp.ZEXT, b, w + 1), Expr.unary(UnOp.ZEXT, st.flags["cf"], w + 1), w + 1),
                    1,
                )
            )
            sa = Expr.extract(a, w - 1, 1)
            sb = Expr.extract(b, w - 1, 1)
            sr = Expr.extract(res, w - 1, 1)
            st.flags["of"] = aegraph_simplify(
                Expr.binary(BinOp.AND, Expr.binary(BinOp.NE, sa, sb, 1), Expr.binary(BinOp.NE, sr, sa, 1), 1)
            )
            _set_szp_flags(st, res)
            _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.INC, Mnemonic.DEC):
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        one = Expr.const(1, w)
        if m == Mnemonic.INC:
            res = aegraph_simplify(Expr.binary(BinOp.ADD, a, one, w))
            st.flags["of"] = aegraph_simplify(Expr.binary(BinOp.OF_ADD, a, one, 1))
        else:
            res = aegraph_simplify(Expr.binary(BinOp.SUB, a, one, w))
            st.flags["of"] = aegraph_simplify(Expr.binary(BinOp.OF_SUB, a, one, 1))
        _set_szp_flags(st, res)
        _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.AND, Mnemonic.OR, Mnemonic.XOR, Mnemonic.TEST):
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        b = _read_op(ins, 1, st, image_reader, width_hint=w)
        if b.width < w:
            b = Expr.unary(UnOp.SEXT, b, w)
        bop = {
            Mnemonic.AND: BinOp.AND,
            Mnemonic.TEST: BinOp.AND,
            Mnemonic.OR: BinOp.OR,
            Mnemonic.XOR: BinOp.XOR,
        }[m]
        res = aegraph_simplify(Expr.binary(bop, a, b, w))
        st.flags["cf"] = Expr.const(0, 1)
        st.flags["of"] = Expr.const(0, 1)
        _set_szp_flags(st, res)
        if m != Mnemonic.TEST:
            _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.NOT:
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        _write_op(ins, 0, Expr.unary(UnOp.NOT, a, w), st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.NEG:
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        res = aegraph_simplify(Expr.unary(UnOp.NEG, a, w))
        st.flags["cf"] = aegraph_simplify(Expr.binary(BinOp.NE, a, Expr.const(0, w), 1))
        st.flags["of"] = aegraph_simplify(Expr.binary(BinOp.EQ, a, Expr.const(1 << (w - 1), w), 1))
        _set_szp_flags(st, res)
        _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.SHL, Mnemonic.SAL, Mnemonic.SHR, Mnemonic.SAR, Mnemonic.ROL, Mnemonic.ROR):
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        cnt = _read_op(ins, 1, st, image_reader, width_hint=8)
        mask_c = 63 if w == 64 else 31
        if isinstance(cnt, Const):
            eff = cnt.value & mask_c
            if eff == 0:
                return StepOutcome("fallthrough", next_ip=ins.next_ip)
            if m in (Mnemonic.SHL, Mnemonic.SAL):
                res = (
                    aegraph_simplify(Expr.binary(BinOp.SHL, a, Expr.const(eff, w), w))
                    if eff < w
                    else Expr.const(0, w)
                )
                cf = (
                    aegraph_simplify(Expr.extract(a, w - eff, 1))
                    if 1 <= eff <= w
                    else Expr.const(0, 1)
                )
                st.flags["cf"] = cf
                if eff == 1:
                    st.flags["of"] = aegraph_simplify(
                        Expr.binary(BinOp.XOR, Expr.extract(res, w - 1, 1), cf, 1)
                    )
                _set_szp_flags(st, res)
            elif m == Mnemonic.SHR:
                res = (
                    aegraph_simplify(Expr.binary(BinOp.LSHR, a, Expr.const(eff, w), w))
                    if eff < w
                    else Expr.const(0, w)
                )
                cf = (
                    aegraph_simplify(Expr.extract(a, eff - 1, 1))
                    if 1 <= eff <= w
                    else Expr.const(0, 1)
                )
                st.flags["cf"] = cf
                if eff == 1:
                    st.flags["of"] = aegraph_simplify(Expr.extract(a, w - 1, 1))
                _set_szp_flags(st, res)
            elif m == Mnemonic.SAR:
                sh_eff = min(eff, w - 1)
                res = aegraph_simplify(Expr.binary(BinOp.ASHR, a, Expr.const(sh_eff, w), w))
                cf = (
                    aegraph_simplify(Expr.extract(a, eff - 1, 1))
                    if 1 <= eff <= w
                    else aegraph_simplify(Expr.extract(a, w - 1, 1))
                )
                st.flags["cf"] = cf
                if eff == 1:
                    st.flags["of"] = Expr.const(0, 1)
                _set_szp_flags(st, res)
            elif m == Mnemonic.ROL:
                r_mod = eff % w
                res = (
                    aegraph_simplify(Expr.binary(BinOp.ROL, a, Expr.const(r_mod, w), w))
                    if r_mod
                    else a
                )
                cf = aegraph_simplify(Expr.extract(res, 0, 1))
                st.flags["cf"] = cf
                st.flags["of"] = aegraph_simplify(
                    Expr.binary(BinOp.XOR, Expr.extract(res, w - 1, 1), cf, 1)
                )
            else:  # ROR
                r_mod = eff % w
                res = (
                    aegraph_simplify(Expr.binary(BinOp.ROR, a, Expr.const(r_mod, w), w))
                    if r_mod
                    else a
                )
                cf = aegraph_simplify(Expr.extract(res, w - 1, 1))
                st.flags["cf"] = cf
                st.flags["of"] = aegraph_simplify(
                    Expr.binary(BinOp.XOR, cf, Expr.extract(res, w - 2, 1), 1)
                )
            _write_op(ins, 0, res, st)
            return StepOutcome("fallthrough", next_ip=ins.next_ip)
        if cnt.width < w:
            cnt = Expr.unary(UnOp.ZEXT, cnt, w)
        bop = {
            Mnemonic.SHL: BinOp.SHL,
            Mnemonic.SAL: BinOp.SHL,
            Mnemonic.SHR: BinOp.LSHR,
            Mnemonic.SAR: BinOp.ASHR,
            Mnemonic.ROL: BinOp.ROL,
            Mnemonic.ROR: BinOp.ROR,
        }[m]
        res = aegraph_simplify(Expr.binary(bop, a, cnt, w))
        if m in (Mnemonic.SHL, Mnemonic.SAL, Mnemonic.SHR, Mnemonic.SAR):
            _set_szp_flags(st, res)
        _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.RCL, Mnemonic.RCR):
        w = _operand_bit_width(ins, 0)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        cnt = _read_op(ins, 1, st, image_reader, width_hint=8)
        # Rotate through carry across (w+1)-bit value [CF : a]
        if isinstance(cnt, Const):
            mask_c = 63 if w == 64 else 31
            eff = (cnt.value & mask_c) % (w + 1)
            if eff == 0:
                return StepOutcome("fallthrough", next_ip=ins.next_ip)
            wide = Expr.concat(st.flags["cf"], a)
            if m == Mnemonic.RCL:
                rot = Expr.binary(BinOp.ROL, wide, Expr.const(eff, w + 1), w + 1)
            else:
                rot = Expr.binary(BinOp.ROR, wide, Expr.const(eff, w + 1), w + 1)
            st.flags["cf"] = aegraph_simplify(Expr.extract(rot, w, 1))
            _write_op(ins, 0, aegraph_simplify(Expr.extract(rot, 0, w)), st)
        else:
            # Symbolic count: represent conservatively with fresh symbol if live
            _write_op(ins, 0, Expr.var(f"{m}_{ins.ip:x}", w), st)
            st.flags["cf"] = Expr.var(f"{m}_cf_{ins.ip:x}", 1)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.SHLD, Mnemonic.SHRD):
        w = _operand_bit_width(ins, 0)
        dst = _read_op(ins, 0, st, image_reader, width_hint=w)
        src = _read_op(ins, 1, st, image_reader, width_hint=w)
        cnt = _read_op(ins, 2, st, image_reader, width_hint=8)
        mask_c = 63 if w == 64 else 31
        if isinstance(cnt, Const):
            eff = cnt.value & mask_c
            if eff == 0:
                return StepOutcome("fallthrough", next_ip=ins.next_ip)
            if eff < w:
                if m == Mnemonic.SHLD:
                    wide = Expr.concat(dst, src)
                    shifted = Expr.binary(BinOp.SHL, wide, Expr.const(eff, 2 * w), 2 * w)
                    res = aegraph_simplify(Expr.extract(shifted, w, w))
                else:
                    wide = Expr.concat(src, dst)
                    shifted = Expr.binary(BinOp.LSHR, wide, Expr.const(eff, 2 * w), 2 * w)
                    res = aegraph_simplify(Expr.extract(shifted, 0, w))
                _set_szp_flags(st, res)
                _write_op(ins, 0, res, st)
                return StepOutcome("fallthrough", next_ip=ins.next_ip)
        # Non-constant or eff >= w (undefined for 16-bit in x86; preserve exactness for 32/64)
        cnt_m = aegraph_simplify(Expr.binary(BinOp.AND, Expr.unary(UnOp.ZEXT, cnt, 2 * w), Expr.const(mask_c, 2 * w), 2 * w))
        if m == Mnemonic.SHLD:
            wide = Expr.concat(dst, src)
            shifted = Expr.binary(BinOp.SHL, wide, cnt_m, 2 * w)
            res = aegraph_simplify(Expr.extract(shifted, w, w))
        else:
            wide = Expr.concat(src, dst)
            shifted = Expr.binary(BinOp.LSHR, wide, cnt_m, 2 * w)
            res = aegraph_simplify(Expr.extract(shifted, 0, w))
        _set_szp_flags(st, res)
        _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.BSF, Mnemonic.BSR):
        w = _operand_bit_width(ins, 0)
        src = _read_op(ins, 1, st, image_reader, width_hint=w)
        st.flags["zf"] = aegraph_simplify(Expr.binary(BinOp.EQ, src, Expr.const(0, w), 1))
        if isinstance(src, Const) and src.value != 0:
            v = src.value & mask_bits(w)
            idx = (v & -v).bit_length() - 1 if m == Mnemonic.BSF else v.bit_length() - 1
            _write_op(ins, 0, Expr.const(idx, w), st)
        else:
            _write_op(ins, 0, Expr.var(f"{m}_{ins.ip:x}", w), st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.IMUL:
        if ins.op_count == 2:
            w = _operand_bit_width(ins, 0)
            a = _read_op(ins, 0, st, image_reader, width_hint=w)
            b = _read_op(ins, 1, st, image_reader, width_hint=w)
            _write_op(ins, 0, Expr.binary(BinOp.MUL, a, b, w), st)
        elif ins.op_count == 3:
            w = _operand_bit_width(ins, 0)
            a = _read_op(ins, 1, st, image_reader, width_hint=w)
            b = _read_op(ins, 2, st, image_reader, width_hint=w)
            if b.width < w:
                b = Expr.unary(UnOp.SEXT, b, w)
            _write_op(ins, 0, Expr.binary(BinOp.MUL, a, b, w), st)
        elif ins.op_count == 1:
            w = _operand_bit_width(ins, 0)
            b = _read_op(ins, 0, st, image_reader, width_hint=w)
            if w == 64:
                a = st.regs["rax"]
                st.regs["rax"] = aegraph_simplify(Expr.binary(BinOp.MUL, a, b, 64))
                st.regs["rdx"] = aegraph_simplify(Expr.binary(BinOp.MUL_HI_S, a, b, 64))
            elif w == 32:
                a = st.read_reg(Register.EAX)
                st.write_reg(Register.EAX, Expr.binary(BinOp.MUL, a, b, 32))
                st.write_reg(Register.EDX, Expr.binary(BinOp.MUL_HI_S, a, b, 32))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.MUL:
        w = _operand_bit_width(ins, 0)
        b = _read_op(ins, 0, st, image_reader, width_hint=w)
        if w == 64:
            a = st.regs["rax"]
            st.regs["rax"] = aegraph_simplify(Expr.binary(BinOp.MUL, a, b, 64))
            st.regs["rdx"] = aegraph_simplify(Expr.binary(BinOp.MUL_HI_U, a, b, 64))
        elif w == 32:
            a = st.read_reg(Register.EAX)
            st.write_reg(Register.EAX, Expr.binary(BinOp.MUL, a, b, 32))
            st.write_reg(Register.EDX, Expr.binary(BinOp.MUL_HI_U, a, b, 32))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.DIV, Mnemonic.IDIV):
        w = _operand_bit_width(ins, 0)
        divisor = _read_op(ins, 0, st, image_reader, width_hint=w)
        div_op = BinOp.UDIV if m == Mnemonic.DIV else BinOp.SDIV
        rem_op = BinOp.UREM if m == Mnemonic.DIV else BinOp.SREM
        if w == 32:
            lo = st.read_reg(Register.EAX)
            hi = st.read_reg(Register.EDX)
            if isinstance(hi, Const) and hi.value == 0 and m == Mnemonic.DIV:
                st.write_reg(Register.EAX, Expr.binary(div_op, lo, divisor, 32))
                st.write_reg(Register.EDX, Expr.binary(rem_op, lo, divisor, 32))
            else:
                wide = Expr.concat(hi, lo)
                d_wide = Expr.unary(UnOp.ZEXT if m == Mnemonic.DIV else UnOp.SEXT, divisor, 64)
                st.write_reg(Register.EAX, Expr.unary(UnOp.TRUNC, Expr.binary(div_op, wide, d_wide, 64), 32))
                st.write_reg(Register.EDX, Expr.unary(UnOp.TRUNC, Expr.binary(rem_op, wide, d_wide, 64), 32))
        elif w == 64:
            lo = st.regs["rax"]
            hi = st.regs["rdx"]
            if isinstance(hi, Const) and hi.value == 0 and m == Mnemonic.DIV:
                st.regs["rax"] = aegraph_simplify(Expr.binary(div_op, lo, divisor, 64))
                st.regs["rdx"] = aegraph_simplify(Expr.binary(rem_op, lo, divisor, 64))
            else:
                wide = Expr.concat(hi, lo)
                d_wide = Expr.unary(UnOp.ZEXT if m == Mnemonic.DIV else UnOp.SEXT, divisor, 128)
                st.regs["rax"] = aegraph_simplify(Expr.unary(UnOp.TRUNC, Expr.binary(div_op, wide, d_wide, 128), 64))
                st.regs["rdx"] = aegraph_simplify(Expr.unary(UnOp.TRUNC, Expr.binary(rem_op, wide, d_wide, 128), 64))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Conditional moves & SETcc
    if ins.condition_code != ConditionCode.NONE:
        cond = eval_condition_code(ins.condition_code, st)
        name = str(m)
        if ins.flow_control == FlowControl.CONDITIONAL_BRANCH:
            target = ins.near_branch_target
            return StepOutcome(
                "cond_branch",
                next_ip=target,
                cond_expr=cond,
                fallthrough_ip=ins.next_ip,
            )
        if ins.op_count == 1:  # SETcc
            _write_op(ins, 0, Expr.unary(UnOp.ZEXT, cond, 8), st)
            return StepOutcome("fallthrough", next_ip=ins.next_ip)
        if ins.op_count == 2:  # CMOVcc
            w = _operand_bit_width(ins, 0)
            old = _read_op(ins, 0, st, image_reader, width_hint=w)
            src = _read_op(ins, 1, st, image_reader, width_hint=w)
            _write_op(ins, 0, Expr.ite(cond, src, old), st)
            return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.BT, Mnemonic.BTC, Mnemonic.BTR, Mnemonic.BTS):
        w = _operand_bit_width(ins, 0)
        bit_idx = _read_op(ins, 1, st, image_reader, width_hint=w)
        if bit_idx.width < w:
            bit_idx = Expr.unary(UnOp.ZEXT, bit_idx, w)
        # For register destination (or imm8 bit index), x86 masks bit_idx modulo operand width `w`!
        # For memory destination with register bit_idx, x86 adds signed `(bit_idx >> log2(w)) * (w // 8)` to EA.
        if ins.op_kind(0) == OpKind.MEMORY and ins.op_kind(1) == OpKind.REGISTER and isinstance(bit_idx, Const):
            signed_idx = sign_extend(bit_idx.value, w)
            word_delta = signed_idx // w
            mod_idx = signed_idx - word_delta * w
            ea = aegraph_simplify(
                Expr.binary(BinOp.ADD, _effective_addr(ins, st), Expr.const(word_delta * (w // 8), 64), 64)
            )
            a = st.load_mem(ea, w // 8, image_reader=image_reader)
            bit_mod = Expr.const(mod_idx, w)
            st.flags["cf"] = aegraph_simplify(Expr.extract(a, mod_idx, 1))
            mask1 = Expr.const(1 << mod_idx, w)
            if m == Mnemonic.BTC:
                st.store_mem(ea, Expr.binary(BinOp.XOR, a, mask1, w), w // 8, ins.ip)
            elif m == Mnemonic.BTR:
                st.store_mem(ea, Expr.binary(BinOp.AND, a, Expr.const(mask_bits(w) ^ (1 << mod_idx), w), w), w // 8, ins.ip)
            elif m == Mnemonic.BTS:
                st.store_mem(ea, Expr.binary(BinOp.OR, a, mask1, w), w // 8, ins.ip)
            return StepOutcome("fallthrough", next_ip=ins.next_ip)
        a = _read_op(ins, 0, st, image_reader, width_hint=w)
        bit_mod = aegraph_simplify(Expr.binary(BinOp.AND, bit_idx, Expr.const(w - 1, w), w))
        bit_val = Expr.unary(UnOp.TRUNC, Expr.binary(BinOp.LSHR, a, bit_mod, w), 1)
        st.flags["cf"] = aegraph_simplify(bit_val)
        mask1 = aegraph_simplify(Expr.binary(BinOp.SHL, Expr.const(1, w), bit_mod, w))
        if m == Mnemonic.BTC:
            _write_op(ins, 0, Expr.binary(BinOp.XOR, a, mask1, w), st)
        elif m == Mnemonic.BTR:
            _write_op(ins, 0, Expr.binary(BinOp.AND, a, Expr.unary(UnOp.NOT, mask1, w), w), st)
        elif m == Mnemonic.BTS:
            _write_op(ins, 0, Expr.binary(BinOp.OR, a, mask1, w), st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Control Flow
    if m == Mnemonic.JMP:
        if ins.flow_control == FlowControl.UNCONDITIONAL_BRANCH:
            return StepOutcome("jump", next_ip=ins.near_branch_target)
        tgt = _read_op(ins, 0, st, image_reader, width_hint=64)
        tgt = aegraph_simplify(tgt)
        if isinstance(tgt, Const):
            return StepOutcome("jump", next_ip=tgt.value)
        return StepOutcome("indirect_jump", target_expr=tgt)

    if m == Mnemonic.RET:
        old_rsp = st.regs["rsp"]
        ret_addr = aegraph_simplify(st.load_mem(old_rsp, 8, image_reader=image_reader))
        extra = ins.immediate(0) if ins.op_count > 0 else 0
        st.regs["rsp"] = aegraph_simplify(
            Expr.binary(BinOp.ADD, old_rsp, Expr.const(8 + extra, 64), 64)
        )
        if isinstance(ret_addr, Const):
            # Obfuscated `push target; ret [imm16]` jump!
            return StepOutcome("jump", next_ip=ret_addr.value)
        return StepOutcome("ret", target_expr=ret_addr)

    if m == Mnemonic.CALL:
        new_rsp = aegraph_simplify(Expr.binary(BinOp.SUB, st.regs["rsp"], Expr.const(8, 64), 64))
        st.regs["rsp"] = new_rsp
        st.store_mem(new_rsp, Expr.const(ins.next_ip, 64), 8, ins.ip)
        if ins.flow_control == FlowControl.CALL:
            return StepOutcome("call", next_ip=ins.near_branch_target, fallthrough_ip=ins.next_ip)
        tgt = aegraph_simplify(_read_op(ins, 0, st, image_reader, width_hint=64))
        return StepOutcome("call", target_expr=tgt, fallthrough_ip=ins.next_ip)

    sse_out = _step_sse_instruction(ins, st, image_reader)
    if sse_out is not None:
        return sse_out

    st.unmodeled.append((ins.ip, format_insn(ins)))
    return StepOutcome("unmodeled", next_ip=ins.next_ip)


def _lane_extract(v: Expr, lane: int, width: int) -> Expr:
    return aegraph_simplify(Expr.extract(v, lane * width, width))


def _pack_lanes(lanes: Sequence[Expr]) -> Expr:
    acc = lanes[-1]
    for elem in reversed(lanes[:-1]):
        acc = Expr.concat(acc, elem)
    return aegraph_simplify(acc)


def _read_xmm_or_mem(
    ins: Instruction,
    op_idx: int,
    st: SymbolicState,
    image_reader: Optional[Callable[[int, int], Optional[bytes]]],
    byte_size: int,
) -> Expr:
    kind = ins.op_kind(op_idx)
    if kind == OpKind.REGISTER:
        v = st.read_reg(ins.op_register(op_idx))
        if v.width == byte_size * 8:
            return v
        if v.width > byte_size * 8:
            return aegraph_simplify(Expr.unary(UnOp.TRUNC, v, byte_size * 8))
        return aegraph_simplify(Expr.unary(UnOp.ZEXT, v, byte_size * 8))
    ea = _effective_addr(ins, st)
    return st.load_mem(ea, byte_size, image_reader=image_reader)


def _step_sse_instruction(
    ins: Instruction,
    st: SymbolicState,
    image_reader: Optional[Callable[[int, int], Optional[bytes]]],
) -> Optional[StepOutcome]:
    """Lift SSE / SSE2 / AVX-128 instructions into bit-exact 128-bit & IEEE-754 IR."""
    m = ins.mnemonic

    # Control / fence / zero-upper no-ops on 128-bit XMM state
    if m in (
        Mnemonic.VZEROUPPER, Mnemonic.VZEROALL, Mnemonic.LFENCE, Mnemonic.SFENCE,
        Mnemonic.MFENCE, Mnemonic.PAUSE, Mnemonic.PREFETCHT0, Mnemonic.PREFETCHT1,
        Mnemonic.PREFETCHT2, Mnemonic.PREFETCHNTA, Mnemonic.LDMXCSR,
    ):
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.STMXCSR:
        if ins.op_kind(0) == OpKind.MEMORY:
            st.store_mem(_effective_addr(ins, st), Expr.const(0x1F80, 32), 4, ins.ip)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # 128-bit aligned/unaligned vector moves
    if m in (
        Mnemonic.MOVUPS, Mnemonic.MOVAPS, Mnemonic.MOVDQU, Mnemonic.MOVDQA, Mnemonic.LDDQU,
        Mnemonic.VMOVUPS, Mnemonic.VMOVAPS, Mnemonic.VMOVDQU, Mnemonic.VMOVDQA,
    ):
        if _operand_bit_width(ins, 0) != 128:
            return None
        val = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        if ins.op_kind(0) == OpKind.REGISTER:
            st.write_reg(ins.op_register(0), val)
        else:
            st.store_mem(_effective_addr(ins, st), val, 16, ins.ip)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Scalar float moves (MOVSS / MOVSD)
    if m in (Mnemonic.MOVSS, Mnemonic.MOVSD):
        sz = 4 if m == Mnemonic.MOVSS else 8
        bw = sz * 8
        if ins.op_kind(0) == OpKind.MEMORY:
            src_lo = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
            st.store_mem(_effective_addr(ins, st), src_lo, sz, ins.ip)
        elif ins.op_kind(1) == OpKind.MEMORY:
            src_lo = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
            st.write_reg(ins.op_register(0), Expr.unary(UnOp.ZEXT, src_lo, 128))
        else:
            dst_full = st.read_reg(ins.op_register(0))
            src_lo = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
            hi = Expr.extract(dst_full, bw, 128 - bw)
            st.write_reg(ins.op_register(0), Expr.concat(hi, src_lo))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # MOVQ / MOVD between XMM, GPR, and memory
    if m in (Mnemonic.MOVQ, Mnemonic.MOVD, Mnemonic.VMOVQ, Mnemonic.VMOVD):
        sz = 8 if m in (Mnemonic.MOVQ, Mnemonic.VMOVQ) else 4
        src_val = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
        if ins.op_kind(0) == OpKind.MEMORY:
            st.store_mem(_effective_addr(ins, st), src_val, sz, ins.ip)
        else:
            dst_reg = ins.op_register(0)
            info = _REG_INFO.get(dst_reg)
            if info and info[2] == 128:
                st.write_reg(dst_reg, Expr.unary(UnOp.ZEXT, src_val, 128))
            else:
                st.write_reg(dst_reg, src_val)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Half-vector moves: MOVHLPS / MOVLHPS / MOVLPS / MOVLPD / MOVHPS / MOVHPD / MOVDDUP
    if m == Mnemonic.MOVHLPS:
        dst = st.read_reg(ins.op_register(0))
        src = st.read_reg(ins.op_register(1))
        st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, 64, 64), Expr.extract(src, 64, 64)))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.MOVLHPS:
        dst = st.read_reg(ins.op_register(0))
        src = st.read_reg(ins.op_register(1))
        st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(src, 0, 64), Expr.extract(dst, 0, 64)))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.MOVLPS, Mnemonic.MOVLPD):
        if ins.op_kind(0) == OpKind.MEMORY:
            st.store_mem(_effective_addr(ins, st), _read_xmm_or_mem(ins, 1, st, image_reader, 8), 8, ins.ip)
        else:
            dst = st.read_reg(ins.op_register(0))
            lo64 = _read_xmm_or_mem(ins, 1, st, image_reader, 8)
            st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, 64, 64), lo64))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.MOVHPS, Mnemonic.MOVHPD):
        if ins.op_kind(0) == OpKind.MEMORY:
            src = st.read_reg(ins.op_register(1))
            st.store_mem(_effective_addr(ins, st), Expr.extract(src, 64, 64), 8, ins.ip)
        else:
            dst = st.read_reg(ins.op_register(0))
            hi64 = _read_xmm_or_mem(ins, 1, st, image_reader, 8)
            st.write_reg(ins.op_register(0), Expr.concat(hi64, Expr.extract(dst, 0, 64)))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.MOVDDUP:
        lo64 = _read_xmm_or_mem(ins, 1, st, image_reader, 8)
        st.write_reg(ins.op_register(0), Expr.concat(lo64, lo64))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Shuffles & Unpacks
    if m == Mnemonic.SHUFPS:
        dst = st.read_reg(ins.op_register(0))
        src = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        imm = ins.immediate(2) & 0xFF
        lanes = [
            _lane_extract(dst, imm & 3, 32),
            _lane_extract(dst, (imm >> 2) & 3, 32),
            _lane_extract(src, (imm >> 4) & 3, 32),
            _lane_extract(src, (imm >> 6) & 3, 32),
        ]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.SHUFPD:
        dst = st.read_reg(ins.op_register(0))
        src = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        imm = ins.immediate(2) & 0xFF
        lanes = [_lane_extract(dst, imm & 1, 64), _lane_extract(src, (imm >> 1) & 1, 64)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m == Mnemonic.PSHUFD:
        src = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        imm = ins.immediate(2) & 0xFF
        lanes = [_lane_extract(src, (imm >> (2 * i)) & 3, 32) for i in range(4)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.UNPCKLPS, Mnemonic.PUNPCKLDQ):
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        lanes = [_lane_extract(a, 0, 32), _lane_extract(b, 0, 32), _lane_extract(a, 1, 32), _lane_extract(b, 1, 32)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.UNPCKHPS, Mnemonic.PUNPCKHDQ):
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        lanes = [_lane_extract(a, 2, 32), _lane_extract(b, 2, 32), _lane_extract(a, 3, 32), _lane_extract(b, 3, 32)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.UNPCKLPD, Mnemonic.PUNPCKLQDQ):
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        st.write_reg(ins.op_register(0), _pack_lanes([_lane_extract(a, 0, 64), _lane_extract(b, 0, 64)]))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.UNPCKHPD, Mnemonic.PUNPCKHQDQ):
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        st.write_reg(ins.op_register(0), _pack_lanes([_lane_extract(a, 1, 64), _lane_extract(b, 1, 64)]))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.PEXTRB, Mnemonic.PEXTRW, Mnemonic.PEXTRD, Mnemonic.PEXTRQ):
        ew = {Mnemonic.PEXTRB: 8, Mnemonic.PEXTRW: 16, Mnemonic.PEXTRD: 32, Mnemonic.PEXTRQ: 64}[m]
        src = st.read_reg(ins.op_register(1))
        idx = ins.immediate(2) & ((128 // ew) - 1)
        extracted = _lane_extract(src, idx, ew)
        _write_op(ins, 0, extracted, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # 128-bit bitwise ops
    if m in (
        Mnemonic.XORPS, Mnemonic.XORPD, Mnemonic.PXOR,
        Mnemonic.ORPS, Mnemonic.ORPD, Mnemonic.POR,
        Mnemonic.ANDPS, Mnemonic.ANDPD, Mnemonic.PAND,
        Mnemonic.ANDNPS, Mnemonic.ANDNPD, Mnemonic.PANDN,
    ):
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        if m in (Mnemonic.XORPS, Mnemonic.XORPD, Mnemonic.PXOR):
            res = Expr.binary(BinOp.XOR, a, b, 128)
        elif m in (Mnemonic.ORPS, Mnemonic.ORPD, Mnemonic.POR):
            res = Expr.binary(BinOp.OR, a, b, 128)
        elif m in (Mnemonic.ANDPS, Mnemonic.ANDPD, Mnemonic.PAND):
            res = Expr.binary(BinOp.AND, a, b, 128)
        else:
            res = Expr.binary(BinOp.AND, Expr.unary(UnOp.NOT, a, 128), b, 128)
        st.write_reg(ins.op_register(0), res)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Scalar IEEE-754 f32 & f64 binary ops
    scalar_f_ops = {
        Mnemonic.ADDSS: (BinOp.FADD32, 4), Mnemonic.SUBSS: (BinOp.FSUB32, 4),
        Mnemonic.MULSS: (BinOp.FMUL32, 4), Mnemonic.DIVSS: (BinOp.FDIV32, 4),
        Mnemonic.MINSS: (BinOp.FMIN32, 4), Mnemonic.MAXSS: (BinOp.FMAX32, 4),
        Mnemonic.ADDSD: (BinOp.FADD64, 8), Mnemonic.SUBSD: (BinOp.FSUB64, 8),
        Mnemonic.MULSD: (BinOp.FMUL64, 8), Mnemonic.DIVSD: (BinOp.FDIV64, 8),
        Mnemonic.MINSD: (BinOp.FMIN64, 8), Mnemonic.MAXSD: (BinOp.FMAX64, 8),
    }
    if m in scalar_f_ops:
        bop, sz = scalar_f_ops[m]
        bw = sz * 8
        dst = st.read_reg(ins.op_register(0))
        a = _lane_extract(dst, 0, bw)
        b = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
        r_lo = aegraph_simplify(Expr.binary(bop, a, b, bw))
        st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, bw, 128 - bw), r_lo))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Scalar SQRTSS / SQRTSD
    if m in (Mnemonic.SQRTSS, Mnemonic.SQRTSD):
        sz = 4 if m == Mnemonic.SQRTSS else 8
        bw = sz * 8
        uop = UnOp.FSQRT32 if sz == 4 else UnOp.FSQRT64
        dst = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
        r_lo = aegraph_simplify(Expr.unary(uop, b, bw))
        st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, bw, 128 - bw), r_lo))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Packed IEEE-754 f32 (4-lane) & f64 (2-lane) binary ops
    packed_f_ops = {
        Mnemonic.ADDPS: (BinOp.FADD32, 32), Mnemonic.SUBPS: (BinOp.FSUB32, 32),
        Mnemonic.MULPS: (BinOp.FMUL32, 32), Mnemonic.DIVPS: (BinOp.FDIV32, 32),
        Mnemonic.MINPS: (BinOp.FMIN32, 32), Mnemonic.MAXPS: (BinOp.FMAX32, 32),
        Mnemonic.ADDPD: (BinOp.FADD64, 64), Mnemonic.SUBPD: (BinOp.FSUB64, 64),
        Mnemonic.MULPD: (BinOp.FMUL64, 64), Mnemonic.DIVPD: (BinOp.FDIV64, 64),
        Mnemonic.MINPD: (BinOp.FMIN64, 64), Mnemonic.MAXPD: (BinOp.FMAX64, 64),
    }
    if m in packed_f_ops:
        bop, lw = packed_f_ops[m]
        nlanes = 128 // lw
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        lanes = [aegraph_simplify(Expr.binary(bop, _lane_extract(a, i, lw), _lane_extract(b, i, lw), lw)) for i in range(nlanes)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.SQRTPS, Mnemonic.SQRTPD):
        lw = 32 if m == Mnemonic.SQRTPS else 64
        uop = UnOp.FSQRT32 if lw == 32 else UnOp.FSQRT64
        nlanes = 128 // lw
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        lanes = [aegraph_simplify(Expr.unary(uop, _lane_extract(b, i, lw), lw)) for i in range(nlanes)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Scalar float comparisons (UCOMISS / COMISS / UCOMISD / COMISD)
    if m in (Mnemonic.UCOMISS, Mnemonic.COMISS, Mnemonic.UCOMISD, Mnemonic.COMISD):
        is64 = m in (Mnemonic.UCOMISD, Mnemonic.COMISD)
        sz = 8 if is64 else 4
        a = _read_xmm_or_mem(ins, 0, st, image_reader, sz)
        b = _read_xmm_or_mem(ins, 1, st, image_reader, sz)
        unord = aegraph_simplify(Expr.binary(BinOp.FCMP64_UNORD if is64 else BinOp.FCMP32_UNORD, a, b, 1))
        eq = aegraph_simplify(Expr.binary(BinOp.FCMP64_EQ if is64 else BinOp.FCMP32_EQ, a, b, 1))
        lt = aegraph_simplify(Expr.binary(BinOp.FCMP64_LT if is64 else BinOp.FCMP32_LT, a, b, 1))
        st.flags["pf"] = unord
        st.flags["zf"] = aegraph_simplify(Expr.binary(BinOp.OR, unord, eq, 1))
        st.flags["cf"] = aegraph_simplify(Expr.binary(BinOp.OR, unord, lt, 1))
        st.flags["of"] = Expr.const(0, 1)
        st.flags["sf"] = Expr.const(0, 1)
        st.flags["af"] = Expr.const(0, 1)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Scalar float <-> int and f32 <-> f64 conversions
    if m in (Mnemonic.CVTSS2SD, Mnemonic.CVTSD2SS):
        dst = st.read_reg(ins.op_register(0))
        if m == Mnemonic.CVTSS2SD:
            src = _read_xmm_or_mem(ins, 1, st, image_reader, 4)
            conv = aegraph_simplify(Expr.unary(UnOp.F32_TO_F64, src, 64))
            st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, 64, 64), conv))
        else:
            src = _read_xmm_or_mem(ins, 1, st, image_reader, 8)
            conv = aegraph_simplify(Expr.unary(UnOp.F64_TO_F32, src, 32))
            st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, 32, 96), conv))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.CVTSI2SS, Mnemonic.CVTSI2SD):
        dst = st.read_reg(ins.op_register(0))
        sw = _operand_bit_width(ins, 1)
        src = _read_op(ins, 1, st, image_reader, width_hint=sw)
        if m == Mnemonic.CVTSI2SS:
            uop = UnOp.SI64_TO_F32 if sw == 64 else UnOp.SI32_TO_F32
            conv = aegraph_simplify(Expr.unary(uop, src, 32))
            st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, 32, 96), conv))
        else:
            uop = UnOp.SI64_TO_F64 if sw == 64 else UnOp.SI32_TO_F64
            conv = aegraph_simplify(Expr.unary(uop, src, 64))
            st.write_reg(ins.op_register(0), Expr.concat(Expr.extract(dst, 64, 64), conv))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)
    if m in (Mnemonic.CVTTSS2SI, Mnemonic.CVTTSD2SI, Mnemonic.CVTSS2SI, Mnemonic.CVTSD2SI):
        dw = _operand_bit_width(ins, 0)
        is64_f = m in (Mnemonic.CVTTSD2SI, Mnemonic.CVTSD2SI)
        is_trunc = m in (Mnemonic.CVTTSS2SI, Mnemonic.CVTTSD2SI)
        src = _read_xmm_or_mem(ins, 1, st, image_reader, 8 if is64_f else 4)
        uop_map = {
            (False, True, 32): UnOp.F32_TO_SI32_TRUNC,
            (False, True, 64): UnOp.F32_TO_SI64_TRUNC,
            (True, True, 32): UnOp.F64_TO_SI32_TRUNC,
            (True, True, 64): UnOp.F64_TO_SI64_TRUNC,
            (False, False, 32): UnOp.F32_TO_SI32_RNE,
            (False, False, 64): UnOp.F32_TO_SI64_RNE,
            (True, False, 32): UnOp.F64_TO_SI32_RNE,
            (True, False, 64): UnOp.F64_TO_SI64_RNE,
        }
        res = aegraph_simplify(Expr.unary(uop_map[(is64_f, is_trunc, dw)], src, dw))
        _write_op(ins, 0, res, st)
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    # Packed integer SIMD (PADD/PSUB/PSADBW/shifts)
    packed_i_ops = {
        Mnemonic.PADDB: (BinOp.ADD, 8), Mnemonic.PADDW: (BinOp.ADD, 16),
        Mnemonic.PADDD: (BinOp.ADD, 32), Mnemonic.PADDQ: (BinOp.ADD, 64),
        Mnemonic.PSUBB: (BinOp.SUB, 8), Mnemonic.PSUBW: (BinOp.SUB, 16),
        Mnemonic.PSUBD: (BinOp.SUB, 32), Mnemonic.PSUBQ: (BinOp.SUB, 64),
    }
    if m in packed_i_ops:
        bop, lw = packed_i_ops[m]
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        lanes = [aegraph_simplify(Expr.binary(bop, _lane_extract(a, i, lw), _lane_extract(b, i, lw), lw)) for i in range(128 // lw)]
        st.write_reg(ins.op_register(0), _pack_lanes(lanes))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m == Mnemonic.PSADBW:
        a = st.read_reg(ins.op_register(0))
        b = _read_xmm_or_mem(ins, 1, st, image_reader, 16)
        def sad8(start_byte: int) -> Expr:
            acc: Expr = Expr.const(0, 16)
            for i in range(start_byte, start_byte + 8):
                ai = Expr.unary(UnOp.ZEXT, _lane_extract(a, i, 8), 16)
                bi = Expr.unary(UnOp.ZEXT, _lane_extract(b, i, 8), 16)
                diff = Expr.ite(
                    Expr.binary(BinOp.ULT, ai, bi, 1),
                    Expr.binary(BinOp.SUB, bi, ai, 16),
                    Expr.binary(BinOp.SUB, ai, bi, 16),
                )
                acc = aegraph_simplify(Expr.binary(BinOp.ADD, acc, diff, 16))
            return Expr.unary(UnOp.ZEXT, acc, 64)
        st.write_reg(ins.op_register(0), Expr.concat(sad8(8), sad8(0)))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    if m in (Mnemonic.PSRLDQ, Mnemonic.PSLLDQ):
        a = st.read_reg(ins.op_register(0))
        sh_bytes = min(16, ins.immediate(1) & 0xFF)
        if sh_bytes >= 16:
            res: Expr = Expr.const(0, 128)
        elif sh_bytes == 0:
            res = a
        elif m == Mnemonic.PSRLDQ:
            res = Expr.unary(UnOp.ZEXT, Expr.extract(a, sh_bytes * 8, 128 - sh_bytes * 8), 128)
        else:
            res = Expr.concat(Expr.extract(a, 0, 128 - sh_bytes * 8), Expr.const(0, sh_bytes * 8))
        st.write_reg(ins.op_register(0), aegraph_simplify(res))
        return StepOutcome("fallthrough", next_ip=ins.next_ip)

    return None


@dataclass
class BlockSummary:
    entry_va: int
    end_va: int
    terminator: str
    state: SymbolicState
    next_ip: Optional[int] = None
    target_expr: Optional[Expr] = None
    cond_expr: Optional[Expr] = None
    fallthrough_ip: Optional[int] = None
    epistemic: EpistemicTier = field(
        default_factory=lambda: EpistemicTier.candidate(500, "unverified block")
    )


def lift_straight_block(
    code_reader: Callable[[int, int], Optional[bytes]],
    entry_va: int,
    init_state: Optional[SymbolicState] = None,
    max_insns: int = 512,
    follow_direct_jumps: bool = True,
    fold_opaque_branches: bool = True,
    follow_calls_into_same_section: bool = False,
) -> BlockSummary:
    """Lift a VMP handler or mutated block, chaining direct/push-ret jumps & folding opaques."""
    st = init_state.clone() if init_state is not None else SymbolicState.fresh()
    ip = entry_va
    tiers: List[EpistemicTier] = []

    for _ in range(max_insns):
        buf = code_reader(ip, 16)
        if not buf:
            tiers.append(
                EpistemicTier.frontier(
                    FrontierReason.UNKNOWN_BOUNDS, f"cannot read code at 0x{ip:x}"
                )
            )
            return BlockSummary(
                entry_va=entry_va,
                end_va=ip,
                terminator="read_error",
                state=st,
                epistemic=EpistemicTier.weakest_all(tiers),
            )
        dec = Decoder(64, buf, ip=ip)
        ins = dec.decode()
        if ins.is_invalid:
            tiers.append(
                EpistemicTier.frontier(
                    FrontierReason.UNMODELED_INSTRUCTION, f"invalid x64 bytes at 0x{ip:x}"
                )
            )
            return BlockSummary(
                entry_va=entry_va,
                end_va=ip,
                terminator="invalid_insn",
                state=st,
                epistemic=EpistemicTier.weakest_all(tiers),
            )

        out = step_instruction(ins, st, image_reader=code_reader)
        if out.kind == "fallthrough":
            ip = out.next_ip or ins.next_ip
            continue
        if out.kind == "jump":
            if follow_direct_jumps and out.next_ip is not None:
                ip = out.next_ip
                continue
            return BlockSummary(
                entry_va=entry_va,
                end_va=ins.ip,
                terminator="jump",
                state=st,
                next_ip=out.next_ip,
                epistemic=EpistemicTier.weakest_all(tiers)
                if tiers
                else EpistemicTier.proved("block_lift", "x64-lifter", f"0x{entry_va:x}"),
            )
        if out.kind == "cond_branch" and out.cond_expr is not None:
            if fold_opaque_branches:
                res_bool, tier = check_opaque_predicate_z3(out.cond_expr)
                if res_bool is not None:
                    st.opaque_folds += 1
                    tiers.append(tier)
                    ip = out.next_ip if res_bool else out.fallthrough_ip
                    assert ip is not None
                    continue
            return BlockSummary(
                entry_va=entry_va,
                end_va=ins.ip,
                terminator="cond_branch",
                state=st,
                next_ip=out.next_ip,
                cond_expr=out.cond_expr,
                fallthrough_ip=out.fallthrough_ip,
                epistemic=EpistemicTier.weakest_all(tiers)
                if tiers
                else EpistemicTier.proved("block_lift", "x64-lifter", f"0x{entry_va:x}"),
            )
        if out.kind == "call" and follow_calls_into_same_section and out.next_ip is not None:
            ip = out.next_ip
            continue
        # ret / indirect_jump / call / unmodeled terminate the block
        if out.kind == "unmodeled":
            tiers.append(
                EpistemicTier.frontier(
                    FrontierReason.UNMODELED_INSTRUCTION,
                    f"unmodeled insn at 0x{ins.ip:x}: {format_insn(ins)}",
                )
            )
        return BlockSummary(
            entry_va=entry_va,
            end_va=ins.ip,
            terminator=out.kind,
            state=st,
            next_ip=out.next_ip,
            target_expr=out.target_expr,
            fallthrough_ip=out.fallthrough_ip,
            epistemic=EpistemicTier.weakest_all(tiers)
            if tiers
            else EpistemicTier.proved("block_lift", "x64-lifter", f"0x{entry_va:x}"),
        )

    tiers.append(
        EpistemicTier.frontier(
            FrontierReason.BUDGET_EXHAUSTED,
            f"exceeded max_insns={max_insns} starting at 0x{entry_va:x}",
        )
    )
    return BlockSummary(
        entry_va=entry_va,
        end_va=ip,
        terminator="budget_exhausted",
        state=st,
        epistemic=EpistemicTier.weakest_all(tiers),
    )


def simplify_state_outputs(
    st: SymbolicState,
    live_regs: Sequence[str] = ("rax",),
    verify: bool = True,
) -> Tuple[Dict[str, Expr], List[EpistemicTier]]:
    """Apply GLQ-modeled verified simplification (AEGraph + SiMBA + Z3) to live exit regs."""
    out: Dict[str, Expr] = {}
    tiers: List[EpistemicTier] = []
    for r in live_regs:
        res = simplify_verified(st.regs[r], verify=verify, tag=f"reg_{r}")
        out[r] = res.simplified
        tiers.append(res.epistemic)
    return out, tiers
