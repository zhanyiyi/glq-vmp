"""Parameterized Native Handler Summary Cache (Pushan + VTIL + GLQ-Memo).

Compiles hot VMP 3.12 direct-threaded handlers (hit >= 2 times) once into a
pre-simplified symbolic transfer map `(reg_updates, flag_updates, ordered_writes,
load_watermarks, jcc_guards, next_ip_expr)`. On subsequent hits, instantiates the
pre-collapsed DAG in a single memoized pass instead of re-lifting 40-120
obfuscated x86-64 instructions (dead-flag / push-pop chaff / MBA mutations).

100% Soundness Proof & Fail-Closed Guarantee:
1. During `_compile`, `st.load_log` records `(load_addr, byte_size, write_watermark)`
   for every `load_mem` that missed `st.mem_slots` (fell through to `Expr.load`),
   and `ordered_writes` records every `st.mem_writes` in EXACT chronological order.
2. During `try_apply`, we instantiate all `ordered_writes` addresses first, then
   verify that every recorded `(load_addr, byte_size, wm)` with `wm > 0` is
   PROVABLY DISJOINT (`_addrs_provably_disjoint`) on the concrete live state from
   every earlier write `ordered_writes[0..wm-1]`. If ANY possible read-after-write
   alias exists (e.g., `rsp` vs `rsp + rsi + C`), `try_apply` immediately fails
   closed (`return None`) so the caller falls back to exact step-by-step lifting.
3. All writes are committed in EXACT chronological `ordered_writes` order via
   `st.store_mem`, guaranteeing bit-for-bit identical `mem_slots` and `global_stores`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple
from iced_x86 import Instruction, Mnemonic, OpKind

from .expr_ir import (
    Binary,
    Concat,
    Const,
    Expr,
    Extract,
    Ite,
    Load,
    Unary,
    Var,
)
from .simplify import aegraph_simplify
from .x64_lifter import (
    FLAG_BITS,
    GPR64_NAMES,
    SymbolicState,
    _REG_INFO,
    _addrs_provably_disjoint,
    step_instruction,
)

_TMPL_PREFIX = "__h_"


@dataclass
class HandlerSummary:
    handler_va: int
    insn_count: int
    reg_updates: Dict[str, Expr]
    flag_updates: Dict[str, Expr]
    # Exact chronological write log: `(addr, value, byte_size)`
    mem_writes: List[Tuple[Expr, Expr, int]]
    # Read-after-write soundness barriers: `(load_addr, load_byte_size, prior_write_count)`
    load_watermarks: List[Tuple[Expr, int, int]]
    jcc_guards: List[Tuple[Expr, bool]]
    next_ip_expr: Expr


class _HandlerAliasFallback(Exception):
    pass


def _instantiate_expr(
    expr: Expr,
    sub_map: Mapping[str, Expr],
    st: SymbolicState,
    reader: Callable[[int, int], Optional[bytes]],
    memo: Dict[Expr, Expr],
) -> Expr:
    """Substitute template vars (`__h_rax`, ...) and resolve template `Load`s against pre-handler `st`."""
    if expr in memo:
        return memo[expr]
    if isinstance(expr, Const):
        return expr
    if isinstance(expr, Var):
        res = sub_map.get(expr.name, expr)
        memo[expr] = res
        return res
    if isinstance(expr, Unary):
        na = _instantiate_expr(expr.arg, sub_map, st, reader, memo)
        res = aegraph_simplify(Unary(expr.op, na, expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, Binary):
        nl = _instantiate_expr(expr.lhs, sub_map, st, reader, memo)
        nr = _instantiate_expr(expr.rhs, sub_map, st, reader, memo)
        res = aegraph_simplify(Binary(expr.op, nl, nr, expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, Extract):
        ns = _instantiate_expr(expr.src, sub_map, st, reader, memo)
        res = aegraph_simplify(Extract(ns, expr.lsb, expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, Concat):
        nh = _instantiate_expr(expr.hi, sub_map, st, reader, memo)
        nl = _instantiate_expr(expr.lo, sub_map, st, reader, memo)
        res = aegraph_simplify(Concat(nh, nl, expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, Ite):
        nc = _instantiate_expr(expr.cond, sub_map, st, reader, memo)
        if isinstance(nc, Const):
            res = _instantiate_expr(
                expr.then_e if nc.value != 0 else expr.else_e, sub_map, st, reader, memo
            )
        else:
            nt = _instantiate_expr(expr.then_e, sub_map, st, reader, memo)
            ne = _instantiate_expr(expr.else_e, sub_map, st, reader, memo)
            res = aegraph_simplify(Ite(nc, nt, ne, expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, Load):
        na = _instantiate_expr(expr.addr, sub_map, st, reader, memo)
        if expr.stores:
            for sa, _, ssz in expr.stores:
                sa_i = _instantiate_expr(sa, sub_map, st, reader, memo)
                if not _addrs_provably_disjoint(na, expr.byte_size, sa_i, ssz):
                    raise _HandlerAliasFallback()
        res = st.load_mem(na, expr.byte_size, image_reader=reader)
        memo[expr] = res
        return res
    return expr


class HandlerSummaryCache:
    """Lazy, 100%-sound fail-closed cache of pre-simplified direct-threaded VMP handlers."""

    def __init__(self, max_handler_insns: int = 128, hot_threshold: int = 2) -> None:
        self.max_handler_insns = max_handler_insns
        self.hot_threshold = hot_threshold
        self._hits: Dict[int, int] = {}
        self._cache: Dict[int, Optional[HandlerSummary]] = {}
        self.compile_ok: int = 0
        self.compile_skip: int = 0
        self.apply_hits: int = 0
        self.apply_fallbacks: int = 0
        self.insns_saved: int = 0

    def note_entry(
        self,
        handler_va: int,
        decode_fn: Callable[[int], Optional[Instruction]],
        reader: Callable[[int, int], Optional[bytes]],
        ref_jcc_trace: Optional[Mapping[int, bool]] = None,
    ) -> Optional[HandlerSummary]:
        cnt = self._hits.get(handler_va, 0) + 1
        self._hits[handler_va] = cnt
        if handler_va in self._cache:
            return self._cache[handler_va]
        if cnt < self.hot_threshold:
            return None
        summary = self._compile(handler_va, decode_fn, reader, ref_jcc_trace or {})
        self._cache[handler_va] = summary
        if summary is not None:
            self.compile_ok += 1
        else:
            self.compile_skip += 1
        return summary

    def _compile(
        self,
        handler_va: int,
        decode_fn: Callable[[int], Optional[Instruction]],
        reader: Callable[[int, int], Optional[bytes]],
        ref_jcc_trace: Mapping[int, bool],
    ) -> Optional[HandlerSummary]:
        init_regs = {r: Expr.var(_TMPL_PREFIX + r, 64) for r in GPR64_NAMES}
        st = SymbolicState.fresh(init_regs)
        for f in FLAG_BITS:
            st.flags[f] = Expr.var(_TMPL_PREFIX + f, 1)
        # Record every fallback load with the exact chronological write watermark!
        st.load_log = []

        ip = handler_va
        jcc_guards: List[Tuple[Expr, bool]] = []
        insn_count = 0

        for _ in range(self.max_handler_insns):
            ins = decode_fn(ip)
            if ins is None or ins.is_invalid:
                return None
            # Never summarize CALL, direct memory IAT jumps, or XMM/SIMD instructions
            if ins.mnemonic == Mnemonic.CALL:
                return None
            if ins.mnemonic == Mnemonic.JMP and ins.op_count >= 1 and ins.op_kind(0) == OpKind.MEMORY:
                return None
            for oi in range(ins.op_count):
                if ins.op_kind(oi) == OpKind.REGISTER:
                    ri = _REG_INFO.get(ins.op_register(oi))
                    if ri is not None and ri[2] == 128:
                        return None

            prev_unmod = len(st.unmodeled)
            out = step_instruction(ins, st, image_reader=reader)
            if len(st.unmodeled) > prev_unmod:
                return None
            insn_count += 1

            if out.kind == "fallthrough":
                assert out.next_ip is not None
                ip = out.next_ip
                continue
            if out.kind == "jump":
                assert out.next_ip is not None
                if ins.mnemonic == Mnemonic.RET or (ins.mnemonic == Mnemonic.JMP and ins.near_branch_target == 0):
                    return self._finalize(handler_va, insn_count, st, jcc_guards, Expr.const(out.next_ip, 64))
                ip = out.next_ip
                continue
            if out.kind == "cond_branch" and out.cond_expr is not None:
                if isinstance(out.cond_expr, Const):
                    ip = out.next_ip if out.cond_expr.value != 0 else out.fallthrough_ip  # type: ignore[assignment]
                    continue
                if ip in ref_jcc_trace:
                    taken = ref_jcc_trace[ip]
                    jcc_guards.append((out.cond_expr, taken))
                    ip = out.next_ip if taken else out.fallthrough_ip  # type: ignore[assignment]
                    continue
                return None
            if out.kind in ("ret", "indirect_jump") and out.target_expr is not None:
                return self._finalize(handler_va, insn_count, st, jcc_guards, out.target_expr)
            return None
        return None

    def _finalize(
        self,
        handler_va: int,
        insn_count: int,
        st: SymbolicState,
        jcc_guards: List[Tuple[Expr, bool]],
        next_ip_expr: Expr,
    ) -> Optional[HandlerSummary]:
        if insn_count < 3:
            return None

        # Exact chronological write log (never out-of-order dict iteration!)
        ordered_writes: List[Tuple[Expr, Expr, int]] = [
            (aegraph_simplify(mw.addr), aegraph_simplify(mw.value), mw.byte_size)
            for mw in st.mem_writes
        ]

        # Keep only load watermarks that have at least one earlier write whose compile-time
        # disjointness was NOT already provably true!
        load_watermarks: List[Tuple[Expr, int, int]] = []
        if st.load_log:
            for ld_addr, ld_sz, wm in st.load_log:
                if wm <= 0:
                    continue
                ld_s = aegraph_simplify(ld_addr)
                needs_check = False
                for j in range(wm):
                    wa, _, wsz = ordered_writes[j]
                    if not _addrs_provably_disjoint(ld_s, ld_sz, wa, wsz):
                        needs_check = True
                        break
                if needs_check:
                    load_watermarks.append((ld_s, ld_sz, wm))

        reg_updates: Dict[str, Expr] = {}
        for r in GPR64_NAMES:
            v = aegraph_simplify(st.regs[r])
            if v != Expr.var(_TMPL_PREFIX + r, 64):
                reg_updates[r] = v

        flag_updates: Dict[str, Expr] = {}
        for f in FLAG_BITS:
            v = aegraph_simplify(st.flags[f])
            if v != Expr.var(_TMPL_PREFIX + f, 1):
                flag_updates[f] = v

        return HandlerSummary(
            handler_va=handler_va,
            insn_count=insn_count,
            reg_updates=reg_updates,
            flag_updates=flag_updates,
            mem_writes=ordered_writes,
            load_watermarks=load_watermarks,
            jcc_guards=[(aegraph_simplify(g), tk) for g, tk in jcc_guards],
            next_ip_expr=aegraph_simplify(next_ip_expr),
        )

    def try_apply(
        self,
        summary: HandlerSummary,
        st: SymbolicState,
        reader: Callable[[int, int], Optional[bytes]],
        is_protected_code_va: Callable[[int], bool],
    ) -> Optional[int]:
        """Attempt 100%-sound fail-closed instantiation of `summary` on live state `st`.

        Returns concrete `next_ip` on success (mutating `st` in place), or `None`
        on any guard failure, read-after-write alias hazard, symbolic next_ip, or
        `.text`/sentinel exit so caller transparently falls back to exact lifting.
        """
        sub_map: Dict[str, Expr] = {}
        for r in GPR64_NAMES:
            sub_map[_TMPL_PREFIX + r] = st.regs[r]
        for f in FLAG_BITS:
            sub_map[_TMPL_PREFIX + f] = st.flags[f]

        memo: Dict[Expr, Expr] = {}
        try:
            # 1. Instantiate all write addresses upfront & verify read-after-write disjointness!
            inst_write_addrs: List[Tuple[Expr, int]] = []
            for wa, _, wsz in summary.mem_writes:
                wa_i = _instantiate_expr(wa, sub_map, st, reader, memo)
                inst_write_addrs.append((wa_i, wsz))

            for ld_addr, ld_sz, wm in summary.load_watermarks:
                ld_i = _instantiate_expr(ld_addr, sub_map, st, reader, memo)
                for j in range(wm):
                    wa_j, wsz_j = inst_write_addrs[j]
                    if not _addrs_provably_disjoint(ld_i, ld_sz, wa_j, wsz_j):
                        self.apply_fallbacks += 1
                        return None

            # 2. Verify every recorded jcc guard holds as exact constant on live state!
            for g_expr, expected_taken in summary.jcc_guards:
                g_inst = _instantiate_expr(g_expr, sub_map, st, reader, memo)
                if not isinstance(g_inst, Const) or (g_inst.value != 0) != expected_taken:
                    self.apply_fallbacks += 1
                    return None

            # 3. Resolve next_ip — must be concrete & stay inside VMP code (never skip VM_EXIT/.text/RET_SENTINEL!)
            nxt_inst = _instantiate_expr(summary.next_ip_expr, sub_map, st, reader, memo)
            if not isinstance(nxt_inst, Const) or not is_protected_code_va(nxt_inst.value):
                self.apply_fallbacks += 1
                return None

            # 4. Compute all updated regs, flags, and ordered memory writes against pre-handler `st`
            new_regs: Dict[str, Expr] = {}
            for r, expr in summary.reg_updates.items():
                new_regs[r] = _instantiate_expr(expr, sub_map, st, reader, memo)

            new_flags: Dict[str, Expr] = {}
            for f, expr in summary.flag_updates.items():
                new_flags[f] = _instantiate_expr(expr, sub_map, st, reader, memo)

            new_writes: List[Tuple[Expr, Expr, int]] = []
            for (wa_i, wsz), (_, wv, _) in zip(inst_write_addrs, summary.mem_writes):
                wv_i = _instantiate_expr(wv, sub_map, st, reader, memo)
                new_writes.append((wa_i, wv_i, wsz))
        except _HandlerAliasFallback:
            self.apply_fallbacks += 1
            return None

        # 5. Commit atomically in EXACT chronological write order!
        for r, v in new_regs.items():
            st.regs[r] = v
        for f, v in new_flags.items():
            st.flags[f] = v
        for wa_i, wv_i, wsz in new_writes:
            st.store_mem(wa_i, wv_i, wsz, summary.handler_va)

        self.apply_hits += 1
        self.insns_saved += summary.insn_count
        return nxt_inst.value
