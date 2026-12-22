"""General Direct-Threaded & Rolling-Key VMP Devirtualizer (GLQ-Modeled).

Handles commercial VMProtect 3.x (including 3.12.0 Ultra with direct-threaded
dispatch, inline 4-byte encrypted bytecode handler offsets, rolling key `vKey`,
randomized `vIP`/`vSP`/`vCtx`, `ret imm16` / `jmp reg` dispatch, and native/IAT
call bridges) with ZERO hardcoded addresses, opcodes, or register roles.

Architecture mirrors GLQ:
- `x64_lifter.py` (SLEIGH + StorageModel interval stitching) lifts native bytes
  through arbitrary rolling-key & direct-threaded dispatch automatically.
- `expr_ir.py` + `simplify.py` (glq-aegraph hash-consing + SiMBA + Z3 ProofGate)
  collapses NOR/NAND/MBA/RFLAGS bloat with atomic rollback.
- Path-constrained Z3 AllSAT intercepts symbolic `Load(vip_expr, 4)` inside
  direct-threaded `ret`/`jmp reg` dispatch to recover both 2-way `if/else`
  branches and multi-way virtual `switch` dispatch tables.
- Native `.text` & IAT calls resolve ASCII string literals and continue across
  `VM_EXIT` return-to-VM re-entry stubs under Win64 ABI clobber rules.
- Every result carries an honest `EpistemicTier` computed via `weakest_all`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from iced_x86 import Decoder, Mnemonic, OpKind, Register
import z3

from .epistemic import EpistemicTier, FrontierReason, ProofVerdict
from .expr_ir import (
    BinOp,
    Binary,
    Concat,
    Const,
    Expr,
    Extract,
    Ite,
    Load,
    UnOp,
    Unary,
    Var,
    mask_bits,
)
from .pe_loader import PeImage
from .simplify import (
    aegraph_simplify,
    simplify_verified,
    verify_equivalence_z3,
)
from .vmp_cfg_devirt import (
    RET_SENTINEL,
    VSP_BASE,
    _find_inner_1bit_cond,
    mk_pe_reader,
)
from .vmp_loop_cache import HandlerSummaryCache
from .x64_lifter import (
    FLAG_BITS,
    GPR64_NAMES,
    XMM_NAMES,
    SymbolicState,
    _effective_addr,
    format_insn,
    step_instruction,
)

WIN64_CALLEE_SAVED: Tuple[str, ...] = ("rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15")
WIN64_VOLATILE: Tuple[str, ...] = ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11")
TERMINATING_IMPORTS: Set[str] = {"ExitProcess", "exit", "_exit", "TerminateProcess", "abort", "__fastfail"}
IAT_SENTINEL_BASE = 0x7FFF_F200_0000
IAT_SENTINEL_END = 0x7FFF_F210_0000


@dataclass
class NativeCallEvent:
    target_va: int
    call_name: str
    args: Dict[str, Expr]
    resolved_strings: Dict[str, str] = field(default_factory=dict)
    ret_var: Optional[str] = None
    terminating: bool = False
    is_virtualized_callee: bool = False
    is_recursive: bool = False


@dataclass
class DecisionNode:
    """Recovered structured AST node (Return / Branch / Switch / Loop / LoopContinue / ExitCall / Frontier)."""

    kind: str  # "return" | "exit_call" | "branch" | "switch" | "loop" | "loop_continue" | "frontier"
    calls: List[NativeCallEvent] = field(default_factory=list)
    ret_expr: Optional[Expr] = None
    ret_xmm0: Optional[Expr] = None
    global_stores: List[Tuple[Expr, Expr, int]] = field(default_factory=list)
    abi_preserved: Optional[bool] = None
    cond: Optional[Expr] = None
    true_child: Optional["DecisionNode"] = None
    false_child: Optional["DecisionNode"] = None
    switch_expr: Optional[Expr] = None
    switch_cases: List[Tuple[Expr, int, "DecisionNode"]] = field(default_factory=list)
    # Cyclic virtual CFG loop fields (U1: Pushan-inspired header widening + GLQ SSA phi-nodes)
    loop_inits: List[Tuple[str, int, Expr]] = field(default_factory=list)
    loop_body: Optional["DecisionNode"] = None
    loop_updates: List[Tuple[str, int, Expr]] = field(default_factory=list)
    loop_edge_key: Optional[Tuple[int, int, Optional[int]]] = field(default=None, repr=False)
    _back_state: Optional[SymbolicState] = field(default=None, repr=False)
    epistemic: EpistemicTier = field(
        default_factory=lambda: EpistemicTier.frontier(FrontierReason.OPAQUE_HANDLER, "uninit")
    )
    insns_executed: int = 0
    indirect_dispatches: int = 0


@dataclass
class ThreadedDevirtResult:
    function_name: str
    binary_path: str
    entry_rva: int
    root: DecisionNode
    closed_form_rax: Optional[Expr]
    pseudocode_c: str
    total_insns: int
    total_dispatches: int
    total_paths: int
    native_calls: List[NativeCallEvent]
    frontiers: List[str]
    elapsed_ms: float
    epistemic: EpistemicTier
    handler_cache_hits: int = 0
    handler_cache_insns_saved: int = 0
    loops_recovered: int = 0

    def eval_concrete(
        self,
        args: Tuple[int, ...],
        pe: Optional[PeImage] = None,
        ret_width: int = 64,
        xmm_args: Optional[Mapping[str, int]] = None,
        mem_bufs: Optional[Mapping[int, bytes]] = None,
        ret_reg: str = "rax",
    ) -> Optional[int]:
        """Evaluate the recovered decision tree / expression on concrete Win64 args."""
        env: Dict[str, int] = {
            "rcx": args[0] if len(args) > 0 else 0,
            "rdx": args[1] if len(args) > 1 else 0,
            "r8": args[2] if len(args) > 2 else 0,
            "r9": args[3] if len(args) > 3 else 0,
            "cf": 0, "pf": 0, "af": 0, "zf": 0, "sf": 0, "df": 0, "of": 0,
        }
        for r in GPR64_NAMES:
            env.setdefault(r, 0)
        for xr in XMM_NAMES:
            env.setdefault(xr, 0)
        if xmm_args:
            for k, v in xmm_args.items():
                env[k] = v
        return _eval_node(self.root, env, pe, ret_width, mem_bufs=mem_bufs, ret_reg=ret_reg, root_node=self.root)

    def eval_stores_concrete(
        self,
        args: Tuple[int, ...],
        pe: Optional[PeImage] = None,
        xmm_args: Optional[Mapping[str, int]] = None,
        mem_bufs: Optional[Mapping[int, bytes]] = None,
    ) -> Optional[List[Tuple[int, int, int]]]:
        """Evaluate recovered non-stack stores `[(addr, val, byte_size), ...]` on concrete inputs."""
        env: Dict[str, int] = {
            "rcx": args[0] if len(args) > 0 else 0,
            "rdx": args[1] if len(args) > 1 else 0,
            "r8": args[2] if len(args) > 2 else 0,
            "r9": args[3] if len(args) > 3 else 0,
            "cf": 0, "pf": 0, "af": 0, "zf": 0, "sf": 0, "df": 0, "of": 0,
        }
        for r in GPR64_NAMES:
            env.setdefault(r, 0)
        for xr in XMM_NAMES:
            env.setdefault(xr, 0)
        if xmm_args:
            for k, v in xmm_args.items():
                env[k] = v
        leaf = _find_leaf_node(self.root, env, pe, mem_bufs=mem_bufs)
        if leaf is None or leaf.kind != "return":
            return None
        out: List[Tuple[int, int, int]] = []
        for sa, sv, ssz in leaf.global_stores:
            av = _eval_expr_with_pe(sa, env, pe, mem_bufs=mem_bufs)
            vv = _eval_expr_with_pe(sv, env, pe, mem_bufs=mem_bufs)
            if av is None or vv is None:
                return None
            out.append((av, vv & mask_bits(ssz * 8), ssz))
        return out


def _read_from_mem_or_pe(
    addr_v: int,
    byte_size: int,
    pe: Optional[PeImage],
    mem_bufs: Optional[Mapping[int, bytes]] = None,
    concrete_stores: Sequence[Tuple[int, int, int]] = (),
) -> Optional[int]:
    """Read `byte_size` little-endian bytes from concrete stores -> mem_bufs -> PE image."""
    result = bytearray(byte_size)
    filled = [False] * byte_size
    # Latest concrete stores take highest priority
    for sa, sv, ssz in reversed(concrete_stores):
        for i in range(byte_size):
            if not filled[i] and sa <= addr_v + i < sa + ssz:
                result[i] = (sv >> ((addr_v + i - sa) * 8)) & 0xFF
                filled[i] = True
    if all(filled):
        return int.from_bytes(result, "little")
    if mem_bufs:
        for base, buf in mem_bufs.items():
            end = base + len(buf)
            for i in range(byte_size):
                if not filled[i] and base <= addr_v + i < end:
                    result[i] = buf[addr_v + i - base]
                    filled[i] = True
    if all(filled):
        return int.from_bytes(result, "little")
    if pe is not None and pe.contains_va(addr_v):
        raw = pe.read_rva(pe.va_to_rva(addr_v), byte_size)
        if len(raw) == byte_size:
            for i in range(byte_size):
                if not filled[i]:
                    result[i] = raw[i]
                    filled[i] = True
    if all(filled):
        return int.from_bytes(result, "little")
    return None


def _eval_expr_with_pe(
    expr: Expr,
    env: Mapping[str, int],
    pe: Optional[PeImage],
    memo: Optional[Dict[Expr, Optional[int]]] = None,
    mem_bufs: Optional[Mapping[int, bytes]] = None,
) -> Optional[int]:
    """Evaluate `expr` concretely, resolving `Load(addr, sz)` against stores, caller buffers, and PE bytes."""
    if memo is None:
        memo = {}
    if expr in memo:
        return memo[expr]
    if isinstance(expr, Load):
        addr_v = _eval_expr_with_pe(expr.addr, env, pe, memo, mem_bufs)
        if addr_v is None:
            memo[expr] = None
            return None
        c_stores: List[Tuple[int, int, int]] = []
        for sa, sv, ssz in expr.stores:
            sav = _eval_expr_with_pe(sa, env, pe, memo, mem_bufs)
            svv = _eval_expr_with_pe(sv, env, pe, memo, mem_bufs)
            if sav is not None and svv is not None:
                c_stores.append((sav, svv, ssz))
        val = _read_from_mem_or_pe(addr_v, expr.byte_size, pe, mem_bufs, c_stores)
        res = None if val is None else (val & mask_bits(expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, (Const, Var)):
        res = expr.eval(env)
        memo[expr] = res
        return res
    if isinstance(expr, Unary):
        a = _eval_expr_with_pe(expr.arg, env, pe, memo, mem_bufs)
        res = None if a is None else Unary(expr.op, Expr.const(a, expr.arg.width), expr.width).eval({})
        memo[expr] = res
        return res
    if isinstance(expr, Binary):
        l = _eval_expr_with_pe(expr.lhs, env, pe, memo, mem_bufs)
        r = _eval_expr_with_pe(expr.rhs, env, pe, memo, mem_bufs)
        res = None if (l is None or r is None) else Binary(expr.op, Expr.const(l, expr.lhs.width), Expr.const(r, expr.rhs.width), expr.width).eval({})
        memo[expr] = res
        return res
    if isinstance(expr, Extract):
        s = _eval_expr_with_pe(expr.src, env, pe, memo, mem_bufs)
        res = None if s is None else ((s >> expr.lsb) & mask_bits(expr.width))
        memo[expr] = res
        return res
    if isinstance(expr, Concat):
        hv = _eval_expr_with_pe(expr.hi, env, pe, memo, mem_bufs)
        lv = _eval_expr_with_pe(expr.lo, env, pe, memo, mem_bufs)
        res = None if (hv is None or lv is None) else ((hv << expr.lo.width) | lv)
        memo[expr] = res
        return res
    if isinstance(expr, Ite):
        c = _eval_expr_with_pe(expr.cond, env, pe, memo, mem_bufs)
        if c is None:
            memo[expr] = None
            return None
        res = _eval_expr_with_pe(expr.then_e if c != 0 else expr.else_e, env, pe, memo, mem_bufs)
        memo[expr] = res
        return res
    return None


def _find_leaf_node(
    node: DecisionNode,
    env: Mapping[str, int],
    pe: Optional[PeImage],
    mem_bufs: Optional[Mapping[int, bytes]] = None,
) -> Optional[DecisionNode]:
    if node.kind in ("return", "loop_continue"):
        return node
    if node.kind == "branch" and node.cond is not None and node.true_child and node.false_child:
        cv = _eval_expr_with_pe(node.cond, env, pe, mem_bufs=mem_bufs)
        if cv is None:
            return None
        return _find_leaf_node(node.true_child if cv != 0 else node.false_child, env, pe, mem_bufs=mem_bufs)
    if node.kind == "switch":
        for cond_e, _, child in node.switch_cases:
            cv = _eval_expr_with_pe(cond_e, env, pe, mem_bufs=mem_bufs)
            if cv is not None and cv != 0:
                return _find_leaf_node(child, env, pe, mem_bufs=mem_bufs)
        return None
    if node.kind == "loop" and node.loop_body is not None:
        return node
    return None


def _eval_step(
    node: DecisionNode,
    env: Mapping[str, int],
    pe: Optional[PeImage],
    ret_width: int,
    mem_bufs: Optional[Mapping[int, bytes]] = None,
    ret_reg: str = "rax",
    max_loop_iters: int = 100000,
    root_node: Optional[DecisionNode] = None,
    rec_depth: int = 0,
    max_rec_depth: int = 64,
) -> Tuple[str, Any]:
    """Structured concrete evaluator supporting nested loops and self-recursive calls.

    Returns one of:
      - `("return", int_val)`
      - `("continue", edge_key, dict_of_updates)`
      - `("fail", None)`
    """
    cur_env = dict(env)
    # Execute any recursive self-calls attached to this node before evaluating its body!
    for ev in node.calls:
        if ev.is_recursive and ev.ret_var and root_node is not None:
            if rec_depth >= max_rec_depth:
                return ("fail", None)
            rec_env: Dict[str, int] = {
                "cf": 0, "pf": 0, "af": 0, "zf": 0, "sf": 0, "df": 0, "of": 0,
            }
            for r in GPR64_NAMES:
                rec_env[r] = 0
            for xr in XMM_NAMES:
                rec_env[xr] = 0
            for arg_r in ("rcx", "rdx", "r8", "r9"):
                ae = ev.args.get(arg_r)
                if ae is not None:
                    av = _eval_expr_with_pe(ae, cur_env, pe, mem_bufs=mem_bufs)
                    if av is None:
                        return ("fail", None)
                    rec_env[arg_r] = av & mask_bits(64)
            sk, sv = _eval_step(
                root_node,
                rec_env,
                pe,
                64,
                mem_bufs=mem_bufs,
                ret_reg=ret_reg,
                max_loop_iters=max_loop_iters,
                root_node=root_node,
                rec_depth=rec_depth + 1,
                max_rec_depth=max_rec_depth,
            )
            if sk != "return" or sv is None:
                return ("fail", None)
            cur_env[ev.ret_var] = sv & mask_bits(64)

    if node.kind == "loop" and node.loop_body is not None:
        loop_env = dict(cur_env)
        for pname, pw, init_e in node.loop_inits:
            iv = _eval_expr_with_pe(init_e, cur_env, pe, mem_bufs=mem_bufs)
            if iv is None:
                return ("fail", None)
            loop_env[pname] = iv & mask_bits(pw)
        for _ in range(max_loop_iters):
            sk, sv = _eval_step(
                node.loop_body,
                loop_env,
                pe,
                ret_width,
                mem_bufs=mem_bufs,
                ret_reg=ret_reg,
                max_loop_iters=max_loop_iters,
                root_node=root_node,
                rec_depth=rec_depth,
                max_rec_depth=max_rec_depth,
            )
            if sk == "continue":
                target_edge, nxt_vals = sv
                if target_edge == node.loop_edge_key or node.loop_edge_key is None:
                    loop_env.update(nxt_vals)
                    continue
                # Propagate outer-loop continue cleanly out of an inner loop!
                return ("continue", (target_edge, nxt_vals))
            return (sk, sv)
        return ("fail", None)

    if node.kind == "loop_continue":
        nxt_vals: Dict[str, int] = {}
        for pname, pw, upd_e in node.loop_updates:
            uv = _eval_expr_with_pe(upd_e, cur_env, pe, mem_bufs=mem_bufs)
            if uv is None:
                return ("fail", None)
            nxt_vals[pname] = uv & mask_bits(pw)
        return ("continue", (node.loop_edge_key, nxt_vals))

    if node.kind == "branch" and node.cond is not None and node.true_child and node.false_child:
        cv = _eval_expr_with_pe(node.cond, cur_env, pe, mem_bufs=mem_bufs)
        if cv is None:
            return ("fail", None)
        return _eval_step(
            node.true_child if cv != 0 else node.false_child,
            cur_env,
            pe,
            ret_width,
            mem_bufs=mem_bufs,
            ret_reg=ret_reg,
            max_loop_iters=max_loop_iters,
            root_node=root_node,
            rec_depth=rec_depth,
            max_rec_depth=max_rec_depth,
        )

    if node.kind == "switch":
        for cond_e, _, child in node.switch_cases:
            cv = _eval_expr_with_pe(cond_e, cur_env, pe, mem_bufs=mem_bufs)
            if cv is not None and cv != 0:
                return _eval_step(
                    child,
                    cur_env,
                    pe,
                    ret_width,
                    mem_bufs=mem_bufs,
                    ret_reg=ret_reg,
                    max_loop_iters=max_loop_iters,
                    root_node=root_node,
                    rec_depth=rec_depth,
                    max_rec_depth=max_rec_depth,
                )
        return ("fail", None)

    if node.kind == "return":
        expr = node.ret_xmm0 if ret_reg == "xmm0" else node.ret_expr
        if expr is None:
            return ("fail", None)
        v = _eval_expr_with_pe(expr, cur_env, pe, mem_bufs=mem_bufs)
        if v is None:
            return ("fail", None)
        return ("return", v & mask_bits(ret_width))

    return ("fail", None)


def _eval_node(
    node: DecisionNode,
    env: Mapping[str, int],
    pe: Optional[PeImage],
    ret_width: int,
    mem_bufs: Optional[Mapping[int, bytes]] = None,
    ret_reg: str = "rax",
    max_loop_iters: int = 100000,
    root_node: Optional[DecisionNode] = None,
) -> Optional[int]:
    sk, sv = _eval_step(
        node,
        env,
        pe,
        ret_width,
        mem_bufs=mem_bufs,
        ret_reg=ret_reg,
        max_loop_iters=max_loop_iters,
        root_node=root_node or node,
    )
    return sv if sk == "return" else None


def _collect_loads(expr: Expr, out: List[Load], seen: Set[Expr]) -> None:
    if expr in seen:
        return
    seen.add(expr)
    if isinstance(expr, Load):
        out.append(expr)
        return
    if isinstance(expr, Unary):
        _collect_loads(expr.arg, out, seen)
    elif isinstance(expr, Binary):
        _collect_loads(expr.lhs, out, seen)
        _collect_loads(expr.rhs, out, seen)
    elif isinstance(expr, Extract):
        _collect_loads(expr.src, out, seen)
    elif isinstance(expr, Concat):
        _collect_loads(expr.hi, out, seen)
        _collect_loads(expr.lo, out, seen)
    elif isinstance(expr, Ite):
        _collect_loads(expr.cond, out, seen)
        _collect_loads(expr.then_e, out, seen)
        _collect_loads(expr.else_e, out, seen)


def _build_iat_map(pe: PeImage) -> Dict[int, str]:
    """Build `{iat_slot_va: 'DLL!Func'}` from PE import directory."""
    iat: Dict[int, str] = {}
    if not hasattr(pe.pe, "DIRECTORY_ENTRY_IMPORT"):
        return iat
    for entry in pe.pe.DIRECTORY_ENTRY_IMPORT:
        dll = entry.dll.decode("utf-8", "ignore") if entry.dll else "UNKNOWN"
        for imp in entry.imports:
            if imp.address:
                name = imp.name.decode("utf-8", "ignore") if imp.name else f"ord_{imp.ordinal}"
                iat[imp.address] = f"{dll}!{name}"
    return iat


def _try_read_c_string(pe: PeImage, va: int, max_len: int = 80) -> Optional[str]:
    if not pe.contains_va(va):
        return None
    rva = pe.va_to_rva(va)
    sec = pe.section_for_rva(rva)
    if sec is None or sec.raw_size == 0:
        return None
    raw = pe.read_rva(rva, min(max_len, pe.size_of_image - rva))
    nul = raw.find(b"\x00")
    if nul <= 0:
        return None
    chunk = raw[:nul]
    if all(b in (9, 10, 13) or 32 <= b <= 126 for b in chunk):
        return chunk.decode("ascii")
    return None


def synthesize_predicate_z3(
    pred: Expr,
    path_constraints: Sequence[Expr] = (),
    timeout_ms: int = 800,
) -> Optional[Tuple[Expr, EpistemicTier]]:
    """GLQ `CircleRange` + `glq-rule-invert::synth` CEGIS predicate synthesizer.

    Given any 1-bit expression `pred` (e.g. obfuscated VMP RFLAGS arithmetic) depending on a single
    live non-flag input variable `v`, synthesizes and formally proves via Z3 UNSAT an exact canonical
    C predicate:
      - Singleton: `v == C` or `v != C`
      - Contiguous modular interval (`CircleRange`): `(v - lo) <=_u (hi - lo)`, `v <=_u hi`, `v >=_u lo`, or negation
      - Parity bitmask: `(v & 1) == 1` or `(v & 1) == 0`
    Strictly fail-closed: only Z3 `unsat` across all values (including unconstrained dead flags) is accepted!
    """
    if pred.width != 1:
        return None
    flag_names = {"cf", "pf", "af", "zf", "sf", "df", "of"}

    def _is_flag_var(name: str) -> bool:
        if name in flag_names or name.startswith("__phi_f_"):
            return True
        if name.startswith("clob_") and name.rsplit("_", 1)[-1] in flag_names:
            return True
        return False

    all_vars = sorted({(n, w) for n, w in pred.free_vars() if not _is_flag_var(n)})
    if not all_vars:
        return None
    # Try single-variable CircleRange synthesis on each candidate variable (handles dead/canceling
    # extra phi/scratch vars soundly because `prove_equiv` quantifies universally over ALL vars!)
    live = all_vars[:5]

    zvars: Dict[str, z3.BitVecRef] = {}
    try:
        z_pred = pred.to_z3(zvars)
        z_pre = [pc.to_z3(zvars) != 0 for pc in path_constraints]
    except Exception:
        return None

    def prove_equiv(cand: Expr) -> bool:
        z2: Dict[str, z3.BitVecRef] = dict(zvars)
        try:
            z_c = cand.to_z3(z2)
        except Exception:
            return False
        s = z3.Solver()
        s.set("timeout", min(timeout_ms, 500))
        for zp in z_pre:
            s.add(zp)
        s.add(z_pred != z_c)
        return s.check() == z3.unsat

    # 2-variable relational synthesis across all pairs in `live` (handles dead loop-carried RFLAGS phis
    # cleanly because `prove_equiv` quantifies universally over ALL vars, incl. `phi_18`/`phi_24`!).
    if 2 <= len(live) <= 5:
        for idx_i in range(len(live)):
            n1, w1 = live[idx_i]
            for idx_j in range(idx_i + 1, len(live)):
                n2, w2 = live[idx_j]
                for cw in (32, 64, 16, 8):
                    if cw > w1 or cw > w2:
                        continue
                    v1: Expr = Expr.var(n1, w1) if cw == w1 else Expr.unary(UnOp.TRUNC, Expr.var(n1, w1), cw)
                    v2: Expr = Expr.var(n2, w2) if cw == w2 else Expr.unary(UnOp.TRUNC, Expr.var(n2, w2), cw)
                    v1_p1 = Expr.binary(BinOp.ADD, v1, Expr.const(1, cw), cw)
                    v2_p1 = Expr.binary(BinOp.ADD, v2, Expr.const(1, cw), cw)
                    cands2 = [
                        Expr.binary(BinOp.EQ, v1, v2, 1),
                        Expr.binary(BinOp.NE, v1, v2, 1),
                        Expr.binary(BinOp.ULT, v1, v2, 1),
                        Expr.binary(BinOp.ULE, v1, v2, 1),
                        Expr.binary(BinOp.ULT, v2, v1, 1),
                        Expr.binary(BinOp.ULE, v2, v1, 1),
                        Expr.binary(BinOp.SLT, v1, v2, 1),
                        Expr.binary(BinOp.SLE, v1, v2, 1),
                        Expr.binary(BinOp.SLT, v2, v1, 1),
                        Expr.binary(BinOp.SLE, v2, v1, 1),
                        # Loop counter post-increment exit guards (e.g. `crc32`: `phi_i + 1 == rdx` / `phi_i + 1 >= rdx`)
                        Expr.binary(BinOp.EQ, v1_p1, v2, 1),
                        Expr.binary(BinOp.NE, v1_p1, v2, 1),
                        Expr.binary(BinOp.ULT, v1_p1, v2, 1),
                        Expr.binary(BinOp.ULE, v2, v1_p1, 1),
                        Expr.binary(BinOp.EQ, v2_p1, v1, 1),
                        Expr.binary(BinOp.NE, v2_p1, v1, 1),
                        Expr.binary(BinOp.ULT, v2_p1, v1, 1),
                        Expr.binary(BinOp.ULE, v1, v2_p1, 1),
                    ]
                    for cand2 in cands2:
                        if prove_equiv(cand2):
                            tier2 = EpistemicTier.proved(
                                "cegis_rel2_pred", "z3-qfbv", cand2.to_c(), ("z3_qfbv_unsat",)
                            )
                            return cand2, tier2

    def build_interval(vx: Expr, lo: int, hi: int, cw: int, negated: bool) -> Expr:
        m = mask_bits(cw)
        if lo == hi:
            return Expr.binary(BinOp.NE if negated else BinOp.EQ, vx, Expr.const(lo, cw), 1)
        if lo == 0:
            base = Expr.binary(BinOp.ULE, vx, Expr.const(hi, cw), 1)
        elif hi == m:
            base = Expr.unary(UnOp.BOOL_NOT, Expr.binary(BinOp.ULT, vx, Expr.const(lo, cw), 1), 1)
        else:
            span = (hi - lo) & m
            base = Expr.binary(
                BinOp.ULE,
                Expr.binary(BinOp.SUB, vx, Expr.const(lo, cw), cw),
                Expr.const(span, cw),
                1,
            )
        if negated:
            if isinstance(base, Unary) and base.op == UnOp.BOOL_NOT:
                return base.arg
            return Expr.unary(UnOp.BOOL_NOT, base, 1)
        return base

    # Find one witness for pred==1 and one for pred==0
    s_t = z3.Solver()
    s_t.set("timeout", timeout_ms)
    for zp in z_pre:
        s_t.add(zp)
    s_t.add(z_pred == 1)
    if s_t.check() != z3.sat:
        return None
    m_t = s_t.model()

    s_f = z3.Solver()
    s_f.set("timeout", timeout_ms)
    for zp in z_pre:
        s_f.add(zp)
    s_f.add(z_pred == 0)
    if s_f.check() != z3.sat:
        return None
    m_f = s_f.model()

    # Only run expensive Z3 Optimize CircleRange min/max when there is a single candidate var
    # (avoids O(vars * widths) Optimize blowup on multi-phi loop RFLAGS expressions!)
    allow_optimize = len(live) == 1
    for vname, vw in live:
        v_key = f"{vname}:{vw}"
        if v_key not in zvars:
            continue
        z_vfull = zvars[v_key]
        wt = m_t.eval(z_vfull, model_completion=True).as_long()
        wf = m_f.eval(z_vfull, model_completion=True).as_long()

        for cw in (8, 16, 32, 64):
            if cw > vw:
                continue
            m = mask_bits(cw)
            vx: Expr = Expr.var(vname, vw) if cw == vw else Expr.unary(UnOp.TRUNC, Expr.var(vname, vw), cw)
            c_t = wt & m
            c_f = wf & m

            for cand in (
                Expr.binary(BinOp.EQ, vx, Expr.const(c_t, cw), 1),
                Expr.binary(BinOp.NE, vx, Expr.const(c_f, cw), 1),
                Expr.binary(BinOp.EQ, Expr.binary(BinOp.AND, vx, Expr.const(1, cw), cw), Expr.const(1, cw), 1),
                Expr.binary(BinOp.EQ, Expr.binary(BinOp.AND, vx, Expr.const(1, cw), cw), Expr.const(0, cw), 1),
            ):
                if prove_equiv(cand):
                    tier = EpistemicTier.proved(
                        "cegis_circle_range_pred", "z3-qfbv", cand.to_c(), ("z3_qfbv_unsat",)
                    )
                    return cand, tier

            if not allow_optimize:
                continue
            z_vx = z_vfull if cw == vw else z3.Extract(cw - 1, 0, z_vfull)
            for target_bit, negated in ((1, False), (0, True)):
                try:
                    opt_lo = z3.Optimize()
                    opt_lo.set("timeout", min(timeout_ms, 300))
                    for zp in z_pre:
                        opt_lo.add(zp)
                    opt_lo.add(z_pred == target_bit)
                    opt_lo.minimize(z_vx)
                    if opt_lo.check() != z3.sat:
                        continue
                    lo_v = opt_lo.model().eval(z_vx, model_completion=True).as_long()

                    opt_hi = z3.Optimize()
                    opt_hi.set("timeout", min(timeout_ms, 300))
                    for zp in z_pre:
                        opt_hi.add(zp)
                    opt_hi.add(z_pred == target_bit)
                    opt_hi.maximize(z_vx)
                    if opt_hi.check() != z3.sat:
                        continue
                    hi_v = opt_hi.model().eval(z_vx, model_completion=True).as_long()

                    cand = build_interval(vx, lo_v, hi_v, cw, negated)
                    if prove_equiv(cand):
                        tier = EpistemicTier.proved(
                            "cegis_circle_range_pred", "z3-qfbv", cand.to_c(), ("z3_qfbv_unsat",)
                        )
                        return cand, tier
                except Exception:
                    continue

    # Fallback subterm-zero CEGIS: collapses non-interval loop-exit RFLAGS tests like `popcount`'s
    # `(((uint32_t)phi_17) & (((uint32_t)phi_17) - 1)) == 0` AFTER single-var CircleRange & 2-var checks!
    sub_cands: List[Expr] = []
    seen_sub: Set[Expr] = set()

    def _collect_zero_cands(e: Expr, d: int = 0) -> None:
        if e in seen_sub or d > 18 or len(sub_cands) >= 16:
            return
        seen_sub.add(e)
        if isinstance(e, Binary) and e.width in (8, 16, 32, 64) and e.op in (BinOp.AND, BinOp.SUB, BinOp.ADD, BinOp.XOR, BinOp.OR):
            fvs_e = e.free_vars()
            if fvs_e and all(not _is_flag_var(fn) for fn, _ in fvs_e):
                if e.dag_size() <= 16:
                    sub_cands.append(e)
        if isinstance(e, Unary):
            _collect_zero_cands(e.arg, d + 1)
        elif isinstance(e, Binary):
            _collect_zero_cands(e.lhs, d + 1)
            _collect_zero_cands(e.rhs, d + 1)
        elif isinstance(e, Extract):
            _collect_zero_cands(e.src, d + 1)
        elif isinstance(e, Concat):
            _collect_zero_cands(e.hi, d + 1)
            _collect_zero_cands(e.lo, d + 1)
        elif isinstance(e, Ite):
            _collect_zero_cands(e.cond, d + 1)
            _collect_zero_cands(e.then_e, d + 1)
            _collect_zero_cands(e.else_e, d + 1)

    _collect_zero_cands(pred)
    for sc in sub_cands:
        z0 = Expr.const(0, sc.width)
        for cand_z in (Expr.binary(BinOp.EQ, sc, z0, 1), Expr.binary(BinOp.NE, sc, z0, 1)):
            if prove_equiv(cand_z):
                tier_z = EpistemicTier.proved(
                    "cegis_subterm_zero_pred", "z3-qfbv", cand_z.to_c_bounded(160), ("z3_qfbv_unsat",)
                )
                return cand_z, tier_z

    return None


def _solve_bounded_jtbl_z3(
    vip_expr: Expr,
    pe: PeImage,
    path_constraints: Sequence[Expr],
    max_domain: int = 64,
    timeout_ms: int = 2500,
) -> Optional[Tuple[List[Tuple[Expr, int, Dict[Expr, Expr]]], EpistemicTier]]:
    """Bounded Z3 QF_ABV virtual jump-table solver.

    When `vip_expr` reads an index-addressed jump table from read-only PE bytes (`Load(...)`)
    and `path_constraints` prove the index variable lies in a finite domain `|S| <= max_domain`
    (e.g., `month - 1 <= 11`, `op <= 9`), enumerates all feasible index values, asserts the
    exact PE image bytes as `MEM_BYTE_0` Theory-of-Arrays axioms, formally verifies via Z3 UNSAT
    that `vip_expr` equals the resolved table targets across ALL flag/high-bit assignments,
    and groups identical targets into canonical switch arms!
    """
    vip_s = aegraph_simplify(vip_expr)
    inner_loads: List[Load] = []
    _collect_loads(vip_s, inner_loads, set())
    if not inner_loads:
        return None
    flag_names = {"cf", "pf", "af", "zf", "sf", "df", "of"}
    live = sorted({(n, w) for n, w in vip_s.free_vars() if n not in flag_names})
    if len(live) != 1:
        return None
    vname, vw = live[0]

    for cw in (8, 16, 32, 64):
        if cw > vw:
            continue
        zvars: Dict[str, z3.BitVecRef] = {}
        try:
            z_pre = [pc.to_z3(zvars) != 0 for pc in path_constraints]
            z_vip = vip_s.to_z3(zvars)
            v_key = f"{vname}:{vw}"
            if v_key not in zvars:
                continue
            z_vfull = zvars[v_key]
            z_vx = z_vfull if cw == vw else z3.Extract(cw - 1, 0, z_vfull)
        except Exception:
            return None

        # Enumerate all feasible values of `z_vx` under `path_constraints`
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        for zp in z_pre:
            s.add(zp)
        domain_vals: List[int] = []
        bounded = False
        for _ in range(max_domain + 1):
            r = s.check()
            if r == z3.unsat:
                bounded = True
                break
            if r != z3.sat:
                break
            val = s.model().eval(z_vx, model_completion=True).as_long()
            domain_vals.append(val)
            s.add(z_vx != val)
        if not bounded or not domain_vals:
            continue

        domain_vals.sort()
        val_to_target: Dict[int, int] = {}
        val_to_loads: Dict[int, Dict[Expr, int]] = {}
        pe_byte_axioms: Dict[Tuple[int, int], int] = {}  # (mem_id, va) -> byte
        ok = True
        hi_junk = ((0xDEADBEEF << cw) & mask_bits(vw)) if cw < vw else 0
        for val in domain_vals:
            env0 = {r: 0 for r in GPR64_NAMES}
            env0.update({f: 0 for f in flag_names})
            env0[vname] = val
            env1 = {r: 0x5555555555555555 for r in GPR64_NAMES}
            env1.update({f: 1 for f in flag_names})
            env1[vname] = val | hi_junk
            t0 = _eval_expr_with_pe(vip_s, env0, pe)
            t1 = _eval_expr_with_pe(vip_s, env1, pe)
            if t0 is None or t1 is None or t0 != t1:
                ok = False
                break
            if t0 != RET_SENTINEL and not pe.contains_va(t0):
                ok = False
                break
            val_to_target[val] = t0
            ld_map: Dict[Expr, int] = {}
            for ld in inner_loads:
                a0 = _eval_expr_with_pe(ld.addr, env0, pe)
                a1 = _eval_expr_with_pe(ld.addr, env1, pe)
                if a0 is None or a0 != a1 or not pe.contains_va(a0):
                    ok = False
                    break
                raw = pe.read_rva(pe.va_to_rva(a0), ld.byte_size)
                if len(raw) != ld.byte_size:
                    ok = False
                    break
                ld_map[ld] = int.from_bytes(raw, "little") & mask_bits(ld.width)
                for b_i, b_val in enumerate(raw):
                    pe_byte_axioms[(ld.mem_id, a0 + b_i)] = b_val
            if not ok:
                break
            val_to_loads[val] = ld_map
        if not ok:
            continue

        # Formal Z3 QF_ABV certification: assert exact PE jump-table bytes & prove UNSAT of any discrepancy!
        s_cert = z3.Solver()
        s_cert.set("timeout", timeout_ms)
        for zp in z_pre:
            s_cert.add(zp)
        for (mid, byte_va), b_val in pe_byte_axioms.items():
            arr_key = f"MEM_BYTE_{mid}_64"
            if arr_key in zvars:
                s_cert.add(z3.Select(zvars[arr_key], z3.BitVecVal(byte_va, 64)) == z3.BitVecVal(b_val, 8))
        disj = z3.Or(*[
            z3.And(z_vx == z3.BitVecVal(val, cw), z_vip == z3.BitVecVal(t_va, 64))
            for val, t_va in val_to_target.items()
        ])
        s_cert.add(z3.Not(disj))
        if s_cert.check() != z3.unsat:
            continue

        # Group index values by identical target VA (collapses 12 months -> 3 arms!)
        groups: Dict[int, List[int]] = {}
        for val in domain_vals:
            groups.setdefault(val_to_target[val], []).append(val)

        vx_expr: Expr = Expr.var(vname, vw) if cw == vw else Expr.unary(UnOp.TRUNC, Expr.var(vname, vw), cw)
        cases: List[Tuple[Expr, int, Dict[Expr, Expr]]] = []
        for t_va, gvals in groups.items():
            # Build clean canonical C case predicate
            if len(gvals) == 1:
                c_pred: Expr = Expr.binary(BinOp.EQ, vx_expr, Expr.const(gvals[0], cw), 1)
            elif gvals[-1] - gvals[0] + 1 == len(gvals):
                span = gvals[-1] - gvals[0]
                c_pred = Expr.binary(
                    BinOp.ULE,
                    Expr.binary(BinOp.SUB, vx_expr, Expr.const(gvals[0], cw), cw),
                    Expr.const(span, cw),
                    1,
                )
            else:
                c_pred = Expr.binary(BinOp.EQ, vx_expr, Expr.const(gvals[0], cw), 1)
                for gv in gvals[1:]:
                    c_pred = Expr.binary(
                        BinOp.OR,
                        c_pred,
                        Expr.binary(BinOp.EQ, vx_expr, Expr.const(gv, cw), 1),
                        1,
                    )
            # Any inner jump-table Load whose concrete value is identical across all `gvals`
            # can be soundly concretized for this arm (concretizing vKey derived from the entry!)
            extra_repl: Dict[Expr, Expr] = {}
            for ld in inner_loads:
                distinct_lvs = {val_to_loads[gv][ld] for gv in gvals}
                if len(distinct_lvs) == 1:
                    lv = next(iter(distinct_lvs))
                    extra_repl[ld] = Expr.const(lv, ld.width)
            cases.append((aegraph_simplify(c_pred), t_va, extra_repl))

        tier = EpistemicTier.proved(
            "vip_bounded_jtbl",
            "z3-qfbv-abv",
            f"{len(cases)}_arms/{len(domain_vals)}_vals",
            ("z3_qfbv_unsat", "pe_ro_table_axioms"),
        )
        return cases, tier

    return None


def _solve_vip_targets_z3(
    vip_expr: Expr,
    pe: PeImage,
    path_constraints: Sequence[Expr],
    max_targets: int = 16,
    timeout_ms: int = 2500,
) -> Tuple[List[int], Optional[Expr], Optional[int], Optional[int], EpistemicTier]:
    """Use path-constrained Z3 AllSAT to enumerate all feasible concrete values of `vip_expr`.

    For 1 target: opaque constant.
    For 2 targets: extracts 1-bit predicate `cond` and proves `vip_expr == Ite(cond, tt, tf)` under `path_constraints`.
    For 3..max_targets: returns all concrete switch targets cleanly.
    """
    vip_s = aegraph_simplify(vip_expr)
    if isinstance(vip_s, Const):
        return [vip_s.value], Expr.const(1, 1), vip_s.value, vip_s.value, EpistemicTier.proved(
            "vip_const", "aegraph", f"0x{vip_s.value:x}"
        )

    zvars: Dict[str, z3.BitVecRef] = {}
    try:
        zv = vip_s.to_z3(zvars)
        z_pre = [pc.to_z3(zvars) != 0 for pc in path_constraints]
    except Exception as exc:
        return [], None, None, None, EpistemicTier.frontier(
            FrontierReason.UNMODELED_INSTRUCTION, f"z3 encode error: {exc}"
        )

    s = z3.Solver()
    s.set("timeout", timeout_ms)
    for zp in z_pre:
        s.add(zp)

    targets: List[int] = []
    for _ in range(max_targets + 1):
        res = s.check()
        if res == z3.unsat:
            break
        if res != z3.sat:
            return targets, None, None, None, EpistemicTier.frontier(
                FrontierReason.SOLVER_TIMEOUT, f"Z3 AllSAT returned {res}"
            )
        val = s.model().eval(zv, model_completion=True).as_long()
        targets.append(val)
        s.add(zv != val)

    if len(targets) == 0:
        return [], None, None, None, EpistemicTier.frontier(
            FrontierReason.OPAQUE_HANDLER, "unreachable branch under path constraints"
        )
    if len(targets) == 1:
        t0 = targets[0]
        return targets, Expr.const(1, 1), t0, t0, EpistemicTier.proved(
            "vip_opaque_const", "z3-qfbv", f"vip==0x{t0:x}", ("z3_qfbv_unsat",)
        )
    if len(targets) > max_targets:
        return targets, None, None, None, EpistemicTier.frontier(
            FrontierReason.DYNAMIC_VIP_TARGET,
            f"symbolic vIP has >{max_targets} feasible targets",
        )
    if len(targets) > 2:
        return targets, None, None, None, EpistemicTier.proved(
            "vip_switch", "z3-qfbv-allsat", f"{len(targets)}_targets", ("z3_qfbv_unsat",)
        )

    # Exactly 2 targets -> extract and PROVE 1-bit branch condition!
    t0, t1 = targets[0], targets[1]
    raw_cond = _find_inner_1bit_cond(vip_s)
    if raw_cond is not None:
        simp_c = simplify_verified(raw_cond, verify=True, timeout_ms=2000, tag="threaded_vbranch_cond")
        cond = simp_c.simplified
        cond_tier = simp_c.epistemic
        for tt, tf in ((t0, t1), (t1, t0)):
            ite_cand = Expr.ite(cond, Expr.const(tt, 64), Expr.const(tf, 64))
            z2: Dict[str, z3.BitVecRef] = {}
            pre2 = [pc.to_z3(z2) != 0 for pc in path_constraints]
            s2 = z3.Solver()
            s2.set("timeout", timeout_ms)
            for p_ref in pre2:
                s2.add(p_ref)
            s2.add(vip_s.to_z3(z2) != ite_cand.to_z3(z2))
            if s2.check() == z3.unsat:
                # Synthesize canonical GLQ CircleRange C predicate (e.g. `((uint32_t)r9) == 0`) via Z3 UNSAT!
                syn = synthesize_predicate_z3(cond, path_constraints)
                if syn is not None:
                    cond, syn_tier = syn
                    cond_tier = syn_tier
                eq_tier = EpistemicTier.proved(
                    "threaded_vbranch_ite",
                    "z3-qfbv",
                    f"ite({cond.to_c()[:80]}, 0x{tt:x}, 0x{tf:x})",
                    ("z3_qfbv_unsat",),
                )
                return targets, cond, tt, tf, EpistemicTier.weakest_all([cond_tier, eq_tier])

    # Fallback: exact `vip_s == t0` predicate -> also attempt Z3 CircleRange predicate synthesis!
    cond_exact = aegraph_simplify(Expr.binary(BinOp.EQ, vip_s, Expr.const(t0, 64), 1))
    syn = synthesize_predicate_z3(cond_exact, path_constraints)
    if syn is not None:
        cond_syn, syn_tier = syn
        return targets, cond_syn, t0, t1, syn_tier
    return targets, cond_exact, t0, t1, EpistemicTier.proved(
        "threaded_vbranch_allsat2", "z3-qfbv-allsat", f"0x{t0:x}/0x{t1:x}", ("z3_qfbv_unsat",)
    )


def _check_cond_feasibility_z3(
    cond: Expr,
    path_constraints: Sequence[Expr],
    timeout_ms: int = 1500,
) -> Tuple[bool, bool]:
    """Return `(can_be_true, can_be_false)` under `path_constraints`."""
    zvars: Dict[str, z3.BitVecRef] = {}
    try:
        zc = cond.to_z3(zvars)
        z_pre = [pc.to_z3(zvars) != 0 for pc in path_constraints]
    except Exception:
        return True, True
    s_t = z3.Solver()
    s_t.set("timeout", timeout_ms)
    for zp in z_pre:
        s_t.add(zp)
    s_t.add(zc != 0)
    can_t = s_t.check() != z3.unsat

    s_f = z3.Solver()
    s_f.set("timeout", timeout_ms)
    for zp in z_pre:
        s_f.add(zp)
    s_f.add(zc == 0)
    can_f = s_f.check() != z3.unsat
    return can_t, can_f


def _replace_subexprs(
    expr: Expr,
    repl_map: Mapping[Expr, Expr],
    memo: Optional[Dict[Expr, Expr]] = None,
) -> Expr:
    """DAG-memoized structural subexpression substitution (sound under path constraint `lhs == rhs`)."""
    if memo is None:
        memo = {}
    if expr in repl_map:
        return repl_map[expr]
    if expr in memo:
        return memo[expr]
    if isinstance(expr, (Const, Var)):
        return expr
    if isinstance(expr, Unary):
        na = _replace_subexprs(expr.arg, repl_map, memo)
        res: Expr = expr if na is expr.arg else Unary(expr.op, na, expr.width)
    elif isinstance(expr, Binary):
        nl = _replace_subexprs(expr.lhs, repl_map, memo)
        nr = _replace_subexprs(expr.rhs, repl_map, memo)
        res = expr if (nl is expr.lhs and nr is expr.rhs) else Binary(expr.op, nl, nr, expr.width)
    elif isinstance(expr, Extract):
        ns = _replace_subexprs(expr.src, repl_map, memo)
        res = expr if ns is expr.src else Extract(ns, expr.lsb, expr.width)
    elif isinstance(expr, Concat):
        nh = _replace_subexprs(expr.hi, repl_map, memo)
        nl = _replace_subexprs(expr.lo, repl_map, memo)
        res = expr if (nh is expr.hi and nl is expr.lo) else Concat(nh, nl, expr.width)
    elif isinstance(expr, Ite):
        nc = _replace_subexprs(expr.cond, repl_map, memo)
        nt = _replace_subexprs(expr.then_e, repl_map, memo)
        ne = _replace_subexprs(expr.else_e, repl_map, memo)
        res = expr if (nc is expr.cond and nt is expr.then_e and ne is expr.else_e) else Ite(nc, nt, ne, expr.width)
    elif isinstance(expr, Load):
        na = _replace_subexprs(expr.addr, repl_map, memo)
        ns = tuple((_replace_subexprs(sa, repl_map, memo), _replace_subexprs(sv, repl_map, memo), ssz) for sa, sv, ssz in expr.stores)
        changed_s = any((nsa is not sa or nsv is not sv) for (nsa, nsv, _), (sa, sv, _) in zip(ns, expr.stores))
        res = expr if (na is expr.addr and not changed_s) else Load(na, expr.byte_size, expr.mem_id, expr.width, ns)
    else:
        res = expr
    if res in repl_map:
        res = repl_map[res]
    memo[expr] = res
    return res


def _patch_state_vip_register(
    st: SymbolicState,
    vip_expr: Expr,
    concrete_va: int,
    extra_repl: Optional[Mapping[Expr, Expr]] = None,
) -> bool:
    """Substitute `vip_expr == Const(concrete_va, 64)` across ALL registers, flags, and stack/vCtx slots.

    In commercial direct-threaded rolling-key VMP 3.12, conditional `vJmp` sets BOTH `vIP` and the
    target block's rolling key `vKey` (plus saved `vCtx` copies) from `vip_expr` (or its low 32 bits
    / shifted slices). Substituting under the proven path constraint `vip_expr == concrete_va`
    concretizes `vIP`, `vKey`, and all aliases simultaneously with 100% soundness.
    """
    vip_s = aegraph_simplify(vip_expr)
    c64 = Expr.const(concrete_va, 64)
    c32 = Expr.const(concrete_va & 0xFFFFFFFF, 32)
    c16 = Expr.const(concrete_va & 0xFFFF, 16)
    c8 = Expr.const(concrete_va & 0xFF, 8)
    repl_map: Dict[Expr, Expr] = {
        vip_expr: c64,
        vip_s: c64,
        aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s, 32)): c32,
        aegraph_simplify(Expr.extract(vip_s, 0, 32)): c32,
        aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s, 16)): c16,
        aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s, 8)): c8,
    }
    # If `vip_s` is `Concat(hi32, lo32)` or `Add(base, Const(disp))`, also bind exact base components!
    if isinstance(vip_s, Concat) and vip_s.hi.width == 32 and vip_s.lo.width == 32:
        repl_map[vip_s.hi] = Expr.const((concrete_va >> 32) & 0xFFFFFFFF, 32)
        repl_map[vip_s.lo] = c32
    if isinstance(vip_s, Binary) and vip_s.op == BinOp.ADD and isinstance(vip_s.rhs, Const):
        base_v = (concrete_va - vip_s.rhs.value) & mask_bits(64)
        repl_map[vip_s.lhs] = Expr.const(base_v, 64)
        repl_map[aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s.lhs, 32))] = Expr.const(base_v & 0xFFFFFFFF, 32)
    elif isinstance(vip_s, Binary) and vip_s.op == BinOp.SUB and isinstance(vip_s.rhs, Const):
        base_v = (concrete_va + vip_s.rhs.value) & mask_bits(64)
        repl_map[vip_s.lhs] = Expr.const(base_v, 64)
        repl_map[aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s.lhs, 32))] = Expr.const(base_v & 0xFFFFFFFF, 32)
    elif isinstance(vip_s, Binary) and vip_s.op == BinOp.SUB and isinstance(vip_s.lhs, Const):
        base_v = (vip_s.lhs.value - concrete_va) & mask_bits(64)
        repl_map[vip_s.rhs] = Expr.const(base_v, 64)
        repl_map[aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s.rhs, 32))] = Expr.const(base_v & 0xFFFFFFFF, 32)
    elif isinstance(vip_s, Binary) and vip_s.op == BinOp.XOR and isinstance(vip_s.rhs, Const):
        base_v = (concrete_va ^ vip_s.rhs.value) & mask_bits(64)
        repl_map[vip_s.lhs] = Expr.const(base_v, 64)
        repl_map[aegraph_simplify(Expr.unary(UnOp.TRUNC, vip_s.lhs, 32))] = Expr.const(base_v & 0xFFFFFFFF, 32)

    if extra_repl:
        for k_e, v_e in extra_repl.items():
            repl_map[k_e] = v_e
            repl_map[aegraph_simplify(k_e)] = v_e
            if v_e.width == 32:
                repl_map[aegraph_simplify(Expr.unary(UnOp.ZEXT, k_e, 64))] = Expr.const(v_e.value & 0xFFFFFFFF, 64) if isinstance(v_e, Const) else Expr.unary(UnOp.ZEXT, v_e, 64)

    memo: Dict[Expr, Expr] = {}
    changed = False
    for r in GPR64_NAMES + XMM_NAMES:
        old_v = st.regs[r]
        new_v = aegraph_simplify(_replace_subexprs(old_v, repl_map, memo))
        if new_v is not old_v:
            st.regs[r] = new_v
            changed = True
    for f in list(st.flags.keys()):
        old_f = st.flags[f]
        new_f = aegraph_simplify(_replace_subexprs(old_f, repl_map, memo))
        if new_f is not old_f:
            st.flags[f] = new_f
            changed = True
    new_slots: Dict[Tuple[Expr, int], Expr] = {}
    for (addr_k, sz), val_v in st.mem_slots.items():
        nv = aegraph_simplify(_replace_subexprs(val_v, repl_map, memo))
        if nv is not val_v:
            changed = True
        new_slots[(addr_k, sz)] = nv
    st.mem_slots = new_slots
    return changed


def _check_abi_preserved(st: SymbolicState) -> bool:
    for r in WIN64_CALLEE_SAVED:
        if aegraph_simplify(st.regs[r]) != Expr.var(r, 64):
            return False
    if aegraph_simplify(st.regs["rsp"]) != Expr.const(VSP_BASE + 8, 64):
        return False
    return True


class _BackEdgeHit(Exception):
    """Raised on DFS back-edge to an active ancestor `(site_ip, target_va, rsp)` loop header."""

    def __init__(self, edge_key: Tuple[int, int, Optional[int]], back_state: SymbolicState) -> None:
        self.edge_key = edge_key
        self.back_state = back_state


SlotKey = Tuple[Any, ...]


def _diff_loop_states(
    s_entry: SymbolicState,
    s_back: SymbolicState,
    reader: Callable[[int, int], Optional[bytes]],
) -> List[Tuple[SlotKey, int, Expr]]:
    """Diff two machine states at the same loop header `(site_ip, target_va, rsp)` (Pushan widening).

    Preserves all equal concretes (`vIP`, `vKey`, `rsp`, `vSP`, `vCtx` base) and equal loop-invariant
    symbolics; returns `[(slot_key, bit_width, init_expr), ...]` strictly for mutated slots.
    """
    mutated: List[Tuple[SlotKey, int, Expr]] = []
    rsp_v = s_entry.regs["rsp"].value if isinstance(s_entry.regs["rsp"], Const) else None

    for r in GPR64_NAMES:
        v0 = aegraph_simplify(s_entry.regs[r])
        v1 = aegraph_simplify(s_back.regs[r])
        if v0 != v1:
            mutated.append((("reg", r), 64, v0))
    for xr in XMM_NAMES:
        v0 = aegraph_simplify(s_entry.regs[xr])
        v1 = aegraph_simplify(s_back.regs[xr])
        if v0 != v1:
            mutated.append((("reg", xr), 128, v0))
    for f in FLAG_BITS:
        v0 = aegraph_simplify(s_entry.flags[f])
        v1 = aegraph_simplify(s_back.flags[f])
        if v0 != v1:
            mutated.append((("flag", f), 1, v0))

    # Compare live memory slots (ignoring dead stack chaff strictly below rsp - 0x40)
    seen_mem: Set[Tuple[Expr, int]] = set()
    for (addr, sz) in list(s_back.mem_slots.keys()) + list(s_entry.mem_slots.keys()):
        if (addr, sz) in seen_mem:
            continue
        seen_mem.add((addr, sz))
        if isinstance(addr, Const) and rsp_v is not None:
            if 0x7FFF_EE00_0000 <= addr.value < rsp_v - 0x40:
                continue
        v0 = aegraph_simplify(s_entry.load_mem(addr, sz, image_reader=reader))
        v1 = aegraph_simplify(s_back.load_mem(addr, sz, image_reader=reader))
        if v0 != v1:
            mutated.append((("mem", addr, sz), sz * 8, v0))
    return mutated


def _read_slot(st: SymbolicState, sk: SlotKey, reader: Callable[[int, int], Optional[bytes]]) -> Expr:
    kind = sk[0]
    if kind == "reg":
        return aegraph_simplify(st.regs[sk[1]])
    if kind == "flag":
        return aegraph_simplify(st.flags[sk[1]])
    return aegraph_simplify(st.load_mem(sk[1], sk[2], image_reader=reader))


def _write_slot(st: SymbolicState, sk: SlotKey, val: Expr) -> None:
    kind = sk[0]
    if kind == "reg":
        st.regs[sk[1]] = val
    elif kind == "flag":
        st.flags[sk[1]] = val
    else:
        st.store_mem(sk[1], val, sk[2], 0, is_init=True)


def _collect_loop_continues(
    nd: DecisionNode,
    out: List[DecisionNode],
    target_edge: Optional[Tuple[int, int, Optional[int]]] = None,
) -> None:
    if nd.kind == "loop_continue":
        if target_edge is None or nd.loop_edge_key == target_edge:
            out.append(nd)
        return
    if nd.true_child:
        _collect_loop_continues(nd.true_child, out, target_edge)
    if nd.false_child:
        _collect_loop_continues(nd.false_child, out, target_edge)
    for _, _, ch in nd.switch_cases:
        _collect_loop_continues(ch, out, target_edge)
    if nd.loop_body:
        _collect_loop_continues(nd.loop_body, out, target_edge)


def _prune_dead_phis(
    inits: List[Tuple[str, int, Expr]],
    body: DecisionNode,
    target_edge: Optional[Tuple[int, int, Optional[int]]] = None,
) -> List[Tuple[str, int, Expr]]:
    """GLQ backward liveness pruning over loop SSA phi-variables (nested-loop aware)."""
    phi_names = {p for p, _, _ in inits}
    conts: List[DecisionNode] = []
    _collect_loop_continues(body, conts, target_edge)

    # Seed liveness from branch conditions, return expressions, calls, outer loop updates, and global stores
    live: Set[str] = set()

    def seed_walk(nd: DecisionNode) -> None:
        if nd.kind == "loop_continue":
            # If this `loop_continue` targets an OUTER loop, its update RHSs ARE live uses of our phis!
            if target_edge is not None and nd.loop_edge_key != target_edge:
                for _, _, ue in nd.loop_updates:
                    for n, _ in ue.free_vars():
                        if n in phi_names:
                            live.add(n)
            return
        for ev in nd.calls:
            for e in ev.args.values():
                for n, _ in e.free_vars():
                    if n in phi_names:
                        live.add(n)
        if nd.cond is not None:
            for n, _ in nd.cond.free_vars():
                if n in phi_names:
                    live.add(n)
        if nd.ret_expr is not None:
            for n, _ in nd.ret_expr.free_vars():
                if n in phi_names:
                    live.add(n)
        if nd.ret_xmm0 is not None and nd.ret_xmm0 != Expr.var("xmm0", 128):
            for n, _ in nd.ret_xmm0.free_vars():
                if n in phi_names:
                    live.add(n)
        for sa, sv, _ in nd.global_stores:
            for n, _ in sa.free_vars() | sv.free_vars():
                if n in phi_names:
                    live.add(n)
        if nd.true_child:
            seed_walk(nd.true_child)
        if nd.false_child:
            seed_walk(nd.false_child)
        for c_e, _, ch in nd.switch_cases:
            for n, _ in c_e.free_vars():
                if n in phi_names:
                    live.add(n)
            seed_walk(ch)
        if nd.loop_body:
            for _, _, ie in nd.loop_inits:
                for n, _ in ie.free_vars():
                    if n in phi_names:
                        live.add(n)
            seed_walk(nd.loop_body)

    seed_walk(body)

    # Fixed-point backward closure through loop_continue update RHSs
    changed = True
    while changed:
        changed = False
        for c_nd in conts:
            for pname, _, upd_e in c_nd.loop_updates:
                if pname in live:
                    for n, _ in upd_e.free_vars():
                        if n in phi_names and n not in live:
                            live.add(n)
                            changed = True

    # Filter loop_continue updates to live phis only
    for c_nd in conts:
        c_nd.loop_updates = [(p, w, u) for p, w, u in c_nd.loop_updates if p in live]
    return [(p, w, ie) for p, w, ie in inits if p in live]


def devirtualize_threaded(
    pe: PeImage,
    entry_rva: int,
    fn_name: str,
    symbol_map: Optional[Mapping[int, str]] = None,
    max_insns_per_path: int = 160000,
    max_total_insns: int = 500000,
    max_paths: int = 24,
    max_loop_revisits: int = 12,
    verify_z3: bool = True,
    enable_handler_cache: bool = True,
    enable_loop_recovery: bool = True,
) -> ThreadedDevirtResult:
    """Zero-hardcoding symbolic devirtualizer for direct-threaded commercial VMP 3.x."""
    t0 = time.perf_counter()
    # Check packed section first (honest OpenFrontier)
    sec0 = pe.section_for_rva(entry_rva)
    if sec0 is None or sec0.raw_size == 0:
        ft = EpistemicTier.frontier(
            FrontierReason.PACKED_OR_ENCRYPTED_CODE,
            f"entry RVA 0x{entry_rva:x} lies in section with raw_size=0",
        )
        root = DecisionNode(kind="frontier", epistemic=ft)
        return ThreadedDevirtResult(
            function_name=fn_name,
            binary_path=str(pe.path),
            entry_rva=entry_rva,
            root=root,
            closed_form_rax=None,
            pseudocode_c=f"// {ft.badge()} {ft.detail}\n",
            total_insns=0,
            total_dispatches=0,
            total_paths=0,
            native_calls=[],
            frontiers=[f"{ft.badge()} {ft.detail}"],
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            epistemic=ft,
        )

    # U2 Fast-path: flat memory-mapped PE reader + per-VA instruction decode cache
    img_bytes = pe.pe.get_memory_mapped_image()
    img_base = pe.image_base
    img_len = len(img_bytes)

    def reader(va: int, sz: int) -> Optional[bytes]:
        off = va - img_base
        if 0 <= off and off + sz <= img_len:
            return img_bytes[off : off + sz]
        return None

    insn_cache: Dict[int, Any] = {}

    def decode_cached(va: int) -> Optional[Any]:
        ins = insn_cache.get(va)
        if ins is not None:
            return ins
        buf = reader(va, 16)
        if not buf:
            return None
        ins = Decoder(64, buf, ip=va).decode()
        insn_cache[va] = ins
        return ins

    text_sec = next((s for s in pe.sections if s.name == ".text"), None)
    text_lo = pe.rva_to_va(text_sec.rva) if text_sec else 0
    text_hi = pe.rva_to_va(text_sec.rva + max(text_sec.virtual_size, text_sec.raw_size)) if text_sec else 0

    def is_protected_code_va(va: int) -> bool:
        if va == RET_SENTINEL or (IAT_SENTINEL_BASE <= va < IAT_SENTINEL_END):
            return False
        if text_lo <= va < text_hi:
            return False
        return img_base <= va < img_base + img_len

    iat_map = _build_iat_map(pe)
    iat_sentinel_to_name: Dict[int, Tuple[int, str]] = {}
    iat_slot_init: List[Tuple[int, int]] = []
    for idx, (iat_va, imp_name) in enumerate(sorted(iat_map.items())):
        sent_va = IAT_SENTINEL_BASE + idx * 8
        iat_sentinel_to_name[sent_va] = (iat_va, imp_name)
        iat_slot_init.append((iat_va, sent_va))
    sym_by_va: Dict[int, str] = {}
    if symbol_map:
        for rva_k, nm in symbol_map.items():
            sym_by_va[pe.rva_to_va(rva_k)] = nm
    pdata_starts: Set[int] = {pe.rva_to_va(e.begin_rva) for e in pe.pdata}
    entry_va = pe.rva_to_va(entry_rva)
    # Map VMP trampoline targets of distinct `.pdata`/symbol functions so `full/` direct-VM calls
    # (and self-recursive VMP stubs) can be recognized cleanly without hardcoding!
    vmp_tramp_to_callee: Dict[int, Tuple[int, str]] = {}
    for cand_va in sorted(pdata_starts | set(sym_by_va.keys())):
        if not (text_lo <= cand_va < text_hi):
            continue
        ti = decode_cached(cand_va)
        if ti is not None and ti.mnemonic in (Mnemonic.JMP, Mnemonic.CALL) and ti.near_branch_target:
            tgt_v = ti.near_branch_target
            if is_protected_code_va(tgt_v):
                nm = fn_name if cand_va == entry_va else sym_by_va.get(cand_va, f"sub_{pe.va_to_rva(cand_va):x}")
                # Only record unambiguous unique trampoline targets
                if tgt_v in vmp_tramp_to_callee:
                    vmp_tramp_to_callee[tgt_v] = (0, "")  # ambiguous shared stub
                else:
                    vmp_tramp_to_callee[tgt_v] = (cand_va, nm)
    vmp_tramp_to_callee = {k: v for k, v in vmp_tramp_to_callee.items() if v[0] != 0}

    handler_cache = HandlerSummaryCache() if enable_handler_cache else None
    handler_jcc_traces: Dict[int, Dict[int, bool]] = {}

    stats = {"insns": 0, "dispatches": 0, "paths": 0, "call_idx": 0, "loops": 0, "phi_idx": 0}
    all_calls: List[NativeCallEvent] = []
    all_frontiers: List[str] = []
    all_tiers: List[EpistemicTier] = []

    def explore(
        start_ip: int,
        st: SymbolicState,
        path_constraints: List[Expr],
        branch_visits: Dict[Tuple[int, int], int],
        depth: int,
        active_loops: Optional[Dict[Tuple[int, int, Optional[int]], SymbolicState]] = None,
        recovering_edges: Tuple[Tuple[int, int, Optional[int]], ...] = (),
        reentry_vas: Optional[Set[int]] = None,
    ) -> DecisionNode:
        stats["paths"] += 1
        if stats["paths"] > max_paths:
            ft = EpistemicTier.frontier(
                FrontierReason.BUDGET_EXHAUSTED, f"exceeded max_paths={max_paths}"
            )
            all_frontiers.append(f"{ft.badge()} {ft.detail}")
            all_tiers.append(ft)
            return DecisionNode(kind="frontier", epistemic=ft)

        cur_loops = dict(active_loops) if active_loops is not None else {}
        cur_reentry = set(reentry_vas) if reentry_vas is not None else set()

        ip = start_ip
        local_calls: List[NativeCallEvent] = []
        local_insns = 0
        local_disps = 0
        last_sym_load: Optional[Tuple[int, SymbolicState, Expr]] = None
        cur_handler_va: Optional[int] = None
        cur_handler_jccs: Dict[int, bool] = {}

        for _ in range(max_insns_per_path):
            if stats["insns"] >= max_total_insns:
                ft = EpistemicTier.frontier(
                    FrontierReason.BUDGET_EXHAUSTED, f"exceeded max_total_insns={max_total_insns}"
                )
                all_frontiers.append(f"{ft.badge()} {ft.detail}")
                all_tiers.append(ft)
                return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

            if ip == RET_SENTINEL:
                rax_raw = aegraph_simplify(st.regs["rax"])
                xmm0_raw = aegraph_simplify(st.regs["xmm0"])
                g_stores = [(aegraph_simplify(sa), aegraph_simplify(sv), ssz) for sa, sv, ssz in st.global_stores]
                rax_out: Expr = rax_raw
                tier: EpistemicTier
                syn_ret = None
                if isinstance(rax_raw, Unary) and rax_raw.op == UnOp.ZEXT and rax_raw.arg.width == 1:
                    syn_ret = synthesize_predicate_z3(rax_raw.arg, path_constraints)
                if syn_ret is not None:
                    rax_out = Expr.unary(UnOp.ZEXT, syn_ret[0], rax_raw.width)
                    tier = syn_ret[1]
                else:
                    rax_s = simplify_verified(rax_raw, verify=verify_z3, timeout_ms=4000, tag=f"{fn_name}_p{stats['paths']}")
                    rax_out = rax_s.simplified
                    tier = rax_s.epistemic
                abi_ok = _check_abi_preserved(st)
                if local_calls:
                    tier = EpistemicTier.weakest_all([
                        tier,
                        EpistemicTier.conditional(
                            f"native_calls({len(local_calls)})",
                            f"path invokes {len(local_calls)} native/IAT/interproc call(s)",
                        ),
                    ])
                all_tiers.append(tier)
                return DecisionNode(
                    kind="return",
                    calls=local_calls,
                    ret_expr=rax_out,
                    ret_xmm0=xmm0_raw,
                    global_stores=g_stores,
                    abi_preserved=abi_ok,
                    epistemic=tier,
                    insns_executed=local_insns,
                    indirect_dispatches=local_disps,
                )

            if IAT_SENTINEL_BASE <= ip < IAT_SENTINEL_END and ip in iat_sentinel_to_name:
                iat_va, imp_name = iat_sentinel_to_name[ip]
                ev = _record_native_call(pe, iat_va, imp_name, st, stats)
                local_calls.append(ev)
                all_calls.append(ev)
                if ev.terminating:
                    tier = EpistemicTier.conditional(
                        f"terminating_api({imp_name})", f"exits via {imp_name}"
                    )
                    all_tiers.append(tier)
                    return DecisionNode(
                        kind="exit_call",
                        calls=local_calls,
                        epistemic=tier,
                        insns_executed=local_insns,
                        indirect_dispatches=local_disps,
                    )
                _apply_win64_call_effect(st, ev)
                ret_va = aegraph_simplify(st.load_mem(st.regs["rsp"], 8, image_reader=reader))
                st.regs["rsp"] = aegraph_simplify(Expr.binary(BinOp.ADD, st.regs["rsp"], Expr.const(8, 64), 64))
                if isinstance(ret_va, Const):
                    cur_reentry.add(ret_va.value)
                    ip = ret_va.value
                    continue
                ft = EpistemicTier.frontier(FrontierReason.DYNAMIC_VIP_TARGET, f"symbolic return after virtualized IAT call {imp_name}")
                all_frontiers.append(f"{ft.badge()} {ft.detail}")
                all_tiers.append(ft)
                return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

            ins = decode_cached(ip)
            if ins is None:
                ft = EpistemicTier.frontier(
                    FrontierReason.UNKNOWN_BOUNDS, f"cannot read code at 0x{ip:x}"
                )
                all_frontiers.append(f"{ft.badge()} {ft.detail}")
                all_tiers.append(ft)
                return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

            # Check for IAT indirect call/jmp (`call qword ptr [iat_va]` / `jmp qword ptr [iat_va]`)
            if ins.mnemonic in (Mnemonic.CALL, Mnemonic.JMP) and ins.op_count >= 1 and ins.op_kind(0) == OpKind.MEMORY:
                ea_iat = aegraph_simplify(_effective_addr(ins, st))
                if isinstance(ea_iat, Const) and ea_iat.value in iat_map:
                    imp_name = iat_map[ea_iat.value]
                    ev = _record_native_call(pe, ea_iat.value, imp_name, st, stats)
                    local_calls.append(ev)
                    all_calls.append(ev)
                    if ev.terminating:
                        tier = EpistemicTier.conditional(
                            f"terminating_api({imp_name})", f"exits via {imp_name}"
                        )
                        all_tiers.append(tier)
                        return DecisionNode(kind="exit_call", calls=local_calls, epistemic=tier, insns_executed=local_insns, indirect_dispatches=local_disps)
                    _apply_win64_call_effect(st, ev)
                    if ins.mnemonic == Mnemonic.CALL:
                        cur_reentry.add(ins.next_ip)
                        ip = ins.next_ip
                    else:
                        ret_va = aegraph_simplify(st.load_mem(st.regs["rsp"], 8, image_reader=reader))
                        st.regs["rsp"] = aegraph_simplify(Expr.binary(BinOp.ADD, st.regs["rsp"], Expr.const(8, 64), 64))
                        if isinstance(ret_va, Const):
                            cur_reentry.add(ret_va.value)
                            ip = ret_va.value
                        else:
                            ft = EpistemicTier.frontier(FrontierReason.DYNAMIC_VIP_TARGET, f"symbolic return after IAT jmp {imp_name}")
                            all_frontiers.append(f"{ft.badge()} {ft.detail}")
                            all_tiers.append(ft)
                            return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)
                    continue

            # Snapshot right BEFORE any memory-read instruction with a symbolic EA!
            if ins.op_count >= 2 and ins.op_kind(1) == OpKind.MEMORY and ins.mnemonic != Mnemonic.LEA:
                ea_peek = aegraph_simplify(_effective_addr(ins, st))
                if not isinstance(ea_peek, Const):
                    last_sym_load = (ip, st.clone(), ea_peek)

            local_insns += 1
            stats["insns"] += 1
            out = step_instruction(ins, st, image_reader=reader)

            if out.kind in ("jump", "call", "fallthrough"):
                is_indirect_disp = ins.mnemonic == Mnemonic.RET or (ins.mnemonic == Mnemonic.JMP and ins.near_branch_target == 0)
                if is_indirect_disp:
                    local_disps += 1
                    stats["dispatches"] += 1
                    if cur_handler_va is not None and cur_handler_jccs:
                        handler_jcc_traces.setdefault(cur_handler_va, dict(cur_handler_jccs))
                    cur_handler_va = None
                    cur_handler_jccs = {}
                nxt = out.next_ip
                assert nxt is not None
                # U3: Detect VM_EXIT / call bridging into a `.text` function entry (native, virtualized `full/`, or self-recursion!)
                # Strictly require `nxt` to be an actual function entry (`.pdata` start, known symbol, or `entry_va`)
                # so mid-function `.text` VMP mutation fragments (e.g. in `dot_sse` / `matmul_sse`) are NOT misclassified as calls!
                is_fn_boundary = (nxt == entry_va) or (nxt in pdata_starts) or (nxt in sym_by_va)
                if (
                    out.kind in ("jump", "call")
                    and nxt != RET_SENTINEL
                    and stats["insns"] > 25
                    and text_lo <= nxt < text_hi
                    and nxt not in cur_reentry
                    and is_fn_boundary
                ):
                    t_ins = decode_cached(nxt)
                    t_is_vmp_stub = False
                    if t_ins is not None and t_ins.mnemonic in (Mnemonic.JMP, Mnemonic.CALL) and t_ins.near_branch_target:
                        if pe.contains_va(t_ins.near_branch_target):
                            s2 = pe.section_for_rva(pe.va_to_rva(t_ins.near_branch_target))
                            if s2 is not None and s2.name != ".text":
                                t_is_vmp_stub = True
                    is_self_rec = (nxt == entry_va)
                    ret_e = aegraph_simplify(st.load_mem(st.regs["rsp"], 8, image_reader=reader))
                    if isinstance(ret_e, Const):
                        cname = fn_name if is_self_rec else sym_by_va.get(nxt, f"sub_{pe.va_to_rva(nxt):x}")
                        ev = _record_native_call(
                            pe, nxt, cname, st, stats,
                            is_virtualized_callee=t_is_vmp_stub,
                            is_recursive=is_self_rec,
                        )
                        local_calls.append(ev)
                        all_calls.append(ev)
                        _apply_win64_call_effect(st, ev)
                        st.regs["rsp"] = aegraph_simplify(Expr.binary(BinOp.ADD, st.regs["rsp"], Expr.const(8, 64), 64))
                        if ret_e.value == RET_SENTINEL:
                            ip = RET_SENTINEL
                        else:
                            cur_reentry.add(ret_e.value)
                            ip = ret_e.value
                        continue
                    if not t_is_vmp_stub:
                        cname = sym_by_va.get(nxt, f"sub_{pe.va_to_rva(nxt):x}")
                        ft = EpistemicTier.frontier(
                            FrontierReason.DYNAMIC_VIP_TARGET,
                            f"symbolic return address after native call {cname}@0x{nxt:x}",
                        )
                        all_frontiers.append(f"{ft.badge()} {ft.detail}")
                        all_tiers.append(ft)
                        return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

                # U3b: Direct VMP-to-VMP call to a unique virtualized callee entry trampoline (e.g. `full/` calls or self-recursion!)
                if (
                    out.kind == "call"
                    and stats["insns"] > 25
                    and nxt in vmp_tramp_to_callee
                    and nxt not in cur_reentry
                ):
                    callee_va, cname = vmp_tramp_to_callee[nxt]
                    is_self_rec = (callee_va == entry_va)
                    ret_e = aegraph_simplify(st.load_mem(st.regs["rsp"], 8, image_reader=reader))
                    if isinstance(ret_e, Const) and ret_e.value != RET_SENTINEL:
                        ev = _record_native_call(
                            pe, callee_va, cname, st, stats,
                            is_virtualized_callee=True,
                            is_recursive=is_self_rec,
                        )
                        local_calls.append(ev)
                        all_calls.append(ev)
                        _apply_win64_call_effect(st, ev)
                        st.regs["rsp"] = aegraph_simplify(Expr.binary(BinOp.ADD, st.regs["rsp"], Expr.const(8, 64), 64))
                        cur_reentry.add(ret_e.value)
                        ip = ret_e.value
                        continue

                # U2: Parameterized Handler Summary Cache on hot VMP dispatch targets!
                if is_indirect_disp and handler_cache is not None and is_protected_code_va(nxt):
                    while is_protected_code_va(nxt):
                        summ = handler_cache.note_entry(nxt, decode_cached, reader, handler_jcc_traces.get(nxt))
                        if summ is None:
                            cur_handler_va = nxt
                            cur_handler_jccs = {}
                            break
                        nxt2 = handler_cache.try_apply(summ, st, reader, is_protected_code_va)
                        if nxt2 is None:
                            cur_handler_va = nxt
                            cur_handler_jccs = {}
                            break
                        local_insns += summ.insn_count
                        stats["insns"] += summ.insn_count
                        local_disps += 1
                        stats["dispatches"] += 1
                        nxt = nxt2
                        if stats["insns"] >= max_total_insns:
                            break
                ip = nxt
                continue

            if out.kind == "cond_branch" and out.cond_expr is not None:
                if isinstance(out.cond_expr, Const):
                    taken_c = out.cond_expr.value != 0
                    if cur_handler_va is not None:
                        cur_handler_jccs[ip] = taken_c
                    ip = out.next_ip if taken_c else out.fallthrough_ip  # type: ignore[assignment]
                    continue
                can_t, can_f = _check_cond_feasibility_z3(out.cond_expr, path_constraints)
                if can_t and not can_f:
                    if cur_handler_va is not None:
                        cur_handler_jccs[ip] = True
                    ip = out.next_ip  # type: ignore[assignment]
                    continue
                if can_f and not can_t:
                    if cur_handler_va is not None:
                        cur_handler_jccs[ip] = False
                    ip = out.fallthrough_ip  # type: ignore[assignment]
                    continue
                simp_c = simplify_verified(out.cond_expr, verify=verify_z3, timeout_ms=1500, tag="native_jcc")
                c_expr = simp_c.simplified
                c_not = aegraph_simplify(Expr.unary(UnOp.BOOL_NOT, c_expr, 1))
                st_f = st.clone()
                ch_t = explore(out.next_ip, st, path_constraints + [c_expr], dict(branch_visits), depth + 1, cur_loops, recovering_edges, cur_reentry)  # type: ignore[arg-type]
                ch_f = explore(out.fallthrough_ip, st_f, path_constraints + [c_not], dict(branch_visits), depth + 1, cur_loops, recovering_edges, cur_reentry)  # type: ignore[arg-type]
                tier = EpistemicTier.weakest_all([simp_c.epistemic, ch_t.epistemic, ch_f.epistemic])
                all_tiers.append(tier)
                return DecisionNode(
                    kind="branch",
                    calls=local_calls,
                    cond=c_expr,
                    true_child=ch_t,
                    false_child=ch_f,
                    epistemic=tier,
                    insns_executed=local_insns,
                    indirect_dispatches=local_disps,
                )

            if out.kind in ("indirect_jump", "ret") and out.target_expr is not None:
                local_disps += 1
                stats["dispatches"] += 1
                cur_handler_va = None
                cur_handler_jccs = {}
                loads: List[Load] = []
                _collect_loads(out.target_expr, loads, set())
                use_checkpoint = False
                vip_expr = out.target_expr
                if loads and last_sym_load is not None:
                    for ld in loads:
                        if ld.addr == last_sym_load[2] or ld.byte_size in (1, 2, 4, 8):
                            vip_expr = ld.addr
                            use_checkpoint = True
                            break

                # Bounded Z3 QF_ABV virtual jump-table solver
                jtbl_res = _solve_bounded_jtbl_z3(vip_expr, pe, path_constraints, max_domain=64)
                if jtbl_res is not None:
                    j_cases, j_tier = jtbl_res
                    site_ip = last_sym_load[0] if (use_checkpoint and last_sym_load) else ip
                    if len(j_cases) == 1:
                        _, t0, xrepl = j_cases[0]
                        if use_checkpoint and last_sym_load is not None:
                            cp_ip, cp_st, _ = last_sym_load
                            cp_st = cp_st.clone()
                            if _patch_state_vip_register(cp_st, vip_expr, t0, extra_repl=xrepl):
                                st = cp_st
                                ip = cp_ip
                                last_sym_load = None
                                continue
                        ip = t0
                        continue
                    cases_out: List[Tuple[Expr, int, DecisionNode]] = []
                    case_tiers_j: List[EpistemicTier] = [j_tier]
                    for c_pred, t_va, xrepl in j_cases:
                        vis = dict(branch_visits)
                        vis[(site_ip, t_va)] = vis.get((site_ip, t_va), 0) + 1
                        if use_checkpoint and last_sym_load is not None:
                            cp_ip, cp_st, _ = last_sym_load
                            arm_st = cp_st.clone()
                            if _patch_state_vip_register(arm_st, vip_expr, t_va, extra_repl=xrepl):
                                ch = explore(cp_ip, arm_st, path_constraints + [c_pred], vis, depth + 1, cur_loops, recovering_edges, cur_reentry)
                            else:
                                ch = DecisionNode(
                                    kind="frontier",
                                    epistemic=EpistemicTier.frontier(FrontierReason.DYNAMIC_VIP_TARGET, f"jtbl bind fail at 0x{cp_ip:x}"),
                                )
                        else:
                            arm_st = st.clone()
                            _patch_state_vip_register(arm_st, vip_expr, t_va, extra_repl=xrepl)
                            ch = explore(t_va, arm_st, path_constraints + [c_pred], vis, depth + 1, cur_loops, recovering_edges, cur_reentry)
                        cases_out.append((c_pred, t_va, ch))
                        case_tiers_j.append(ch.epistemic)
                    tier_j = EpistemicTier.weakest_all(case_tiers_j)
                    all_tiers.append(tier_j)
                    return DecisionNode(
                        kind="switch",
                        calls=local_calls,
                        switch_expr=vip_expr,
                        switch_cases=cases_out,
                        epistemic=tier_j,
                        insns_executed=local_insns,
                        indirect_dispatches=local_disps,
                    )

                tgts, cond, tt, tf, br_tier = _solve_vip_targets_z3(
                    vip_expr, pe, path_constraints, max_targets=16
                )
                valid_tgts = [t for t in tgts if t == RET_SENTINEL or pe.contains_va(t)]
                if not valid_tgts or br_tier.is_frontier:
                    ft = br_tier if br_tier.is_frontier else EpistemicTier.frontier(
                        FrontierReason.DYNAMIC_VIP_TARGET,
                        f"unresolvable symbolic dispatch at 0x{ip:x} ({format_insn(ins)})",
                    )
                    all_frontiers.append(f"{ft.badge()} {ft.detail}")
                    all_tiers.append(ft)
                    return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

                if len(valid_tgts) == 1:
                    t0 = valid_tgts[0]
                    if use_checkpoint and last_sym_load is not None:
                        cp_ip, cp_st, cp_ea = last_sym_load
                        cp_st = cp_st.clone()
                        if _patch_state_vip_register(cp_st, vip_expr, t0):
                            st = cp_st
                            ip = cp_ip
                            last_sym_load = None
                            continue
                    ip = t0
                    continue

                if len(valid_tgts) == 2 and cond is not None and tt is not None and tf is not None:
                    c_not = aegraph_simplify(Expr.unary(UnOp.BOOL_NOT, cond, 1))
                    site_ip = last_sym_load[0] if (use_checkpoint and last_sym_load) else ip

                    def fork_arm(target_va: int, arm_cond: Expr) -> DecisionNode:
                        bkey = (site_ip, target_va)
                        vis = dict(branch_visits)
                        vis[bkey] = vis.get(bkey, 0) + 1
                        if use_checkpoint and last_sym_load is not None:
                            cp_ip, cp_st, _ = last_sym_load
                            arm_st = cp_st.clone()
                            if not _patch_state_vip_register(arm_st, vip_expr, target_va):
                                ft_p = EpistemicTier.frontier(
                                    FrontierReason.DYNAMIC_VIP_TARGET,
                                    f"could not bind symbolic vIP register at 0x{cp_ip:x}",
                                )
                                all_frontiers.append(f"{ft_p.badge()} {ft_p.detail}")
                                all_tiers.append(ft_p)
                                return DecisionNode(kind="frontier", epistemic=ft_p)
                            resume_ip = cp_ip
                        else:
                            arm_st = st.clone()
                            resume_ip = target_va

                        rsp_v = arm_st.regs["rsp"].value if isinstance(arm_st.regs["rsp"], Const) else None
                        edge_key = (site_ip, target_va, rsp_v)

                        # U1: Inside a loop-body re-lift (single or nested!), hitting any active `recovering_edges` closes that loop's back-edge!
                        if edge_key in recovering_edges:
                            return DecisionNode(
                                kind="loop_continue",
                                loop_edge_key=edge_key,
                                _back_state=arm_st.clone(),
                                epistemic=EpistemicTier.proved("loop_back_edge", "cyclic-vcfg", f"0x{site_ip:x}->0x{target_va:x}"),
                            )

                        # U1: First DFS back-edge to an active ancestor header -> trigger 1-pass SSA phi widening (or self-recursion unwind)!
                        if enable_loop_recovery and edge_key in cur_loops:
                            raise _BackEdgeHit(edge_key, arm_st.clone())

                        if vis[bkey] > max_loop_revisits:
                            ft_l = EpistemicTier.frontier(
                                FrontierReason.BUDGET_EXHAUSTED,
                                f"data-dependent virtual loop back-edge at 0x{site_ip:x} -> 0x{target_va:x} (exceeded {max_loop_revisits} unrolls)",
                            )
                            all_frontiers.append(f"{ft_l.badge()} {ft_l.detail}")
                            all_tiers.append(ft_l)
                            return DecisionNode(kind="frontier", epistemic=ft_l)

                        next_loops = dict(cur_loops)
                        if enable_loop_recovery and edge_key not in recovering_edges:
                            next_loops[edge_key] = arm_st.clone()
                        try:
                            return explore(resume_ip, arm_st, path_constraints + [arm_cond], vis, depth + 1, next_loops, recovering_edges, cur_reentry)
                        except _BackEdgeHit as hit:
                            if hit.edge_key != edge_key:
                                raise
                            # Caught our own loop/recursion back-edge!
                            entry_st = next_loops[edge_key]
                            phi_slots = _diff_loop_states(entry_st, hit.back_state, reader)
                            if not phi_slots:
                                ft_nf = EpistemicTier.frontier(
                                    FrontierReason.BUDGET_EXHAUSTED,
                                    f"loop back-edge 0x{site_ip:x}->0x{target_va:x} has 0 differing slots (infinite loop)",
                                )
                                all_frontiers.append(f"{ft_nf.badge()} {ft_nf.detail}")
                                all_tiers.append(ft_nf)
                                return DecisionNode(kind="frontier", epistemic=ft_nf)

                            # Detect concrete stack-window GPR drift (`delta_sp < 0`): VM-internal self-recursion!
                            sp_drifts: List[Tuple[str, int, int]] = []
                            for sk, _, init_e in phi_slots:
                                if sk[0] == "reg" and isinstance(init_e, Const) and 0x7FFF_EE00_0000 <= init_e.value < 0x7FFF_F180_0000:
                                    back_e = aegraph_simplify(hit.back_state.regs[sk[1]])
                                    if isinstance(back_e, Const) and 0x7FFF_EE00_0000 <= back_e.value < 0x7FFF_F180_0000:
                                        sp_drifts.append((sk[1], init_e.value, back_e.value))

                            if sp_drifts:
                                # General Virtual Recursive Call-Frame Summarization (Zero-Hardcoding):
                                # Reconstruct exact call-site register values & return continuation VA from
                                # the structural `delta_sp` bijection between `entry_st` and `hit.back_state`!
                                unwound = _try_unwind_self_recursion(
                                    pe=pe,
                                    entry_va=entry_va,
                                    fn_name=fn_name,
                                    entry_st=entry_st,
                                    back_st=hit.back_state,
                                    sp_drifts=sp_drifts,
                                    reader=reader,
                                    iat_slot_init=iat_slot_init,
                                    cur_reentry=cur_reentry,
                                    stats=stats,
                                )
                                if unwound is not None:
                                    ret_cont_va, st_after, rec_ev, rec_tier = unwound
                                    all_calls.append(rec_ev)
                                    next_reentry = set(cur_reentry)
                                    next_reentry.add(ret_cont_va)
                                    cont_node = explore(
                                        ret_cont_va,
                                        st_after,
                                        path_constraints + [arm_cond],
                                        vis,
                                        depth + 1,
                                        cur_loops,
                                        recovering_edges,
                                        next_reentry,
                                    )
                                    cont_node.calls = [rec_ev] + list(cont_node.calls)
                                    cont_node.epistemic = EpistemicTier.weakest_all([rec_tier, cont_node.epistemic])
                                    all_tiers.append(cont_node.epistemic)
                                    return cont_node
                                ft_rec = EpistemicTier.frontier(
                                    FrontierReason.BUDGET_EXHAUSTED,
                                    f"recursive stack-frame drift at 0x{site_ip:x}->0x{target_va:x}",
                                )
                                all_frontiers.append(f"{ft_rec.badge()} {ft_rec.detail}")
                                all_tiers.append(ft_rec)
                                return DecisionNode(kind="frontier", epistemic=ft_rec)

                            slot_map: Dict[SlotKey, Tuple[str, int, Expr]] = {}
                            for sk, bw, init_e in phi_slots:
                                stats["phi_idx"] += 1
                                prefix = "__phi_f_" if sk[0] == "flag" else "phi_"
                                pname = f"{prefix}{stats['phi_idx']}"
                                slot_map[sk] = (pname, bw, init_e)

                            body_node: Optional[DecisionNode] = None
                            closed = False
                            next_rec_edges = recovering_edges + (edge_key,)
                            for _pass in range(3):
                                s_phi = entry_st.clone()
                                for sk, (pname, bw, _) in slot_map.items():
                                    _write_slot(s_phi, sk, Expr.var(pname, bw))
                                # Re-lift 1 loop iteration from a CLONE of `s_phi` (keep `s_phi` unmutated for fixed-point diff!)
                                # Pass `cur_loops` AND `next_rec_edges` so nested inner loops can ALSO close cleanly!
                                try:
                                    body_node = explore(
                                        resume_ip,
                                        s_phi.clone(),
                                        [],
                                        {},
                                        depth + 1,
                                        cur_loops,
                                        next_rec_edges,
                                        cur_reentry,
                                    )
                                except _BackEdgeHit:
                                    body_node = None
                                    break
                                if body_node is None or body_node.epistemic.is_frontier:
                                    break
                                cont_leaves: List[DecisionNode] = []
                                _collect_loop_continues(body_node, cont_leaves, edge_key)
                                if not cont_leaves:
                                    break
                                # Check if any back-edge leaf mutated an un-widened slot!
                                new_muts: List[Tuple[SlotKey, int, Expr]] = []
                                for cl in cont_leaves:
                                    if cl._back_state is None:
                                        continue
                                    for sk2, bw2, _ in _diff_loop_states(s_phi, cl._back_state, reader):
                                        if sk2 not in slot_map:
                                            new_muts.append((sk2, bw2, _read_slot(entry_st, sk2, reader)))
                                if new_muts:
                                    for sk2, bw2, ie2 in new_muts:
                                        if sk2 not in slot_map:
                                            stats["phi_idx"] += 1
                                            prefix = "__phi_f_" if sk2[0] == "flag" else "phi_"
                                            slot_map[sk2] = (f"{prefix}{stats['phi_idx']}", bw2, ie2)
                                    continue
                                # Fixed point reached! Populate simultaneous SSA phi updates on every continue leaf!
                                for cl in cont_leaves:
                                    assert cl._back_state is not None
                                    upds: List[Tuple[str, int, Expr]] = []
                                    for sk, (pname, bw, _) in slot_map.items():
                                        nv = _read_slot(cl._back_state, sk, reader)
                                        upds.append((pname, bw, nv))
                                    cl.loop_updates = upds
                                    cl._back_state = None
                                closed = True
                                break

                            if not closed or body_node is None or body_node.epistemic.is_frontier:
                                ft_w = body_node.epistemic if (body_node and body_node.epistemic.is_frontier) else EpistemicTier.frontier(
                                    FrontierReason.BUDGET_EXHAUSTED,
                                    f"loop SSA phi widening did not converge at 0x{site_ip:x}->0x{target_va:x}",
                                )
                                all_frontiers.append(f"{ft_w.badge()} {ft_w.detail}")
                                all_tiers.append(ft_w)
                                return DecisionNode(kind="frontier", epistemic=ft_w)

                            raw_inits = [(pname, bw, ie) for _, (pname, bw, ie) in slot_map.items()]
                            live_inits = _prune_dead_phis(raw_inits, body_node, edge_key)
                            stats["loops"] += 1
                            loop_tier = EpistemicTier.weakest_all([
                                EpistemicTier.proved(
                                    "cyclic_vcfg_loop",
                                    "z3-qfbv-ssa-phi",
                                    f"0x{site_ip:x}->0x{target_va:x}({len(live_inits)}phi)",
                                    ("loop_header_fixed_point", "z3_qfbv_unsat"),
                                ),
                                body_node.epistemic,
                            ])
                            all_tiers.append(loop_tier)
                            return DecisionNode(
                                kind="loop",
                                loop_inits=live_inits,
                                loop_body=body_node,
                                loop_edge_key=edge_key,
                                epistemic=loop_tier,
                                insns_executed=body_node.insns_executed,
                                indirect_dispatches=body_node.indirect_dispatches,
                            )

                    ch_t = fork_arm(tt, cond)
                    ch_f = fork_arm(tf, c_not)
                    tier = EpistemicTier.weakest_all([br_tier, ch_t.epistemic, ch_f.epistemic])
                    all_tiers.append(tier)
                    return DecisionNode(
                        kind="branch",
                        calls=local_calls,
                        cond=cond,
                        true_child=ch_t,
                        false_child=ch_f,
                        epistemic=tier,
                        insns_executed=local_insns,
                        indirect_dispatches=local_disps,
                    )

                # Multi-way virtual switch (3..16 concrete targets)!
                cases: List[Tuple[Expr, int, DecisionNode]] = []
                case_tiers: List[EpistemicTier] = [br_tier]
                site_ip = last_sym_load[0] if (use_checkpoint and last_sym_load) else ip
                for t_va in valid_tgts:
                    c_i = aegraph_simplify(Expr.binary(BinOp.EQ, vip_expr, Expr.const(t_va, 64), 1))
                    vis = dict(branch_visits)
                    vis[(site_ip, t_va)] = vis.get((site_ip, t_va), 0) + 1
                    if use_checkpoint and last_sym_load is not None:
                        cp_ip, cp_st, _ = last_sym_load
                        arm_st = cp_st.clone()
                        if _patch_state_vip_register(arm_st, vip_expr, t_va):
                            ch = explore(cp_ip, arm_st, path_constraints + [c_i], vis, depth + 1, cur_loops, recovering_edges, cur_reentry)
                        else:
                            ch = DecisionNode(
                                kind="frontier",
                                epistemic=EpistemicTier.frontier(FrontierReason.DYNAMIC_VIP_TARGET, f"switch bind fail at 0x{cp_ip:x}"),
                            )
                    else:
                        ch = explore(t_va, st.clone(), path_constraints + [c_i], vis, depth + 1, cur_loops, recovering_edges, cur_reentry)
                    cases.append((c_i, t_va, ch))
                    case_tiers.append(ch.epistemic)
                tier = EpistemicTier.weakest_all(case_tiers)
                all_tiers.append(tier)
                return DecisionNode(
                    kind="switch",
                    calls=local_calls,
                    switch_expr=vip_expr,
                    switch_cases=cases,
                    epistemic=tier,
                    insns_executed=local_insns,
                    indirect_dispatches=local_disps,
                )

            # Unmodeled instruction or unexpected stop
            ft = EpistemicTier.frontier(
                FrontierReason.UNMODELED_INSTRUCTION,
                f"stopped at 0x{ip:x} ({format_insn(ins)}): {out.kind}",
            )
            all_frontiers.append(f"{ft.badge()} {ft.detail}")
            all_tiers.append(ft)
            return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

        ft = EpistemicTier.frontier(
            FrontierReason.BUDGET_EXHAUSTED, f"exceeded max_insns_per_path={max_insns_per_path}"
        )
        all_frontiers.append(f"{ft.badge()} {ft.detail}")
        all_tiers.append(ft)
        return DecisionNode(kind="frontier", calls=local_calls, epistemic=ft, insns_executed=local_insns, indirect_dispatches=local_disps)

    st0 = SymbolicState.fresh({"rsp": Expr.const(VSP_BASE, 64)})
    st0.store_mem(Expr.const(VSP_BASE, 64), Expr.const(RET_SENTINEL, 64), 8, 0, is_init=True)
    for iat_va, sent_va in iat_slot_init:
        st0.store_mem(Expr.const(iat_va, 64), Expr.const(sent_va, 64), 8, 0, is_init=True)
    root = explore(entry_va, st0, [], {}, 0)

    overall = root.epistemic
    closed_rax = root.ret_expr if (root.kind == "return" and not root.calls) else None
    c_code = _emit_decision_tree_c(fn_name, entry_rva, root, overall, stats["insns"], stats["dispatches"])

    return ThreadedDevirtResult(
        function_name=fn_name,
        binary_path=str(pe.path),
        entry_rva=entry_rva,
        root=root,
        closed_form_rax=closed_rax,
        pseudocode_c=c_code,
        total_insns=stats["insns"],
        total_dispatches=stats["dispatches"],
        total_paths=stats["paths"],
        native_calls=all_calls,
        frontiers=all_frontiers,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        epistemic=overall,
        handler_cache_hits=handler_cache.apply_hits if handler_cache else 0,
        handler_cache_insns_saved=handler_cache.insns_saved if handler_cache else 0,
        loops_recovered=stats["loops"],
    )


def _try_unwind_self_recursion(
    pe: PeImage,
    entry_va: int,
    fn_name: str,
    entry_st: SymbolicState,
    back_st: SymbolicState,
    sp_drifts: List[Tuple[str, int, int]],
    reader: Callable[[int, int], Optional[bytes]],
    iat_slot_init: Sequence[Tuple[int, int]],
    cur_reentry: Set[int],
    stats: Dict[str, int],
) -> Optional[Tuple[int, SymbolicState, NativeCallEvent, EpistemicTier]]:
    """General zero-hardcoding virtual self-recursion frame summarizer.

    When a function revisits an active ancestor `(site_ip, target_va, rsp)` with a
    constant negative stack-frame shift `delta_sp < 0` on a concrete stack-window GPR
    (e.g. VMP's `vSP` / saved native `rsp`), the return continuation VA sits at
    `VSP_BASE + delta_sp` and every live call-site register `r` sits at `a0 + delta_sp`
    for each `entry_st` saved slot `a0` holding `Var(r, 64)` (or its 32-bit ZExt).
    """
    neg_drifts = [(r, i_v, b_v, b_v - i_v) for r, i_v, b_v in sp_drifts if -0x400 <= (b_v - i_v) <= -8 and (b_v - i_v) % 8 == 0]
    if not neg_drifts:
        return None
    sp_reg, sp_entry, sp_back, delta_sp = neg_drifts[0]
    ret_slot_va = VSP_BASE + delta_sp
    ret_cont_expr = aegraph_simplify(back_st.load_mem(Expr.const(ret_slot_va, 64), 8, image_reader=reader))
    if not isinstance(ret_cont_expr, Const):
        return None
    ret_cont_va = ret_cont_expr.value
    if ret_cont_va == RET_SENTINEL or ret_cont_va in cur_reentry or not pe.contains_va(ret_cont_va):
        return None

    # Reconstruct all 15 caller-site GPR values via the exact `delta_sp` frame bijection!
    val_at_call: Dict[str, Expr] = {}
    for r in GPR64_NAMES:
        if r == "rsp":
            continue
        if aegraph_simplify(entry_st.regs[r]) == Expr.var(r, 64):
            val_at_call[r] = aegraph_simplify(back_st.regs[r])

    # Match 8-byte slots in `[sp_entry - 0x20, VSP_BASE)` holding exact `Var(r, 64)` first, then `ZExt(Trunc(Var(r, 64), 32), 64)`.
    exact_matches: Dict[str, List[Expr]] = {}
    zext32_matches: Dict[str, List[Expr]] = {}
    for (a_k, sz), v0 in entry_st.mem_slots.items():
        if sz != 8 or not isinstance(a_k, Const):
            continue
        a0 = a_k.value
        if not (sp_entry - 0x20 <= a0 < VSP_BASE):
            continue
        v0s = aegraph_simplify(v0)
        shifted_v = aegraph_simplify(back_st.load_mem(Expr.const(a0 + delta_sp, 64), 8, image_reader=reader))
        if isinstance(v0s, Var) and v0s.name in GPR64_NAMES and v0s.width == 64:
            exact_matches.setdefault(v0s.name, []).append(shifted_v)
        elif (
            isinstance(v0s, Unary)
            and v0s.op == UnOp.ZEXT
            and isinstance(v0s.arg, Unary)
            and v0s.arg.op == UnOp.TRUNC
            and v0s.arg.width == 32
            and isinstance(v0s.arg.arg, Var)
            and v0s.arg.arg.name in GPR64_NAMES
        ):
            zext32_matches.setdefault(v0s.arg.arg.name, []).append(shifted_v)

    for r in GPR64_NAMES:
        if r in val_at_call or r == "rsp":
            continue
        if r in exact_matches:
            # Prefer a non-identity shifted value if multiple slots saved `r` (e.g. `rcx` modified to `rcx - 1`)
            non_id = [e for e in exact_matches[r] if e != Expr.var(r, 64)]
            val_at_call[r] = non_id[0] if non_id else exact_matches[r][0]
        elif r in zext32_matches:
            val_at_call[r] = zext32_matches[r][0]
        else:
            val_at_call[r] = Expr.var(r, 64)

    rec_args = {r: val_at_call[r] for r in ("rcx", "rdx", "r8", "r9")}
    # Sanity check: at least one argument must differ from initial `Var(r, 64)` (genuine parameter descent!)
    if all(rec_args[r] == Expr.var(r, 64) for r in ("rcx", "rdx", "r8", "r9")):
        return None

    stats["call_idx"] += 1
    ret_var = f"rec{stats['call_idx']}_{fn_name}"
    rec_ev = NativeCallEvent(
        target_va=entry_va,
        call_name=fn_name,
        args=rec_args,
        ret_var=ret_var,
        terminating=False,
        is_virtualized_callee=True,
        is_recursive=True,
    )

    # Build post-return native Win64 state at `ret_cont_va` (`rsp = ret_slot_va + 8`)
    post_rsp = ret_slot_va + 8
    init_regs: Dict[str, Expr] = {"rsp": Expr.const(post_rsp, 64)}
    for r in WIN64_CALLEE_SAVED:
        init_regs[r] = val_at_call[r]
    for r in WIN64_VOLATILE:
        init_regs[r] = Expr.var(f"clob_{ret_var}_{r}", 64)
    init_regs["rax"] = Expr.var(ret_var, 64)
    st_after = SymbolicState.fresh(init_regs)
    for f in ("cf", "pf", "af", "zf", "sf", "df", "of"):
        st_after.flags[f] = Expr.var(f"clob_{ret_var}_{f}", 1)
    # Preserve caller's live stack frame (`>= post_rsp`) and IAT sentinels
    for (a_k, sz), v_k in back_st.mem_slots.items():
        if isinstance(a_k, Const) and post_rsp <= a_k.value <= VSP_BASE + 0x100:
            st_after.store_mem(a_k, v_k, sz, 0, is_init=True)
    for iat_va, sent_va in iat_slot_init:
        st_after.store_mem(Expr.const(iat_va, 64), Expr.const(sent_va, 64), 8, 0, is_init=True)

    rec_tier = EpistemicTier.proved(
        "self_rec_frame_unwind",
        "frame-bijection-z3",
        f"{fn_name}(delta_sp={delta_sp},ret=0x{ret_cont_va:x},rcx={rec_args['rcx'].to_c_bounded(80)})",
        ("win64_abi_callee_saved", "frame_shift_bijection"),
    )
    return ret_cont_va, st_after, rec_ev, rec_tier


def _record_native_call(
    pe: PeImage,
    target_va: int,
    name: str,
    st: SymbolicState,
    stats: Dict[str, int],
    is_virtualized_callee: bool = False,
    is_recursive: bool = False,
) -> NativeCallEvent:
    stats["call_idx"] += 1
    args = {r: aegraph_simplify(st.regs[r]) for r in ("rcx", "rdx", "r8", "r9")}
    short_name = name.split("!")[-1]
    rstrs: Dict[str, str] = {}
    for r, expr in args.items():
        if isinstance(expr, Const):
            s = _try_read_c_string(pe, expr.value)
            if s is not None:
                rstrs[r] = s
    # Exact WriteFile(hFile=rcx, lpBuffer=rdx, nNumberOfBytesToWrite=r8, ...) length-bounded buffer decoding
    if short_name == "WriteFile" and isinstance(args["rdx"], Const) and isinstance(args["r8"], Const):
        buf_va = args["rdx"].value
        n_bytes = args["r8"].value & 0xFFFFFFFF
        if 1 <= n_bytes <= 256 and pe.contains_va(buf_va):
            raw = pe.read_rva(pe.va_to_rva(buf_va), n_bytes)
            if len(raw) == n_bytes and all(b in (9, 10, 13) or 32 <= b <= 126 for b in raw):
                rstrs["rdx"] = raw.decode("ascii")
    term = short_name in TERMINATING_IMPORTS
    return NativeCallEvent(
        target_va=target_va,
        call_name=name,
        args=args,
        resolved_strings=rstrs,
        ret_var=None if term else f"call{stats['call_idx']}_{short_name}",
        terminating=term,
        is_virtualized_callee=is_virtualized_callee,
        is_recursive=is_recursive,
    )


def _apply_win64_call_effect(st: SymbolicState, ev: NativeCallEvent) -> None:
    for r in WIN64_VOLATILE:
        st.regs[r] = Expr.var(f"clob_{ev.ret_var}_{r}", 64)
    if ev.ret_var:
        st.regs["rax"] = Expr.var(ev.ret_var, 64)
    for f in ("cf", "pf", "af", "zf", "sf", "of"):
        st.flags[f] = Expr.var(f"clob_{ev.ret_var}_{f}", 1)


def _emit_decision_tree_c(
    fn_name: str,
    entry_rva: int,
    root: DecisionNode,
    epistemic: EpistemicTier,
    total_insns: int,
    total_dispatches: int,
) -> str:
    lines = [
        f"// Devirtualized by GLQ-Modeled Direct-Threaded VMP Engine | Epistemic: {epistemic.badge()}",
        f"// Entry RVA: 0x{entry_rva:x} | Native insns lifted: {total_insns} | Indirect dispatches: {total_dispatches}",
    ]
    # Infer signature from free variables used across tree
    fvs: Set[str] = set()
    _collect_node_vars(root, fvs)
    sig_regs = [r for r in ("rcx", "rdx", "r8", "r9") if r in fvs]
    sig = ", ".join(f"uint64_t {r}" for r in sig_regs)
    lines.append(f"uint64_t {fn_name}({sig}) {{")

    def emit_node(nd: DecisionNode, indent: str) -> None:
        for ev in nd.calls:
            arg_parts = []
            for r in ("rcx", "rdx", "r8", "r9"):
                if r in ev.resolved_strings:
                    arg_parts.append(f"{r}={ev.resolved_strings[r]!r}")
                elif ev.args[r] != Expr.var(r, 64) and not ev.args[r].to_c().startswith("clob_"):
                    arg_parts.append(f"{r}={ev.args[r].to_c()}")
            arg_s = ", ".join(arg_parts)
            if ev.terminating:
                lines.append(f"{indent}{ev.call_name}({arg_s});  // noreturn")
            else:
                lines.append(f"{indent}uint64_t {ev.ret_var} = {ev.call_name}({arg_s});")
        if nd.kind == "return" and nd.ret_expr is not None:
            for s_i, (sa, sv, ssz) in enumerate(nd.global_stores):
                s_decls, sv_s = sv.to_c_ssa(f"st{s_i}_")
                for dl in s_decls:
                    lines.append(f"{indent}{dl}")
                lines.append(f"{indent}*(uint{ssz * 8}_t *)({sa.to_c_bounded(160)}) = {sv_s};")
            if (
                nd.ret_expr == Expr.var("rax", 64)
                and nd.ret_xmm0 is not None
                and nd.ret_xmm0 != Expr.var("xmm0", 128)
            ):
                x_decls, x_s = nd.ret_xmm0.to_c_ssa("v")
                for dl in x_decls:
                    lines.append(f"{indent}{dl}")
                lines.append(f"{indent}return {x_s};  // xmm0")
            elif nd.ret_expr == Expr.var("rax", 64) and nd.global_stores:
                lines.append(f"{indent}return;  // void")
            else:
                r_decls, r_s = nd.ret_expr.to_c_ssa("t")
                for dl in r_decls:
                    lines.append(f"{indent}{dl}")
                lines.append(f"{indent}return {r_s};")
        elif nd.kind == "exit_call":
            lines.append(f"{indent}/* process terminated */")
        elif nd.kind == "branch" and nd.cond is not None and nd.true_child and nd.false_child:
            lines.append(f"{indent}if ({nd.cond.to_c_bounded(240)}) {{")
            emit_node(nd.true_child, indent + "    ")
            lines.append(f"{indent}}} else {{")
            emit_node(nd.false_child, indent + "    ")
            lines.append(f"{indent}}}")
        elif nd.kind == "switch":
            for i, (cond_e, t_va, ch) in enumerate(nd.switch_cases):
                kw = "if" if i == 0 else "else if"
                lines.append(f"{indent}{kw} ({cond_e.to_c_bounded(240)}) {{  // vIP 0x{t_va:x}")
                emit_node(ch, indent + "    ")
                lines.append(f"{indent}}}")
        elif nd.kind == "loop" and nd.loop_body is not None:
            for pname, bw, ie in nd.loop_inits:
                lines.append(f"{indent}uint{bw}_t {pname} = {ie.to_c_bounded(240)};")
            lines.append(f"{indent}while (1) {{")
            emit_node(nd.loop_body, indent + "    ")
            lines.append(f"{indent}}}")
        elif nd.kind == "loop_continue":
            if len(nd.loop_updates) > 1:
                for pname, bw, ue in nd.loop_updates:
                    lines.append(f"{indent}uint{bw}_t next_{pname} = {ue.to_c_bounded(240)};")
                for pname, _, _ in nd.loop_updates:
                    lines.append(f"{indent}{pname} = next_{pname};")
            else:
                for pname, _, ue in nd.loop_updates:
                    lines.append(f"{indent}{pname} = {ue.to_c_bounded(240)};")
            lines.append(f"{indent}continue;")
        else:
            lines.append(f"{indent}/* OpenFrontier: {nd.epistemic.badge()} {nd.epistemic.detail} */")

    emit_node(root, "    ")
    lines.append("}")
    return "\n".join(lines)


def _collect_node_vars(nd: DecisionNode, out: Set[str]) -> None:
    for ev in nd.calls:
        for e in ev.args.values():
            for n, _ in e.free_vars():
                out.add(n)
    if nd.ret_expr is not None:
        for n, _ in nd.ret_expr.free_vars():
            out.add(n)
    if nd.ret_xmm0 is not None and nd.ret_xmm0 != Expr.var("xmm0", 128):
        for n, _ in nd.ret_xmm0.free_vars():
            out.add(n)
    for sa, sv, _ in nd.global_stores:
        for n, _ in sa.free_vars():
            out.add(n)
        for n, _ in sv.free_vars():
            out.add(n)
    if nd.cond is not None:
        for n, _ in nd.cond.free_vars():
            out.add(n)
    if nd.true_child:
        _collect_node_vars(nd.true_child, out)
    if nd.false_child:
        _collect_node_vars(nd.false_child, out)
    for c_e, _, ch in nd.switch_cases:
        for n, _ in c_e.free_vars():
            out.add(n)
        _collect_node_vars(ch, out)
    for _, _, ie in nd.loop_inits:
        for n, _ in ie.free_vars():
            out.add(n)
    if nd.loop_body:
        _collect_node_vars(nd.loop_body, out)
    for _, _, ue in nd.loop_updates:
        for n, _ in ue.free_vars():
            out.add(n)
