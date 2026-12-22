"""GLQ-modeled expression simplifier: Acyclic E-Graph rewrites + SiMBA MBA solver + Z3 ProofGate.

Directly mirrors:
- `crates/glq-aegraph/src/rewrite.rs` (width-sound algebraic & low-bit projection rules, DAG memoized)
- `crates/glq-rule-invert/src/simba.rs` (2^n boolean hypercube + Möbius inversion linear MBA solver)
- `crates/glq-rule-invert/src/verifier.rs` (fail-closed formal equivalence proof gate)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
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
    sign_extend,
)


@dataclass(frozen=True)
class ProofResult:
    verdict: ProofVerdict
    epistemic: EpistemicTier
    counterexample: Optional[Dict[str, int]] = None
    solver_backend: str = "z3-qfbv"


@dataclass(frozen=True)
class SimplifyResult:
    original: Expr
    simplified: Expr
    changed: bool
    methods: Tuple[str, ...]
    proof: Optional[ProofResult]
    epistemic: EpistemicTier


# ============================================================================
# 1. Z3 Formal Equivalence ProofGate & Opaque Predicate Checker
# ============================================================================

def verify_equivalence_z3(
    raw: Expr,
    candidate: Expr,
    preconditions: Sequence[z3.BoolRef] = (),
    timeout_ms: int = 2000,
    tag: str = "expr_equiv",
) -> ProofResult:
    """Prove `forall x. Pre(x) => (raw(x) == candidate(x))` via Z3 QF_BV.

    Strictly fail-closed: only Z3 `unsat` produces `EpistemicTier::ProvedWithinModel`.
    """
    if raw.width != candidate.width:
        return ProofResult(
            verdict=ProofVerdict.UNSUPPORTED,
            epistemic=EpistemicTier.frontier(
                FrontierReason.UNMODELED_INSTRUCTION,
                f"width mismatch {raw.width} vs {candidate.width}",
            ),
        )
    if raw == candidate:
        return ProofResult(
            verdict=ProofVerdict.PROVED_MODEL,
            epistemic=EpistemicTier.proved(tag, "syntactic-identity", raw.to_c_bounded(240)),
            solver_backend="syntactic-identity",
        )

    s = z3.Solver()
    s.set("timeout", timeout_ms)
    z3_vars: Dict[str, z3.BitVecRef] = {}
    try:
        z_raw = raw.to_z3(z3_vars)
        z_cand = candidate.to_z3(z3_vars)
    except Exception as exc:
        return ProofResult(
            verdict=ProofVerdict.UNSUPPORTED,
            epistemic=EpistemicTier.frontier(
                FrontierReason.UNMODELED_INSTRUCTION, f"z3 encode error: {exc}"
            ),
        )

    for pre in preconditions:
        s.add(pre)
    s.add(z_raw != z_cand)
    res = s.check()
    if res == z3.unsat:
        return ProofResult(
            verdict=ProofVerdict.PROVED_MODEL,
            epistemic=EpistemicTier.proved(
                tag=tag,
                solver_backend="z3-qfbv",
                payload=f"{raw.to_c_bounded(200)} == {candidate.to_c_bounded(200)}",
                premises=("z3_qfbv_unsat",),
            ),
            solver_backend="z3-qfbv",
        )
    if res == z3.sat:
        model = s.model()
        cex: Dict[str, int] = {}
        for k, v in z3_vars.items():
            if isinstance(v, z3.BitVecRef):
                val = model.eval(v, model_completion=True)
                if z3.is_bv_value(val):
                    name = k.rsplit(":", 1)[0]
                    cex[name] = val.as_long()
        return ProofResult(
            verdict=ProofVerdict.COUNTEREXAMPLE,
            epistemic=EpistemicTier.frontier(
                FrontierReason.OPAQUE_HANDLER, f"counterexample found: {cex}"
            ),
            counterexample=cex,
            solver_backend="z3-qfbv",
        )
    return ProofResult(
        verdict=ProofVerdict.UNKNOWN,
        epistemic=EpistemicTier.frontier(
            FrontierReason.SOLVER_TIMEOUT, f"z3 returned {res} (timeout={timeout_ms}ms)"
        ),
        solver_backend="z3-qfbv",
    )


def check_opaque_predicate_z3(
    cond: Expr, timeout_ms: int = 1000
) -> Tuple[Optional[bool], EpistemicTier]:
    """Determine if a branch condition is statically constant (opaque predicate)."""
    if isinstance(cond, Const):
        return (cond.value != 0), EpistemicTier.proved(
            "const_pred", "constant-fold", f"cond={cond.value}"
        )
    z3_vars: Dict[str, z3.BitVecRef] = {}
    try:
        z_cond = cond.to_z3(z3_vars)
    except Exception as exc:
        return None, EpistemicTier.frontier(
            FrontierReason.UNMODELED_INSTRUCTION, f"opaque check encode failed: {exc}"
        )

    s_true = z3.Solver()
    s_true.set("timeout", timeout_ms)
    s_true.add(z_cond == 0)
    if s_true.check() == z3.unsat:
        return True, EpistemicTier.proved(
            "opaque_always_true", "z3-qfbv", cond.to_c()[:200], ("z3_qfbv_unsat",)
        )

    s_false = z3.Solver()
    s_false.set("timeout", timeout_ms)
    s_false.add(z_cond != 0)
    if s_false.check() == z3.unsat:
        return False, EpistemicTier.proved(
            "opaque_always_false", "z3-qfbv", cond.to_c()[:200], ("z3_qfbv_unsat",)
        )

    return None, EpistemicTier.candidate(500, "branch predicate is non-constant")


# ============================================================================
# 2. SiMBA Linear MBA Solver (mirroring `crates/glq-rule-invert/src/simba.rs`)
# ============================================================================

_SCREENING_VECTORS: Tuple[Tuple[int, ...], ...] = (
    (0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321, 0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA, 0x1111_2222_3333_4444, 0x8000_0001_0000_0003),
    (0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_0000_0000, 0x7FFF_FFFF_7FFF_FFFF, 0x8000_0000_8000_0000, 0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF),
    (0x3C3C_3C3C_3C3C_3C3C, 0x5A5A_5A5A_5A5A_5A5A, 0x0F0F_0F0F_0F0F_0F0F, 0xF0F0_F0F0_F0F0_F0F0, 0x1357_9BDF_2468_ACE0, 0x0000_0000_0000_00FF),
    (1, 2, 3, 7, 15, 31),
    (0xFF, 0x100, 0x7FFF, 0x8000, 0x1_0001, 0xDEAD),
)


def _abstract_nonlinear_leaves(expr: Expr, width: int, leaf_map: Dict[Expr, Var], max_leaves: int = 6) -> Optional[Expr]:
    """Replace non-linear / width-changing / Load subexpressions of width `width` with fresh synthetic vars
    so SiMBA can collapse linear MBA envelopes over arbitrary inner terms (e.g. `(~(T | K) | ~(~T | ~K)) -> T ^ K`)!
    """
    if isinstance(expr, Const):
        return expr
    if isinstance(expr, Var):
        if expr.width != width:
            return None
        if expr not in leaf_map:
            if len(leaf_map) >= max_leaves:
                return None
            leaf_map[expr] = Expr.var(f"__s{len(leaf_map)}", width)
        return leaf_map[expr]
    if isinstance(expr, Unary) and expr.op in (UnOp.NOT, UnOp.NEG) and expr.width == width:
        a = _abstract_nonlinear_leaves(expr.arg, width, leaf_map, max_leaves)
        return None if a is None else Unary(expr.op, a, width)
    if isinstance(expr, Binary) and expr.width == width and expr.op in (
        BinOp.ADD, BinOp.SUB, BinOp.AND, BinOp.OR, BinOp.XOR, BinOp.NOR, BinOp.NAND
    ):
        l = _abstract_nonlinear_leaves(expr.lhs, width, leaf_map, max_leaves)
        r = _abstract_nonlinear_leaves(expr.rhs, width, leaf_map, max_leaves)
        return None if (l is None or r is None) else Binary(expr.op, l, r, width)
    if isinstance(expr, Binary) and expr.width == width and expr.op == BinOp.MUL:
        if isinstance(expr.lhs, Const):
            r = _abstract_nonlinear_leaves(expr.rhs, width, leaf_map, max_leaves)
            return None if r is None else Binary(BinOp.MUL, expr.lhs, r, width)
        if isinstance(expr.rhs, Const):
            l = _abstract_nonlinear_leaves(expr.lhs, width, leaf_map, max_leaves)
            return None if l is None else Binary(BinOp.MUL, l, expr.rhs, width)
    if isinstance(expr, Binary) and expr.width == width and expr.op == BinOp.SHL and isinstance(expr.rhs, Const):
        # x << c == x * (1 << c) is bitwise-linear in x!
        if 0 <= expr.rhs.value < width:
            l = _abstract_nonlinear_leaves(expr.lhs, width, leaf_map, max_leaves)
            return None if l is None else Binary(BinOp.SHL, l, expr.rhs, width)
    # Any other subexpression of matching width becomes an opaque linear leaf!
    if expr.width == width:
        if expr not in leaf_map:
            if len(leaf_map) >= max_leaves:
                return None
            leaf_map[expr] = Expr.var(f"__s{len(leaf_map)}", width)
        return leaf_map[expr]
    return None


def _push_scaled_term(terms: List[Expr], coeff: int, node: Expr, width: int) -> None:
    signed = sign_extend(coeff, width)
    if signed == 1:
        terms.append(node)
    elif signed == -1:
        terms.append(Expr.unary(UnOp.NEG, node, width))
    else:
        terms.append(Expr.binary(BinOp.MUL, Expr.const(coeff, width), node, width))


def _refine_simba_coeffs(
    coeffs: List[int], var_nodes: List[Var], width: int
) -> Expr:
    arity = len(var_nodes)
    wmask = mask_bits(width)
    c0 = coeffs[0] & wmask

    # 1-variable canonical shortcuts (including x ^ C via bit-slice check!)
    if arity == 1:
        cx = sign_extend(coeffs[1], width)
        x = var_nodes[0]
        if c0 == wmask and cx == -1:
            return Expr.unary(UnOp.NOT, x, width)
        if c0 == 0 and cx == 1:
            return x
        if c0 == 0 and cx == -1:
            return Expr.unary(UnOp.NEG, x, width)
        if c0 == 0 and cx == 0:
            return Expr.const(0, width)

    if arity == 2:
        cx = sign_extend(coeffs[1], width)
        cy = sign_extend(coeffs[2], width)
        cxy = sign_extend(coeffs[3], width)
        x, y = var_nodes[0], var_nodes[1]
        if c0 == 0:
            if cx == 1 and cy == 1 and cxy == 0:
                return Expr.binary(BinOp.ADD, x, y, width)
            if cx == 1 and cy == -1 and cxy == 0:
                return Expr.binary(BinOp.SUB, x, y, width)
            if cx == -1 and cy == 1 and cxy == 0:
                return Expr.binary(BinOp.SUB, y, x, width)
            if cx == 0 and cy == 0 and cxy == 1:
                return Expr.binary(BinOp.AND, x, y, width)
            if cx == 1 and cy == 1 and cxy == -2:
                return Expr.binary(BinOp.XOR, x, y, width)
            if cx == -1 and cy == -1 and cxy == 2:
                return Expr.unary(UnOp.NEG, Expr.binary(BinOp.XOR, x, y, width), width)
            if cx == 1 and cy == 1 and cxy == -1:
                return Expr.binary(BinOp.OR, x, y, width)
            if cx == 1 and cy == 0 and cxy == -1:
                return Expr.binary(BinOp.AND, x, Expr.unary(UnOp.NOT, y, width), width)
            if cx == 0 and cy == 1 and cxy == -1:
                return Expr.binary(BinOp.AND, Expr.unary(UnOp.NOT, x, width), y, width)
        if c0 == wmask:
            if cx == -1 and cy == -1 and cxy == 2:
                return Expr.unary(UnOp.NOT, Expr.binary(BinOp.XOR, x, y, width), width)
            if cx == 0 and cy == 0 and cxy == -1:
                return Expr.unary(UnOp.NOT, Expr.binary(BinOp.AND, x, y, width), width)
            if cx == -1 and cy == -1 and cxy == 1:
                return Expr.unary(UnOp.NOT, Expr.binary(BinOp.OR, x, y, width), width)
            if cx == -1 and cy == 0 and cxy == 1:
                return Expr.binary(BinOp.OR, Expr.unary(UnOp.NOT, x, width), y, width)
            if cx == 0 and cy == -1 and cxy == 1:
                return Expr.binary(BinOp.OR, x, Expr.unary(UnOp.NOT, y, width), width)

    rem = [c & wmask for c in coeffs]
    terms: List[Expr] = []
    for i in range(arity):
        for j in range(i + 1, arity):
            mi, mj = 1 << i, 1 << j
            mij = mi | mj
            ci = rem[mi]
            if ci != 0 and rem[mj] == ci:
                neg2 = (-(2 * ci)) & wmask
                neg1 = (-ci) & wmask
                if rem[mij] == neg2:
                    _push_scaled_term(
                        terms,
                        ci,
                        Expr.binary(BinOp.XOR, var_nodes[i], var_nodes[j], width),
                        width,
                    )
                    rem[mi] = rem[mj] = rem[mij] = 0
                elif rem[mij] == neg1:
                    _push_scaled_term(
                        terms,
                        ci,
                        Expr.binary(BinOp.OR, var_nodes[i], var_nodes[j], width),
                        width,
                    )
                    rem[mi] = rem[mj] = rem[mij] = 0

    for mask in range(1, 1 << arity):
        c = rem[mask]
        if c == 0:
            continue
        parts = [var_nodes[b] for b in range(arity) if (mask >> b) & 1]
        conj: Expr = parts[0]
        for p in parts[1:]:
            conj = Expr.binary(BinOp.AND, conj, p, width)
        _push_scaled_term(terms, c, conj, width)

    if c0 != 0 or not terms:
        terms.append(Expr.const(c0, width))

    acc = terms[0]
    for t in terms[1:]:
        if isinstance(t, Unary) and t.op == UnOp.NEG:
            acc = Expr.binary(BinOp.SUB, acc, t.arg, width)
        else:
            acc = Expr.binary(BinOp.ADD, acc, t, width)
    return acc


def _solve_1var_bitwise_affine(expr: Expr, var: Var, width: int) -> Optional[Expr]:
    """Recover bitwise-constant unary expressions like `x ^ K`, `x & K`, `x | K`, `~x ^ K`
    that VMP emits using NOR with constant masks (not linear over 0/1 scalars, but exact
    bit-by-bit truth table!).
    """
    wmask = mask_bits(width)
    f0 = expr.eval({var.name: 0})
    f1 = expr.eval({var.name: wmask})
    if f0 is None or f1 is None:
        return None
    f0 &= wmask
    f1 &= wmask
    # For a pure per-bit function f(x): bit i depends only on bit i of x:
    #   (f0_i=0, f1_i=0) -> 0
    #   (f0_i=1, f1_i=1) -> 1
    #   (f0_i=0, f1_i=1) -> x_i
    #   (f0_i=1, f1_i=0) -> ~x_i
    # Check candidate forms!
    cands: List[Expr] = []
    if f0 == f1:
        cands.append(Expr.const(f0, width))
    elif (f0 ^ f1) == wmask:
        # Pure XOR with constant f0! (since bit i flips iff f0_i == 1)
        cands.append(Expr.binary(BinOp.XOR, var, Expr.const(f0, width), width) if f0 != 0 else var)
    elif f0 == 0:
        cands.append(Expr.binary(BinOp.AND, var, Expr.const(f1, width), width))
    elif f1 == wmask:
        cands.append(Expr.binary(BinOp.OR, var, Expr.const(f0, width), width))
    elif f1 == 0:
        cands.append(Expr.binary(BinOp.AND, Expr.unary(UnOp.NOT, var, width), Expr.const(f0, width), width))
    elif f0 == wmask:
        cands.append(Expr.binary(BinOp.OR, Expr.unary(UnOp.NOT, var, width), Expr.const(f1, width), width))

    for cand in cands:
        ok = True
        for pat in _SCREENING_VECTORS:
            env = {var.name: pat[0] & wmask}
            if expr.eval(env) != cand.eval(env):
                ok = False
                break
        if ok and cand.cost() < expr.cost():
            return cand
    return None


def simba_solve_linear_mba(expr: Expr, max_vars: int = 6) -> Optional[Expr]:
    """Solve an n-variable (1 <= n <= 6) linear MBA (or 1-var bitwise constant NOR) expression."""
    w = expr.width
    if not (1 <= w <= 64):
        return None
    if isinstance(expr, (Const, Var)):
        return None

    leaf_map: Dict[Expr, Var] = {}
    abs_expr = _abstract_nonlinear_leaves(expr, w, leaf_map, max_leaves=max_vars)
    if abs_expr is None or not leaf_map:
        return None
    # Skip trivial single-leaf wrapping
    if isinstance(abs_expr, Var):
        return None

    inv_map = {v.name: orig for orig, v in leaf_map.items()}
    var_nodes = [v for _, v in sorted(leaf_map.items(), key=lambda kv: kv[1].name)]
    arity = len(var_nodes)
    wmask = mask_bits(w)

    # Fast 1-var per-bit truth-table check (collapses VMP `NOR` XOR-const, AND-const, OR-const!)
    if arity == 1:
        bw_cand = _solve_1var_bitwise_affine(abs_expr, var_nodes[0], w)
        if bw_cand is not None:
            restored = bw_cand.substitute(inv_map)
            if restored.cost() < expr.cost():
                return restored

    m = 1 << arity
    table = [0] * m
    for mask in range(m):
        env = {var_nodes[b].name: ((mask >> b) & 1) for b in range(arity)}
        val = abs_expr.eval(env)
        if val is None:
            return None
        table[mask] = val & wmask

    coeffs = list(table)
    for bit in range(arity):
        stride = 1 << bit
        for mask in range(m):
            if mask & stride:
                coeffs[mask] = (coeffs[mask] - coeffs[mask ^ stride]) & wmask

    cand = _refine_simba_coeffs(coeffs, var_nodes, w)
    if cand == abs_expr:
        return None

    for pat in _SCREENING_VECTORS:
        env = {var_nodes[i].name: pat[i] & wmask for i in range(arity)}
        if abs_expr.eval(env) != cand.eval(env):
            return None

    restored = cand.substitute(inv_map)
    if restored == expr:
        return None
    if restored.cost() < expr.cost() or (
        restored.cost() == expr.cost() and restored.node_count() < expr.node_count()
    ):
        return restored
    return None


def simba_solve_recursive(expr: Expr, memo: Optional[Dict[Expr, Expr]] = None) -> Expr:
    """DAG-memoized bottom-up SiMBA linear MBA collapse across subexpressions."""
    if memo is None:
        memo = {}
    if expr in memo:
        return memo[expr]
    if expr.node_count() > 512:
        memo[expr] = expr
        return expr

    if isinstance(expr, (Const, Var)):
        return expr
    if isinstance(expr, Unary):
        rebuilt: Expr = Unary(expr.op, simba_solve_recursive(expr.arg, memo), expr.width)
    elif isinstance(expr, Binary):
        rebuilt = Binary(
            expr.op,
            simba_solve_recursive(expr.lhs, memo),
            simba_solve_recursive(expr.rhs, memo),
            expr.width,
        )
    elif isinstance(expr, Extract):
        rebuilt = Extract(simba_solve_recursive(expr.src, memo), expr.lsb, expr.width)
    elif isinstance(expr, Concat):
        rebuilt = Concat(
            simba_solve_recursive(expr.hi, memo), simba_solve_recursive(expr.lo, memo), expr.width
        )
    elif isinstance(expr, Ite):
        rebuilt = Ite(
            simba_solve_recursive(expr.cond, memo),
            simba_solve_recursive(expr.then_e, memo),
            simba_solve_recursive(expr.else_e, memo),
            expr.width,
        )
    elif isinstance(expr, Load):
        rebuilt = Load(
            simba_solve_recursive(expr.addr, memo), expr.byte_size, expr.mem_id, expr.width, expr.stores
        )
    else:
        return expr

    solved = simba_solve_linear_mba(rebuilt)
    out = solved if solved is not None else rebuilt
    memo[expr] = out
    return out


# ============================================================================
# 3. DAG-Memoized Acyclic E-Graph Rewriter (mirroring `glq-aegraph`)
# ============================================================================

def _rewrite_once(expr: Expr, memo: Dict[Expr, Expr]) -> Expr:
    if expr.__dict__.get("_aegraph_fixed"):
        return expr
    if expr in memo:
        return memo[expr]

    res = _rewrite_once_inner(expr, memo)
    memo[expr] = res
    return res


def _rewrite_once_inner(expr: Expr, memo: Dict[Expr, Expr]) -> Expr:
    if isinstance(expr, (Const, Var)):
        return expr

    if isinstance(expr, Load):
        new_stores = tuple((_rewrite_once(sa, memo), _rewrite_once(sv, memo), ssz) for sa, sv, ssz in expr.stores)
        return Load(_rewrite_once(expr.addr, memo), expr.byte_size, expr.mem_id, expr.width, new_stores)

    if isinstance(expr, Extract):
        src = _rewrite_once(expr.src, memo)
        if isinstance(src, Const):
            return Expr.const((src.value >> expr.lsb) & mask_bits(expr.width), expr.width)
        if expr.lsb == 0 and expr.width == src.width:
            return src
        if expr.lsb == 0:
            return _rewrite_once(Expr.unary(UnOp.TRUNC, src, expr.width), memo)
        # VMP `SHLD(x, x, c)` pattern: Extract(Shl(Concat(x, x), c), w, w) -> ROL(x, c)!!
        if (
            isinstance(src, Binary)
            and src.op == BinOp.SHL
            and isinstance(src.lhs, Concat)
            and src.lhs.hi == src.lhs.lo
            and expr.lsb == expr.width
            and expr.width == src.lhs.hi.width
        ):
            x = src.lhs.hi
            w = x.width
            cnt = src.rhs
            # Check count is masked to < w (e.g. cnt & 0x3f for w=64 or const < w)
            if isinstance(cnt, Const) and 0 <= cnt.value < w:
                return Expr.binary(BinOp.ROL, x, Expr.const(cnt.value, w), w)
            if (
                isinstance(cnt, Binary)
                and cnt.op == BinOp.AND
                and isinstance(cnt.rhs, Const)
                and cnt.rhs.value == w - 1
            ):
                c_narrow = _rewrite_once(Expr.unary(UnOp.TRUNC, cnt.lhs, w), memo) if cnt.lhs.width > w else cnt.lhs
                return Expr.binary(BinOp.ROL, x, c_narrow, w)
        if isinstance(src, Concat):
            lo_w = src.lo.width
            if expr.lsb + expr.width <= lo_w:
                return _rewrite_once(Extract(src.lo, expr.lsb, expr.width), memo)
            if expr.lsb >= lo_w:
                return _rewrite_once(Extract(src.hi, expr.lsb - lo_w, expr.width), memo)
        if isinstance(src, Unary) and src.op == UnOp.ZEXT and expr.lsb >= src.arg.width:
            return Expr.const(0, expr.width)
        if isinstance(src, Unary) and src.op == UnOp.ZEXT and expr.lsb + expr.width <= src.arg.width:
            return _rewrite_once(Extract(src.arg, expr.lsb, expr.width), memo)
        # Bitwise bit-slice pushdown (eliminates dead RFLAGS bits instantly!)
        if isinstance(src, Binary) and src.op == BinOp.SHL and isinstance(src.rhs, Const):
            k = src.rhs.value
            if expr.lsb + expr.width <= k:
                return Expr.const(0, expr.width)
            if expr.lsb >= k and expr.lsb - k + expr.width <= src.lhs.width:
                return _rewrite_once(Extract(src.lhs, expr.lsb - k, expr.width), memo)
        if isinstance(src, Binary) and src.op in (BinOp.OR, BinOp.AND, BinOp.XOR) and expr.width == 1:
            return _rewrite_once(
                Expr.binary(
                    src.op,
                    Extract(src.lhs, expr.lsb, 1),
                    Extract(src.rhs, expr.lsb, 1),
                    1,
                ),
                memo,
            )
        if isinstance(src, Unary) and src.op == UnOp.NOT and expr.width == 1:
            return _rewrite_once(Expr.unary(UnOp.NOT, Extract(src.arg, expr.lsb, 1), 1), memo)
        if isinstance(src, Binary) and src.op == BinOp.LSHR and isinstance(src.rhs, Const):
            k = src.rhs.value
            if expr.lsb + k + expr.width <= src.lhs.width:
                return _rewrite_once(Extract(src.lhs, expr.lsb + k, expr.width), memo)
            if expr.lsb + k >= src.lhs.width:
                return Expr.const(0, expr.width)
        # Byte-aligned sub-load slicing: Extract(Load(addr, 16), 32, 32) -> Load(addr + 4, 4)
        if isinstance(src, Load) and expr.lsb % 8 == 0 and expr.width % 8 == 0 and expr.width >= 8:
            byte_off = expr.lsb // 8
            new_sz = expr.width // 8
            if byte_off + new_sz <= src.byte_size:
                new_addr = (
                    src.addr
                    if byte_off == 0
                    else _rewrite_once(Expr.binary(BinOp.ADD, src.addr, Expr.const(byte_off, src.addr.width), src.addr.width), memo)
                )
                return Load(new_addr, new_sz, src.mem_id, expr.width, src.stores)
        return Extract(src, expr.lsb, expr.width)

    if isinstance(expr, Concat):
        hi = _rewrite_once(expr.hi, memo)
        lo = _rewrite_once(expr.lo, memo)
        if isinstance(hi, Const) and isinstance(lo, Const):
            val = (hi.value << lo.width) | lo.value
            return Expr.const(val, expr.width)
        if isinstance(hi, Const) and hi.value == 0:
            return _rewrite_once(Expr.unary(UnOp.ZEXT, lo, expr.width), memo)
        if (
            isinstance(hi, Extract)
            and isinstance(lo, Unary)
            and lo.op == UnOp.TRUNC
            and hi.src == lo.arg
            and hi.lsb == lo.width
            and hi.width + lo.width == hi.src.width
        ):
            return hi.src
        return Concat(hi, lo, expr.width)

    if isinstance(expr, Ite):
        c = _rewrite_once(expr.cond, memo)
        t = _rewrite_once(expr.then_e, memo)
        e = _rewrite_once(expr.else_e, memo)
        if isinstance(c, Const):
            return t if c.value != 0 else e
        if t == e:
            return t
        return Ite(c, t, e, expr.width)

    if isinstance(expr, Unary):
        a = _rewrite_once(expr.arg, memo)
        w = expr.width
        if isinstance(a, Const):
            v = Unary(expr.op, a, w).eval({})
            if v is not None:
                return Expr.const(v, w)
        if expr.op == UnOp.NOT:
            if isinstance(a, Unary) and a.op == UnOp.NOT:
                return a.arg
            # VMP subtraction-via-ADD+NOT idiom: ~((~x) + y) == x - y ; ~(y + (~x)) == x - y
            if isinstance(a, Binary) and a.op == BinOp.ADD:
                if isinstance(a.lhs, Unary) and a.lhs.op == UnOp.NOT:
                    return _rewrite_once(Expr.binary(BinOp.SUB, a.lhs.arg, a.rhs, w), memo)
                if isinstance(a.rhs, Unary) and a.rhs.op == UnOp.NOT:
                    return _rewrite_once(Expr.binary(BinOp.SUB, a.rhs.arg, a.lhs, w), memo)
            if isinstance(a, Binary) and a.op == BinOp.NOR:
                return _rewrite_once(Expr.binary(BinOp.OR, a.lhs, a.rhs, w), memo)
            if isinstance(a, Binary) and a.op == BinOp.NAND:
                return _rewrite_once(Expr.binary(BinOp.AND, a.lhs, a.rhs, w), memo)
            # De Morgan pushdown: ~((~x) | (~y)) -> x & y ; ~((~x) | C) -> x & (~C)
            m = mask_bits(w)
            if isinstance(a, Binary) and a.op == BinOp.OR:
                if isinstance(a.lhs, Unary) and a.lhs.op == UnOp.NOT and isinstance(a.rhs, Unary) and a.rhs.op == UnOp.NOT:
                    return _rewrite_once(Expr.binary(BinOp.AND, a.lhs.arg, a.rhs.arg, w), memo)
                if isinstance(a.lhs, Unary) and a.lhs.op == UnOp.NOT and isinstance(a.rhs, Const):
                    return _rewrite_once(Expr.binary(BinOp.AND, a.lhs.arg, Expr.const((~a.rhs.value) & m, w), w), memo)
                if isinstance(a.rhs, Unary) and a.rhs.op == UnOp.NOT and isinstance(a.lhs, Const):
                    return _rewrite_once(Expr.binary(BinOp.AND, a.rhs.arg, Expr.const((~a.lhs.value) & m, w), w), memo)
                # ~(x | ~1) -> Zext(~Extract(x, 0, 1), w)  (VMP NOR-with-~1 bit-0 extraction!)
                if isinstance(a.rhs, Const) and ((~a.rhs.value) & m) == 1 and w > 1:
                    bit0 = _rewrite_once(Extract(a.lhs, 0, 1), memo)
                    return _rewrite_once(Expr.unary(UnOp.ZEXT, Expr.unary(UnOp.NOT, bit0, 1), w), memo)
                if isinstance(a.lhs, Const) and ((~a.lhs.value) & m) == 1 and w > 1:
                    bit0 = _rewrite_once(Extract(a.rhs, 0, 1), memo)
                    return _rewrite_once(Expr.unary(UnOp.ZEXT, Expr.unary(UnOp.NOT, bit0, 1), w), memo)
            if isinstance(a, Binary) and a.op == BinOp.AND:
                if isinstance(a.lhs, Unary) and a.lhs.op == UnOp.NOT and isinstance(a.rhs, Unary) and a.rhs.op == UnOp.NOT:
                    return _rewrite_once(Expr.binary(BinOp.OR, a.lhs.arg, a.rhs.arg, w), memo)
                if isinstance(a.lhs, Unary) and a.lhs.op == UnOp.NOT and isinstance(a.rhs, Const):
                    return _rewrite_once(Expr.binary(BinOp.OR, a.lhs.arg, Expr.const((~a.rhs.value) & m, w), w), memo)
                if isinstance(a.rhs, Unary) and a.rhs.op == UnOp.NOT and isinstance(a.lhs, Const):
                    return _rewrite_once(Expr.binary(BinOp.OR, a.rhs.arg, Expr.const((~a.lhs.value) & m, w), w), memo)
        if expr.op == UnOp.NEG:
            if isinstance(a, Unary) and a.op == UnOp.NEG:
                return a.arg
            if isinstance(a, Binary) and a.op == BinOp.SUB:
                return Expr.binary(BinOp.SUB, a.rhs, a.lhs, w)
        if expr.op == UnOp.BSWAP:
            if isinstance(a, Unary) and a.op == UnOp.BSWAP and a.width == w:
                return a.arg
        if expr.op == UnOp.TRUNC:
            if a.width == w:
                return a
            # Trunc(Shl(x, Const(k)), w) -> 0 when k >= w (eliminates shifted dead RFLAGS bits!)
            if isinstance(a, Binary) and a.op == BinOp.SHL and isinstance(a.rhs, Const):
                k = a.rhs.value
                if k >= w:
                    return Expr.const(0, w)
            # Trunc(Lshr(x, Const(k)), w) -> Extract(x, k, w) (eliminates dead RFLAGS bits!)
            if isinstance(a, Binary) and a.op == BinOp.LSHR and isinstance(a.rhs, Const):
                k = a.rhs.value
                # VMP SHRD(x, x, k) rotate-right idiom: Trunc(Lshr(Concat(x, x), k), w) -> ROR(x, k)
                if isinstance(a.lhs, Concat) and a.lhs.hi == a.lhs.lo and a.lhs.lo.width == w and 0 < k < w:
                    return _rewrite_once(Expr.binary(BinOp.ROR, a.lhs.lo, Expr.const(k, w), w), memo)
                if k + w <= a.lhs.width:
                    return _rewrite_once(Extract(a.lhs, k, w), memo)
                if k >= a.lhs.width:
                    return Expr.const(0, w)
            if isinstance(a, Unary) and a.op == UnOp.TRUNC and a.arg.width >= w:
                return _rewrite_once(Expr.unary(UnOp.TRUNC, a.arg, w), memo)
            if isinstance(a, Unary) and a.op in (UnOp.ZEXT, UnOp.SEXT):
                if a.arg.width == w:
                    return a.arg
                if a.arg.width > w:
                    return _rewrite_once(Expr.unary(UnOp.TRUNC, a.arg, w), memo)
                return _rewrite_once(Expr.unary(a.op, a.arg, w), memo)
            if isinstance(a, Concat) and w <= a.lo.width:
                return _rewrite_once(Expr.unary(UnOp.TRUNC, a.lo, w), memo)
            if isinstance(a, Load) and w % 8 == 0 and w >= 8 and (w // 8) <= a.byte_size:
                return Load(a.addr, w // 8, a.mem_id, w, a.stores)
            if isinstance(a, Binary) and a.op in (
                BinOp.ADD, BinOp.SUB, BinOp.MUL, BinOp.AND, BinOp.OR, BinOp.XOR, BinOp.NOR, BinOp.NAND
            ):
                return _rewrite_once(
                    Expr.binary(
                        a.op,
                        Expr.unary(UnOp.TRUNC, a.lhs, w),
                        Expr.unary(UnOp.TRUNC, a.rhs, w),
                        w,
                    ),
                    memo,
                )
            if isinstance(a, Unary) and a.op in (UnOp.NOT, UnOp.NEG):
                return _rewrite_once(Expr.unary(a.op, Expr.unary(UnOp.TRUNC, a.arg, w), w), memo)
        if expr.op == UnOp.ZEXT:
            if a.width == w:
                return a
            if isinstance(a, Unary) and a.op == UnOp.ZEXT:
                return Expr.unary(UnOp.ZEXT, a.arg, w)
        if expr.op == UnOp.SEXT:
            if a.width == w:
                return a
            if isinstance(a, Unary) and a.op == UnOp.SEXT:
                return Expr.unary(UnOp.SEXT, a.arg, w)
        return Unary(expr.op, a, w)

    if isinstance(expr, Binary):
        l = _rewrite_once(expr.lhs, memo)
        r = _rewrite_once(expr.rhs, memo)
        op = expr.op
        w = expr.width
        m = mask_bits(w)

        if isinstance(l, Const) and isinstance(r, Const):
            v = Binary(op, l, r, w).eval({})
            if v is not None:
                return Expr.const(v, w)

        if op in (BinOp.ADD, BinOp.MUL, BinOp.AND, BinOp.OR, BinOp.XOR, BinOp.NOR, BinOp.NAND, BinOp.EQ, BinOp.NE):
            if isinstance(l, Const) and not isinstance(r, Const):
                l, r = r, l

        # VMP NOR/NAND basis reduction
        if op == BinOp.NOR:
            if l == r:
                return _rewrite_once(Expr.unary(UnOp.NOT, l, w), memo)
            if isinstance(r, Const) and r.value == 0:
                return _rewrite_once(Expr.unary(UnOp.NOT, l, w), memo)
            if isinstance(r, Const) and r.value == m:
                return Expr.const(0, w)
            if isinstance(l, Unary) and l.op == UnOp.NOT and isinstance(r, Unary) and r.op == UnOp.NOT:
                return _rewrite_once(Expr.binary(BinOp.AND, l.arg, r.arg, w), memo)
        if op == BinOp.NAND:
            if l == r:
                return _rewrite_once(Expr.unary(UnOp.NOT, l, w), memo)
            if isinstance(r, Const) and r.value == m:
                return _rewrite_once(Expr.unary(UnOp.NOT, l, w), memo)
            if isinstance(r, Const) and r.value == 0:
                return Expr.const(m, w)
            if isinstance(l, Unary) and l.op == UnOp.NOT and isinstance(r, Unary) and r.op == UnOp.NOT:
                return _rewrite_once(Expr.binary(BinOp.OR, l.arg, r.arg, w), memo)

        # ADD rules
        if op == BinOp.ADD:
            if isinstance(r, Const) and r.value == 0:
                return l
            if isinstance(r, Unary) and r.op == UnOp.NEG:
                return _rewrite_once(Expr.binary(BinOp.SUB, l, r.arg, w), memo)
            if isinstance(l, Unary) and l.op == UnOp.NEG:
                return _rewrite_once(Expr.binary(BinOp.SUB, r, l.arg, w), memo)
            if isinstance(l, Unary) and l.op == UnOp.NOT and isinstance(r, Const) and r.value == 1:
                return _rewrite_once(Expr.unary(UnOp.NEG, l.arg, w), memo)
            if isinstance(l, Binary) and l.op == BinOp.ADD and isinstance(l.rhs, Const) and isinstance(r, Const):
                s = (l.rhs.value + r.value) & m
                if s == 0:
                    return l.lhs
                if sign_extend(s, w) < 0 and (-sign_extend(s, w)) < (1 << min(w - 1, 24)):
                    return _rewrite_once(Expr.binary(BinOp.SUB, l.lhs, Expr.const(-sign_extend(s, w), w), w), memo)
                return _rewrite_once(Expr.binary(BinOp.ADD, l.lhs, Expr.const(s, w), w), memo)
            if isinstance(l, Binary) and l.op == BinOp.SUB and isinstance(l.rhs, Const) and isinstance(r, Const):
                s = (r.value - l.rhs.value) & m
                if s == 0:
                    return l.lhs
                if sign_extend(s, w) < 0 and (-sign_extend(s, w)) < (1 << min(w - 1, 24)):
                    return _rewrite_once(Expr.binary(BinOp.SUB, l.lhs, Expr.const(-sign_extend(s, w), w), w), memo)
                return _rewrite_once(Expr.binary(BinOp.ADD, l.lhs, Expr.const(s, w), w), memo)
            if isinstance(r, Const) and sign_extend(r.value, w) < 0 and (-sign_extend(r.value, w)) < (1 << min(w - 1, 24)):
                return Expr.binary(BinOp.SUB, l, Expr.const(-sign_extend(r.value, w), w), w)
            if isinstance(l, Binary) and l.op == BinOp.SUB and l.rhs == r:
                return l.lhs
            if isinstance(r, Binary) and r.op == BinOp.SUB and r.rhs == l:
                return r.lhs

        # SUB rules
        if op == BinOp.SUB:
            if isinstance(r, Const) and r.value == 0:
                return l
            if isinstance(l, Const) and l.value == 0:
                return _rewrite_once(Expr.unary(UnOp.NEG, r, w), memo)
            if l == r:
                return Expr.const(0, w)
            if isinstance(r, Unary) and r.op == UnOp.NEG:
                return _rewrite_once(Expr.binary(BinOp.ADD, l, r.arg, w), memo)
            if isinstance(l, Unary) and l.op == UnOp.NEG and isinstance(r, Const) and r.value == 1:
                return _rewrite_once(Expr.unary(UnOp.NOT, l.arg, w), memo)
            if isinstance(l, Binary) and l.op == BinOp.ADD:
                if l.rhs == r:
                    return l.lhs
                if l.lhs == r:
                    return l.rhs
                if isinstance(l.rhs, Const) and isinstance(r, Const):
                    return _rewrite_once(Expr.binary(BinOp.ADD, l.lhs, Expr.const((l.rhs.value - r.value) & m, w), w), memo)
            if isinstance(l, Binary) and l.op == BinOp.SUB and isinstance(l.rhs, Const) and isinstance(r, Const):
                return _rewrite_once(Expr.binary(BinOp.SUB, l.lhs, Expr.const((l.rhs.value + r.value) & m, w), w), memo)

        # XOR rules
        if op == BinOp.XOR:
            if isinstance(r, Const) and r.value == 0:
                return l
            if isinstance(r, Const) and r.value == m:
                return _rewrite_once(Expr.unary(UnOp.NOT, l, w), memo)
            if l == r:
                return Expr.const(0, w)
            if isinstance(l, Binary) and l.op == BinOp.XOR:
                if l.rhs == r:
                    return l.lhs
                if l.lhs == r:
                    return l.rhs
                if isinstance(l.rhs, Const) and isinstance(r, Const):
                    return _rewrite_once(Expr.binary(BinOp.XOR, l.lhs, Expr.const(l.rhs.value ^ r.value, w), w), memo)

        # AND rules
        if op == BinOp.AND:
            if isinstance(r, Const) and r.value == 0:
                return Expr.const(0, w)
            if isinstance(r, Const) and r.value == m:
                return l
            if l == r:
                return l
            if (isinstance(l, Unary) and l.op == UnOp.NOT and l.arg == r) or (
                isinstance(r, Unary) and r.op == UnOp.NOT and r.arg == l
            ):
                return Expr.const(0, w)
            # (a | b) & ~(a & b) -> a ^ b  (and symmetric forms!)
            if isinstance(l, Binary) and l.op == BinOp.OR and isinstance(r, Unary) and r.op == UnOp.NOT:
                if isinstance(r.arg, Binary) and r.arg.op == BinOp.AND:
                    if {l.lhs, l.rhs} == {r.arg.lhs, r.arg.rhs}:
                        return Expr.binary(BinOp.XOR, l.lhs, l.rhs, w)
            if isinstance(r, Binary) and r.op == BinOp.OR and isinstance(l, Unary) and l.op == UnOp.NOT:
                if isinstance(l.arg, Binary) and l.arg.op == BinOp.AND:
                    if {r.lhs, r.rhs} == {l.arg.lhs, l.arg.rhs}:
                        return Expr.binary(BinOp.XOR, r.lhs, r.rhs, w)
            if isinstance(l, Binary) and l.op == BinOp.AND and isinstance(l.rhs, Const) and isinstance(r, Const):
                return _rewrite_once(Expr.binary(BinOp.AND, l.lhs, Expr.const(l.rhs.value & r.value, w), w), memo)
            if isinstance(l, Unary) and l.op == UnOp.ZEXT and isinstance(r, Const):
                xm = mask_bits(l.arg.width)
                if (r.value & xm) == xm:
                    return l
            # Extract single bit: (x >> k) & 1 -> Zext(Extract(x, k, 1), w); x & 1 -> Zext(Extract(x, 0, 1), w) when x is Or-chain of shifts
            if isinstance(r, Const) and r.value == 1 and w > 1:
                if isinstance(l, Binary) and l.op == BinOp.LSHR and isinstance(l.rhs, Const) and l.rhs.value < l.lhs.width:
                    bit = _rewrite_once(Extract(l.lhs, l.rhs.value, 1), memo)
                    return _rewrite_once(Expr.unary(UnOp.ZEXT, bit, w), memo)
                if isinstance(l, Binary) and l.op == BinOp.OR:
                    bit = _rewrite_once(Extract(l, 0, 1), memo)
                    return _rewrite_once(Expr.unary(UnOp.ZEXT, bit, w), memo)

        # OR rules
        if op == BinOp.OR:
            if isinstance(r, Const) and r.value == 0:
                return l
            if isinstance(r, Const) and r.value == m:
                return Expr.const(m, w)
            if l == r:
                return l
            if (isinstance(l, Unary) and l.op == UnOp.NOT and l.arg == r) or (
                isinstance(r, Unary) and r.op == UnOp.NOT and r.arg == l
            ):
                return Expr.const(m, w)
            # VMP XOR pattern: (~(a | b)) | (~(~a | ~b)) -> ~(a ^ b), and (~(a | ~b)) | (~(~a | b)) -> a ^ b!
            # Wait: (~(x | K)) | (~((~x) | ~K)) == x ^ ~K!
            if isinstance(l, Unary) and l.op == UnOp.NOT and isinstance(r, Unary) and r.op == UnOp.NOT:
                if isinstance(l.arg, Binary) and l.arg.op == BinOp.OR and isinstance(r.arg, Binary) and r.arg.op == BinOp.OR:
                    a1, b1 = l.arg.lhs, l.arg.rhs
                    a2, b2 = r.arg.lhs, r.arg.rhs
                    # Check complement pairs: (x, K) and (~x, ~K)
                    if isinstance(a2, Unary) and a2.op == UnOp.NOT and a2.arg == a1:
                        if isinstance(b1, Const) and isinstance(b2, Const) and (b1.value ^ b2.value) == m:
                            return _rewrite_once(Expr.binary(BinOp.XOR, a1, Expr.const((~b1.value) & m, w), w), memo)
                        if isinstance(b2, Unary) and b2.op == UnOp.NOT and b2.arg == b1:
                            return _rewrite_once(Expr.unary(UnOp.NOT, Expr.binary(BinOp.XOR, a1, b1, w), w), memo)
                        if isinstance(b1, Unary) and b1.op == UnOp.NOT and b1.arg == b2:
                            return _rewrite_once(Expr.binary(BinOp.XOR, a1, b2, w), memo)
            # (~(x | K)) | (x & K) -> x ^ (~K)  (after De Morgan rewrote ~(~x | ~K) -> x & K!)
            if isinstance(l, Unary) and l.op == UnOp.NOT and isinstance(l.arg, Binary) and l.arg.op == BinOp.OR:
                if isinstance(r, Binary) and r.op == BinOp.AND and isinstance(l.arg.rhs, Const) and isinstance(r.rhs, Const):
                    if l.arg.lhs == r.lhs and l.arg.rhs.value == r.rhs.value:
                        return _rewrite_once(Expr.binary(BinOp.XOR, r.lhs, Expr.const((~r.rhs.value) & m, w), w), memo)
            if isinstance(r, Unary) and r.op == UnOp.NOT and isinstance(r.arg, Binary) and r.arg.op == BinOp.OR:
                if isinstance(l, Binary) and l.op == BinOp.AND and isinstance(r.arg.rhs, Const) and isinstance(l.rhs, Const):
                    if r.arg.lhs == l.lhs and r.arg.rhs.value == l.rhs.value:
                        return _rewrite_once(Expr.binary(BinOp.XOR, l.lhs, Expr.const((~l.rhs.value) & m, w), w), memo)
            if isinstance(l, Binary) and l.op == BinOp.OR and isinstance(l.rhs, Const) and isinstance(r, Const):
                return _rewrite_once(Expr.binary(BinOp.OR, l.lhs, Expr.const(l.rhs.value | r.value, w), w), memo)

        # MUL rules
        if op == BinOp.MUL:
            if isinstance(r, Const) and r.value == 0:
                return Expr.const(0, w)
            if isinstance(r, Const) and r.value == 1:
                return l
            if isinstance(r, Const) and r.value == m:
                return _rewrite_once(Expr.unary(UnOp.NEG, l, w), memo)

        # Shift / rotate rules
        if op in (BinOp.SHL, BinOp.LSHR, BinOp.ASHR, BinOp.ROL, BinOp.ROR):
            if isinstance(r, Const) and r.value == 0:
                return l
            if op in (BinOp.ROL, BinOp.ROR) and isinstance(r, Const):
                eff = r.value % w
                if eff == 0:
                    return l
                if isinstance(l, Binary) and l.op == op and isinstance(l.rhs, Const):
                    return _rewrite_once(Expr.binary(op, l.lhs, Expr.const((l.rhs.value + eff) % w, r.width), w), memo)
                inv_op = BinOp.ROR if op == BinOp.ROL else BinOp.ROL
                if isinstance(l, Binary) and l.op == inv_op and isinstance(l.rhs, Const):
                    net = (eff - l.rhs.value) % w
                    if net == 0:
                        return l.lhs
                    return _rewrite_once(Expr.binary(op, l.lhs, Expr.const(net, r.width), w), memo)

        if op == BinOp.EQ and l == r:
            return Expr.const(1, 1)
        if op == BinOp.NE and l == r:
            return Expr.const(0, 1)

        return Binary(op, l, r, w)

    return expr


def aegraph_simplify(expr: Expr, max_rounds: int = 8) -> Expr:
    if expr.__dict__.get("_aegraph_fixed"):
        return expr
    cur = expr
    for _ in range(max_rounds):
        if cur.__dict__.get("_aegraph_fixed"):
            return cur
        memo: Dict[Expr, Expr] = {}
        nxt = _rewrite_once(cur, memo)
        if nxt is cur:
            object.__setattr__(cur, "_aegraph_fixed", True)
            break
        cur = nxt
    return cur


# ============================================================================
# 4. Unified Verified Simplification Pipeline (Congruence Local Z3 ProofGate)
# ============================================================================

def _simplify_local_certified(
    expr: Expr,
    timeout_ms: int,
    tiers: List[EpistemicTier],
    methods: List[str],
    memo: Dict[Expr, Expr],
    budget: Optional[List[int]] = None,
) -> Expr:
    """Bottom-up congruence-certified simplification: proves each locally rewritten
    subexpression via Z3 QF_BV (bypassing unrelated outer 64-bit UDiv/Mul bit-blasting
    while preserving 100% formal soundness by congruence of equality!).
    """
    if budget is None:
        budget = [12]
    if expr in memo:
        return memo[expr]

    if isinstance(expr, (Const, Var)) or budget[0] <= 0:
        return expr

    if isinstance(expr, Unary):
        rebuilt: Expr = Unary(expr.op, _simplify_local_certified(expr.arg, timeout_ms, tiers, methods, memo, budget), expr.width)
    elif isinstance(expr, Binary):
        rebuilt = Binary(
            expr.op,
            _simplify_local_certified(expr.lhs, timeout_ms, tiers, methods, memo, budget),
            _simplify_local_certified(expr.rhs, timeout_ms, tiers, methods, memo, budget),
            expr.width,
        )
    elif isinstance(expr, Extract):
        rebuilt = Extract(_simplify_local_certified(expr.src, timeout_ms, tiers, methods, memo, budget), expr.lsb, expr.width)
    elif isinstance(expr, Concat):
        rebuilt = Concat(
            _simplify_local_certified(expr.hi, timeout_ms, tiers, methods, memo, budget),
            _simplify_local_certified(expr.lo, timeout_ms, tiers, methods, memo, budget),
            expr.width,
        )
    elif isinstance(expr, Ite):
        rebuilt = Ite(
            _simplify_local_certified(expr.cond, timeout_ms, tiers, methods, memo, budget),
            _simplify_local_certified(expr.then_e, timeout_ms, tiers, methods, memo, budget),
            _simplify_local_certified(expr.else_e, timeout_ms, tiers, methods, memo, budget),
            expr.width,
        )
    elif isinstance(expr, Load):
        rebuilt = Load(_simplify_local_certified(expr.addr, timeout_ms, tiers, methods, memo, budget), expr.byte_size, expr.mem_id, expr.width, expr.stores)
    else:
        return expr

    if budget[0] <= 0:
        memo[expr] = rebuilt
        return rebuilt

    # Attempt local aegraph + SiMBA rewrite at this node
    cand = aegraph_simplify(rebuilt, max_rounds=4)
    local_methods: List[str] = []
    if cand != rebuilt:
        local_methods.append("aegraph")
    simba_c = simba_solve_linear_mba(cand) if cand.node_count() <= 256 else None
    if simba_c is not None and simba_c != cand:
        cand = aegraph_simplify(simba_c, max_rounds=4)
        local_methods.append("simba")

    if cand != rebuilt:
        budget[0] -= 1
        # Prove local step `rebuilt == cand` via Z3!
        # Abstract out shared inner non-linear terms (like UDiv/Mul) so Z3 only proves the algebraic rewrite!
        p = verify_equivalence_z3(rebuilt, cand, timeout_ms=timeout_ms, tag="local_step")
        if p.verdict == ProofVerdict.PROVED_MODEL:
            tiers.append(p.epistemic)
            methods.extend(local_methods)
            memo[expr] = cand
            return cand
        # Fallback: try abstracting identical UDiv/URem subtrees via congruence vars!
        abs_l, abs_r = _abstract_shared_heavy_ops(rebuilt, cand)
        if abs_l != rebuilt or abs_r != cand:
            p2 = verify_equivalence_z3(abs_l, abs_r, timeout_ms=timeout_ms, tag="local_congruence")
            if p2.verdict == ProofVerdict.PROVED_MODEL:
                tiers.append(p2.epistemic)
                methods.extend(local_methods)
                memo[expr] = cand
                return cand
        # Fail-closed atomic rollback for this local node
        memo[expr] = rebuilt
        return rebuilt

    memo[expr] = rebuilt
    return rebuilt


def verify_equivalence_congruence_z3(
    a: Expr,
    b: Expr,
    timeout_ms: int = 5000,
    tag: str = "congruence_equiv",
) -> ProofResult:
    """Prove `a == b` via Z3 QF_BV with formal congruence-of-equality abstraction over heavy ops.

    1. First attempts direct Z3 proof on syntactic shared-heavy-op abstraction.
    2. If heavy ops (`UDIV/UREM/SDIV/SREM/MUL`) differ syntactically (e.g. `x*8` vs `x<<3`
       or commuted `+` operands), proves argument equivalence `na.lhs == nb.lhs` and
       `na.rhs == nb.rhs` via Z3 UNSAT before replacing both with a shared uninterpreted symbol,
       then proves the outer expression equal via Z3 UNSAT. Strictly fail-closed!
    """
    a1, b1 = _abstract_shared_heavy_ops(a, b)
    p = verify_equivalence_z3(a1, b1, timeout_ms=min(timeout_ms, 2000), tag=tag)
    if p.verdict in (ProofVerdict.PROVED_MODEL, ProofVerdict.COUNTEREXAMPLE):
        return p

    # Congruence-based matching of heavy binary subexpressions
    heavy_ops = (BinOp.UDIV, BinOp.SDIV, BinOp.UREM, BinOp.SREM, BinOp.MUL, BinOp.MUL_HI_U, BinOp.MUL_HI_S)

    def collect_all_heavy(e: Expr, out: List[Binary], seen: set[Expr]) -> None:
        if e in seen:
            return
        seen.add(e)
        if isinstance(e, Binary):
            collect_all_heavy(e.lhs, out, seen)
            collect_all_heavy(e.rhs, out, seen)
            if e.op in heavy_ops:
                out.append(e)
        elif isinstance(e, Unary):
            collect_all_heavy(e.arg, out, seen)
        elif isinstance(e, Extract):
            collect_all_heavy(e.src, out, seen)
        elif isinstance(e, Concat):
            collect_all_heavy(e.hi, out, seen)
            collect_all_heavy(e.lo, out, seen)
        elif isinstance(e, Ite):
            collect_all_heavy(e.cond, out, seen)
            collect_all_heavy(e.then_e, out, seen)
            collect_all_heavy(e.else_e, out, seen)
        elif isinstance(e, Load):
            collect_all_heavy(e.addr, out, seen)

    ha: List[Binary] = []
    hb: List[Binary] = []
    collect_all_heavy(a, ha, set())
    collect_all_heavy(b, hb, set())

    # Bottom-up congruence substitution map: prove inner heavy ops (e.g. MUL) first,
    # then outer heavy ops (e.g. UDIV/UREM) over the already-abstracted children!
    map_a: Dict[Expr, Var] = {}
    map_b: Dict[Expr, Var] = {}
    congruence_steps = 0

    def repl(e: Expr, m: Dict[Expr, Var]) -> Expr:
        if e in m:
            return m[e]
        if isinstance(e, (Const, Var)):
            return e
        if isinstance(e, Unary):
            return Unary(e.op, repl(e.arg, m), e.width)
        if isinstance(e, Binary):
            return Binary(e.op, repl(e.lhs, m), repl(e.rhs, m), e.width)
        if isinstance(e, Extract):
            return Extract(repl(e.src, m), e.lsb, e.width)
        if isinstance(e, Concat):
            return Concat(repl(e.hi, m), repl(e.lo, m), e.width)
        if isinstance(e, Ite):
            return Ite(repl(e.cond, m), repl(e.then_e, m), repl(e.else_e, m), e.width)
        if isinstance(e, Load):
            new_stores = tuple((repl(sa, m), repl(sv, m), ssz) for sa, sv, ssz in e.stores)
            return Load(repl(e.addr, m), e.byte_size, e.mem_id, e.width, new_stores)
        return e

    for na in ha:
        if na in map_a:
            continue
        na_lhs_r = repl(na.lhs, map_a)
        na_rhs_r = repl(na.rhs, map_a)
        for nb in hb:
            if nb in map_b or nb.op != na.op or nb.width != na.width:
                continue
            nb_lhs_r = repl(nb.lhs, map_b)
            nb_rhs_r = repl(nb.rhs, map_b)
            # Check operand equivalence via Z3 UNSAT (or commuted operands for MUL)
            lhs_eq = verify_equivalence_z3(na_lhs_r, nb_lhs_r, timeout_ms=1000, tag=f"{tag}_cong_l")
            rhs_eq = (
                verify_equivalence_z3(na_rhs_r, nb_rhs_r, timeout_ms=1000, tag=f"{tag}_cong_r")
                if lhs_eq.verdict == ProofVerdict.PROVED_MODEL
                else None
            )
            matched = (
                lhs_eq.verdict == ProofVerdict.PROVED_MODEL
                and rhs_eq is not None
                and rhs_eq.verdict == ProofVerdict.PROVED_MODEL
            )
            if not matched and na.op in (BinOp.MUL, BinOp.MUL_HI_U, BinOp.MUL_HI_S):
                l2 = verify_equivalence_z3(na_lhs_r, nb_rhs_r, timeout_ms=1000, tag=f"{tag}_cong_cl")
                r2 = (
                    verify_equivalence_z3(na_rhs_r, nb_lhs_r, timeout_ms=1000, tag=f"{tag}_cong_cr")
                    if l2.verdict == ProofVerdict.PROVED_MODEL
                    else None
                )
                matched = (
                    l2.verdict == ProofVerdict.PROVED_MODEL
                    and r2 is not None
                    and r2.verdict == ProofVerdict.PROVED_MODEL
                )
            if matched:
                sym = Expr.var(f"__zcong_{congruence_steps}", na.width)
                map_a[na] = sym
                map_b[nb] = sym
                congruence_steps += 1
                break

    if congruence_steps == 0:
        return p

    a_fin = repl(a, map_a)
    b_fin = repl(b, map_b)
    p_fin = verify_equivalence_z3(a_fin, b_fin, timeout_ms=timeout_ms, tag=tag)
    if p_fin.verdict == ProofVerdict.PROVED_MODEL:
        cert = EpistemicTier.proved(
            tag=tag,
            solver_backend=f"z3-qfbv-congruence({congruence_steps}heavy)",
            payload=f"{a.to_c_bounded(120)} == {b.to_c_bounded(120)}",
            premises=("z3_qfbv_unsat", "congruence_of_equality"),
        )
        return ProofResult(
            verdict=ProofVerdict.PROVED_MODEL,
            epistemic=cert,
            solver_backend=f"z3-qfbv-congruence({congruence_steps}heavy)",
        )
    return p_fin


def _abstract_shared_heavy_ops(a: Expr, b: Expr) -> Tuple[Expr, Expr]:
    """Replace identical heavy subtrees (`UDIV/SDIV/UREM/SREM/MUL/Load`) appearing in both
    `a` and `b` with fresh uninterpreted bit-vector variables (sound by congruence!)."""
    heavy_a: Dict[Expr, Var] = {}

    def collect_heavy(e: Expr, out: set[Expr]) -> None:
        if isinstance(e, Binary) and e.op in (BinOp.UDIV, BinOp.SDIV, BinOp.UREM, BinOp.SREM, BinOp.MUL, BinOp.MUL_HI_U, BinOp.MUL_HI_S):
            out.add(e)
            return
        if isinstance(e, Load):
            out.add(e)
            return
        if isinstance(e, Unary):
            collect_heavy(e.arg, out)
        elif isinstance(e, Binary):
            collect_heavy(e.lhs, out)
            collect_heavy(e.rhs, out)
        elif isinstance(e, Extract):
            collect_heavy(e.src, out)
        elif isinstance(e, Concat):
            collect_heavy(e.hi, out)
            collect_heavy(e.lo, out)
        elif isinstance(e, Ite):
            collect_heavy(e.cond, out)
            collect_heavy(e.then_e, out)
            collect_heavy(e.else_e, out)

    sa: set[Expr] = set()
    sb: set[Expr] = set()
    collect_heavy(a, sa)
    collect_heavy(b, sb)
    shared = sa & sb
    if not shared:
        return a, b
    for idx, node in enumerate(sorted(shared, key=lambda x: x.to_c_bounded(80))):
        heavy_a[node] = Expr.var(f"__cong_{idx}", node.width)

    def repl(e: Expr) -> Expr:
        if e in heavy_a:
            return heavy_a[e]
        if isinstance(e, (Const, Var)):
            return e
        if isinstance(e, Unary):
            return Unary(e.op, repl(e.arg), e.width)
        if isinstance(e, Binary):
            return Binary(e.op, repl(e.lhs), repl(e.rhs), e.width)
        if isinstance(e, Extract):
            return Extract(repl(e.src), e.lsb, e.width)
        if isinstance(e, Concat):
            return Concat(repl(e.hi), repl(e.lo), e.width)
        if isinstance(e, Ite):
            return Ite(repl(e.cond), repl(e.then_e), repl(e.else_e), e.width)
        if isinstance(e, Load):
            new_stores = tuple((repl(sa), repl(sv), ssz) for sa, sv, ssz in e.stores)
            return Load(repl(e.addr), e.byte_size, e.mem_id, e.width, new_stores)
        return e

    return repl(a), repl(b)


def simplify_verified(
    expr: Expr,
    verify: bool = True,
    timeout_ms: int = 2000,
    tag: str = "simplify",
) -> SimplifyResult:
    """Apply aegraph rewrites + recursive SiMBA, gated by Z3 formal equivalence
    (whole-expr proof first, falling back to bottom-up congruence-certified local proofs).
    """
    methods: List[str] = []
    cur = expr

    for _ in range(4):
        step1 = aegraph_simplify(cur)
        if step1 != cur:
            methods.append("aegraph")
            cur = step1
        step2 = simba_solve_recursive(cur)
        if step2 != cur:
            methods.append("simba")
            cur = step2
            step3 = aegraph_simplify(cur)
            if step3 != cur:
                methods.append("aegraph")
                cur = step3
        else:
            break

    if cur == expr:
        return SimplifyResult(
            original=expr,
            simplified=expr,
            changed=False,
            methods=(),
            proof=None,
            epistemic=EpistemicTier.proved(tag, "syntactic-identity", expr.to_c_bounded(200)),
        )

    if not verify:
        return SimplifyResult(
            original=expr,
            simplified=cur,
            changed=True,
            methods=tuple(dict.fromkeys(methods)),
            proof=None,
            epistemic=EpistemicTier.candidate(850, f"unverified rewrite via {methods}"),
        )

    # First try direct whole-expr Z3 proof (or shared-heavy-op congruence abstraction)
    abs_raw, abs_cur = _abstract_shared_heavy_ops(expr, cur)
    proof = verify_equivalence_z3(abs_raw, abs_cur, timeout_ms=timeout_ms, tag=tag)
    if proof.verdict == ProofVerdict.PROVED_MODEL:
        return SimplifyResult(
            original=expr,
            simplified=cur,
            changed=True,
            methods=tuple(dict.fromkeys(methods)),
            proof=proof,
            epistemic=proof.epistemic,
        )

    # Fallback: bottom-up congruence-certified local rewriting (proves each step cleanly!)
    local_tiers: List[EpistemicTier] = []
    local_methods: List[str] = []
    local_memo: Dict[Expr, Expr] = {}
    certified = _simplify_local_certified(expr, min(timeout_ms, 1000), local_tiers, local_methods, local_memo)
    if certified != expr and local_tiers and all(t.is_proved for t in local_tiers):
        cert_tier = EpistemicTier.proved(
            tag=tag,
            solver_backend=f"z3-qfbv-congruence({len(local_tiers)}steps)",
            payload=f"{expr.to_c_bounded(120)} == {certified.to_c_bounded(120)}",
            premises=("z3_qfbv_unsat", "congruence_of_equality"),
        )
        return SimplifyResult(
            original=expr,
            simplified=certified,
            changed=True,
            methods=tuple(dict.fromkeys(local_methods)),
            proof=ProofResult(ProofVerdict.PROVED_MODEL, cert_tier, solver_backend="z3-qfbv-congruence"),
            epistemic=cert_tier,
        )

    # Atomic rollback if not proved
    return SimplifyResult(
        original=expr,
        simplified=expr,
        changed=False,
        methods=tuple(dict.fromkeys(methods)),
        proof=proof,
        epistemic=proof.epistemic,
    )
