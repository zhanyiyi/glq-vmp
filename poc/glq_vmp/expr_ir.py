"""Bit-exact expression IR modeled on GLQ `HighExpr` and `glq-aegraph::PureOp`.

Supports 1..128-bit modular bit-vector arithmetic, hash-consing friendly
immutable AST nodes, concrete evaluation, Z3 bit-vector translation,
algebraic cost scoring, and readable C expression emission.
"""

from __future__ import annotations

from enum import Enum
import math
import struct
from typing import Dict, Mapping, Optional, Sequence, Tuple
import weakref
import z3

# Global hash-consing table modeled on GLQ `glq-aegraph` GVN interning:
# guarantees structurally equal `Expr` nodes share identical object identity (`is`),
# making `==` and `hash()` strictly O(1) even on deeply shared DAGs.
_EXPR_INTERN: "weakref.WeakValueDictionary[tuple, Expr]" = weakref.WeakValueDictionary()


def _intern_expr(cls: type, key: tuple, attrs: Mapping[str, object]) -> "Expr":
    full_key = (cls, key)
    existing = _EXPR_INTERN.get(full_key)
    if existing is not None:
        return existing
    obj = object.__new__(cls)
    for k, v in attrs.items():
        object.__setattr__(obj, k, v)
    object.__setattr__(obj, "_cached_hash", hash(full_key))
    _EXPR_INTERN[full_key] = obj
    return obj


def mask_bits(width: int) -> int:
    if width <= 0:
        return 0
    return (1 << width) - 1


def sign_extend(val: int, width: int) -> int:
    val &= mask_bits(width)
    sign_bit = 1 << (width - 1)
    if val & sign_bit:
        return val - (1 << width)
    return val


class UnOp(str, Enum):
    NOT = "not"
    NEG = "neg"
    ZEXT = "zext"
    SEXT = "sext"
    TRUNC = "trunc"
    BSWAP = "bswap"
    BOOL_NOT = "bool_not"
    # IEEE-754 floating-point unary & conversion ops (bit-vector encodings)
    FSQRT32 = "fsqrt32"
    FSQRT64 = "fsqrt64"
    F32_TO_F64 = "f32_to_f64"
    F64_TO_F32 = "f64_to_f32"
    SI32_TO_F32 = "si32_to_f32"
    SI64_TO_F32 = "si64_to_f32"
    SI32_TO_F64 = "si32_to_f64"
    SI64_TO_F64 = "si64_to_f64"
    F32_TO_SI32_TRUNC = "f32_to_si32_trunc"
    F32_TO_SI64_TRUNC = "f32_to_si64_trunc"
    F64_TO_SI32_TRUNC = "f64_to_si32_trunc"
    F64_TO_SI64_TRUNC = "f64_to_si64_trunc"
    F32_TO_SI32_RNE = "f32_to_si32_rne"
    F32_TO_SI64_RNE = "f32_to_si64_rne"
    F64_TO_SI32_RNE = "f64_to_si32_rne"
    F64_TO_SI64_RNE = "f64_to_si64_rne"


class BinOp(str, Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    MUL_HI_U = "mul_hi_u"
    MUL_HI_S = "mul_hi_s"
    UDIV = "udiv"
    SDIV = "sdiv"
    UREM = "urem"
    SREM = "srem"
    AND = "and"
    OR = "or"
    XOR = "xor"
    NOR = "nor"
    NAND = "nand"
    SHL = "shl"
    LSHR = "lshr"
    ASHR = "ashr"
    ROL = "rol"
    ROR = "ror"
    EQ = "eq"
    NE = "ne"
    ULT = "ult"
    ULE = "ule"
    SLT = "slt"
    SLE = "sle"
    CARRY_ADD = "carry_add"
    BORROW_SUB = "borrow_sub"
    OF_ADD = "of_add"
    OF_SUB = "of_sub"
    # IEEE-754 floating-point binary & comparison ops (bit-vector encodings)
    FADD32 = "fadd32"
    FSUB32 = "fsub32"
    FMUL32 = "fmul32"
    FDIV32 = "fdiv32"
    FMIN32 = "fmin32"
    FMAX32 = "fmax32"
    FADD64 = "fadd64"
    FSUB64 = "fsub64"
    FMUL64 = "fmul64"
    FDIV64 = "fdiv64"
    FMIN64 = "fmin64"
    FMAX64 = "fmax64"
    FCMP32_EQ = "fcmp32_eq"
    FCMP32_LT = "fcmp32_lt"
    FCMP32_UNORD = "fcmp32_unord"
    FCMP64_EQ = "fcmp64_eq"
    FCMP64_LT = "fcmp64_lt"
    FCMP64_UNORD = "fcmp64_unord"


def _bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _f32_to_bits(v: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", v))[0]
    except OverflowError:
        return 0xFF800000 if math.copysign(1.0, v) < 0 else 0x7F800000


def _bits_to_f64(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b & 0xFFFFFFFFFFFFFFFF))[0]


def _f64_to_bits(v: float) -> int:
    try:
        return struct.unpack("<Q", struct.pack("<d", v))[0]
    except OverflowError:
        return 0xFFF0000000000000 if math.copysign(1.0, v) < 0 else 0x7FF0000000000000


def _float_to_sint(v: float, width: int, rne: bool) -> int:
    indef = 1 << (width - 1)
    if math.isnan(v) or math.isinf(v):
        return indef
    iv = int(round(v)) if rne else int(math.trunc(v))
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1
    if iv < lo or iv > hi:
        return indef
    return iv & mask_bits(width)


class Expr:
    """Immutable hash-consed bit-vector expression DAG node with O(1) identity equality."""

    width: int
    _cached_hash: int

    def _key(self) -> tuple:
        raise NotImplementedError

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: object) -> bool:
        return self is other

    def eval(self, env: Mapping[str, int], _memo: Optional[Dict["Expr", Optional[int]]] = None) -> Optional[int]:
        if _memo is None:
            _memo = {}
        if self in _memo:
            return _memo[self]
        res = self._eval_impl(env, _memo)
        _memo[self] = res
        return res

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict["Expr", Optional[int]]) -> Optional[int]:
        raise NotImplementedError

    def to_z3(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Optional[Dict["Expr", z3.BitVecRef]] = None) -> z3.BitVecRef:
        if _memo is None:
            _memo = {}
        if self in _memo:
            return _memo[self]
        res = self._to_z3_impl(z3_vars, _memo)
        _memo[self] = res
        return res

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict["Expr", z3.BitVecRef]) -> z3.BitVecRef:
        raise NotImplementedError

    def free_vars(self) -> set[tuple[str, int]]:
        cached = self.__dict__.get("_cached_fvs")
        if cached is None:
            cached = frozenset(self._free_vars_impl())
            object.__setattr__(self, "_cached_fvs", cached)
        return set(cached)

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        raise NotImplementedError

    def cost(self) -> int:
        cached = self.__dict__.get("_cached_cost")
        if cached is None:
            cached = self._cost_impl()
            object.__setattr__(self, "_cached_cost", cached)
        return cached

    def _cost_impl(self) -> int:
        raise NotImplementedError

    def node_count(self) -> int:
        cached = self.__dict__.get("_cached_nc")
        if cached is None:
            cached = self._node_count_impl()
            object.__setattr__(self, "_cached_nc", cached)
        return cached

    def _node_count_impl(self) -> int:
        raise NotImplementedError

    def to_c(self) -> str:
        raise NotImplementedError

    def to_c_bounded(self, max_chars: int = 240) -> str:
        """Safe O(max_chars) preview string that preserves exact `to_c()` on small trees
        and never blows up exponentially on deeply shared DAGs (e.g. 8-round xorshift)."""
        if self.node_count() <= 256:
            return self.to_c()[:max_chars]
        buf: list[str] = []
        rem = [max_chars]

        def walk(e: "Expr") -> None:
            if rem[0] <= 0:
                return
            if isinstance(e, Const):
                s = e.to_c()
                buf.append(s)
                rem[0] -= len(s)
            elif isinstance(e, Var):
                buf.append(e.name)
                rem[0] -= len(e.name)
            elif isinstance(e, Unary):
                prefix = {
                    UnOp.NOT: "(~", UnOp.NEG: "(-", UnOp.BOOL_NOT: "(!",
                    UnOp.ZEXT: f"((uint{e.width}_t)", UnOp.TRUNC: f"((uint{e.width}_t)",
                    UnOp.SEXT: f"((int{e.width}_t)",
                }.get(e.op, f"{e.op.value}(")
                buf.append(prefix)
                rem[0] -= len(prefix)
                walk(e.arg)
                if rem[0] > 0:
                    buf.append(")")
                    rem[0] -= 1
            elif isinstance(e, Binary):
                buf.append("(")
                rem[0] -= 1
                walk(e.lhs)
                if rem[0] > 0:
                    op_s = f" {e.op.value} "
                    buf.append(op_s)
                    rem[0] -= len(op_s)
                walk(e.rhs)
                if rem[0] > 0:
                    buf.append(")")
                    rem[0] -= 1
            elif isinstance(e, Extract):
                buf.append(f"ext{e.width}(")
                rem[0] -= 7
                walk(e.src)
                if rem[0] > 0:
                    buf.append(f",{e.lsb})")
                    rem[0] -= 4
            elif isinstance(e, Concat):
                buf.append("cat(")
                rem[0] -= 4
                walk(e.hi)
                if rem[0] > 0:
                    buf.append(",")
                    rem[0] -= 1
                walk(e.lo)
                if rem[0] > 0:
                    buf.append(")")
                    rem[0] -= 1
            elif isinstance(e, Ite):
                buf.append("(")
                rem[0] -= 1
                walk(e.cond)
                if rem[0] > 0:
                    buf.append("?")
                    rem[0] -= 1
                walk(e.then_e)
                if rem[0] > 0:
                    buf.append(":")
                    rem[0] -= 1
                walk(e.else_e)
                if rem[0] > 0:
                    buf.append(")")
                    rem[0] -= 1
            elif isinstance(e, Load):
                buf.append(f"*u{e.width}(")
                rem[0] -= 6
                walk(e.addr)
                if rem[0] > 0:
                    buf.append(")")
                    rem[0] -= 1
            if rem[0] <= 0:
                buf.append("...")

        walk(self)
        return "".join(buf)[:max_chars]

    def dag_size(self) -> int:
        """Count distinct DAG nodes in O(|V|) without exponential tree blowup."""
        seen: set["Expr"] = set()
        stack: list["Expr"] = [self]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if isinstance(cur, Unary):
                stack.append(cur.arg)
            elif isinstance(cur, Binary):
                stack.append(cur.lhs)
                stack.append(cur.rhs)
            elif isinstance(cur, Extract):
                stack.append(cur.src)
            elif isinstance(cur, Concat):
                stack.append(cur.hi)
                stack.append(cur.lo)
            elif isinstance(cur, Ite):
                stack.append(cur.cond)
                stack.append(cur.then_e)
                stack.append(cur.else_e)
            elif isinstance(cur, Load):
                stack.append(cur.addr)
        return len(seen)

    def to_c_ssa(self, temp_prefix: str = "t") -> Tuple[list[str], str]:
        """Emit O(|V|) SSA temp declarations for shared sub-DAGs (prevents 2^24 blowup on crypto/xorshift!)."""
        # Fast path: small trees emit directly without temporaries
        if self.node_count() <= 128:
            return [], self.to_c()

        parents: Dict["Expr", int] = {}
        order: list["Expr"] = []
        visited: set["Expr"] = set()

        def dfs(e: "Expr") -> None:
            parents[e] = parents.get(e, 0) + 1
            if e in visited:
                return
            visited.add(e)
            if isinstance(e, Unary):
                dfs(e.arg)
            elif isinstance(e, Binary):
                dfs(e.lhs)
                dfs(e.rhs)
            elif isinstance(e, Extract):
                dfs(e.src)
            elif isinstance(e, Concat):
                dfs(e.hi)
                dfs(e.lo)
            elif isinstance(e, Ite):
                dfs(e.cond)
                dfs(e.then_e)
                dfs(e.else_e)
            elif isinstance(e, Load):
                dfs(e.addr)
            order.append(e)

        dfs(self)
        names: Dict["Expr", str] = {}
        decls: list[str] = []

        def fmt(e: "Expr") -> str:
            if e in names:
                return names[e]
            if isinstance(e, (Const, Var)):
                return e.to_c()
            if isinstance(e, Unary):
                inner = fmt(e.arg)
                if e.op == UnOp.NOT:
                    return f"(~{inner})"
                if e.op == UnOp.NEG:
                    return f"(-{inner})"
                if e.op == UnOp.BOOL_NOT:
                    return f"(!{inner})"
                if e.op in (UnOp.ZEXT, UnOp.TRUNC):
                    return f"((uint{e.width}_t){inner})"
                if e.op == UnOp.SEXT:
                    return f"((int{e.width}_t)(int{e.arg.width}_t){inner})"
                if e.op == UnOp.BSWAP:
                    return f"bswap{e.width}({inner})"
                return f"{e.op.value}({inner})"
            if isinstance(e, Binary):
                l, r = fmt(e.lhs), fmt(e.rhs)
                sym_map = {
                    BinOp.ADD: "+", BinOp.SUB: "-", BinOp.MUL: "*",
                    BinOp.UDIV: "/", BinOp.SDIV: "/", BinOp.UREM: "%", BinOp.SREM: "%",
                    BinOp.AND: "&", BinOp.OR: "|", BinOp.XOR: "^",
                    BinOp.SHL: "<<", BinOp.LSHR: ">>", BinOp.ASHR: ">>",
                    BinOp.EQ: "==", BinOp.NE: "!=",
                    BinOp.ULT: "<", BinOp.ULE: "<=", BinOp.SLT: "<", BinOp.SLE: "<=",
                }
                if e.op in sym_map:
                    return f"({l} {sym_map[e.op]} {r})"
                if e.op == BinOp.NOR:
                    return f"(~({l} | {r}))"
                if e.op == BinOp.NAND:
                    return f"(~({l} & {r}))"
                if e.op == BinOp.ROL:
                    return f"rol{e.width}({l}, {r})"
                if e.op == BinOp.ROR:
                    return f"ror{e.width}({l}, {r})"
                return f"{e.op.value}({l}, {r})"
            if isinstance(e, Extract):
                s = fmt(e.src)
                return f"((uint{e.width}_t){s})" if e.lsb == 0 else f"((uint{e.width}_t)({s} >> {e.lsb}))"
            if isinstance(e, Concat):
                return f"concat({fmt(e.hi)}, {fmt(e.lo)})"
            if isinstance(e, Ite):
                return f"({fmt(e.cond)} ? {fmt(e.then_e)} : {fmt(e.else_e)})"
            if isinstance(e, Load):
                return f"*(uint{e.width}_t *)({fmt(e.addr)})"
            return e.to_c()

        t_idx = 0
        for node in order:
            if node is self or isinstance(node, (Const, Var)):
                continue
            if parents.get(node, 0) >= 2 and node.node_count() >= 4:
                t_idx += 1
                tname = f"{temp_prefix}{t_idx}"
                rhs = fmt(node)
                decls.append(f"uint{node.width}_t {tname} = {rhs};")
                names[node] = tname
        return decls, fmt(self)

    def substitute(self, mapping: Mapping[str, "Expr"], _memo: Optional[Dict["Expr", "Expr"]] = None) -> "Expr":
        if _memo is None:
            _memo = {}
        if self in _memo:
            return _memo[self]
        res = self._substitute_impl(mapping, _memo)
        _memo[self] = res
        return res

    def _substitute_impl(self, mapping: Mapping[str, "Expr"], _memo: Dict["Expr", "Expr"]) -> "Expr":
        raise NotImplementedError

    # Convenience constructors
    @staticmethod
    def const(value: int, width: int) -> "Const":
        return Const(value & mask_bits(width), width)

    @staticmethod
    def var(name: str, width: int) -> "Var":
        return Var(name, width)

    @staticmethod
    def unary(op: UnOp, arg: "Expr", width: Optional[int] = None) -> "Unary":
        w = arg.width if width is None else width
        return Unary(op, arg, w)

    @staticmethod
    def binary(op: BinOp, lhs: "Expr", rhs: "Expr", width: Optional[int] = None) -> "Binary":
        if width is None:
            if op in (
                BinOp.EQ, BinOp.NE, BinOp.ULT, BinOp.ULE, BinOp.SLT, BinOp.SLE,
                BinOp.CARRY_ADD, BinOp.BORROW_SUB, BinOp.OF_ADD, BinOp.OF_SUB,
                BinOp.FCMP32_EQ, BinOp.FCMP32_LT, BinOp.FCMP32_UNORD,
                BinOp.FCMP64_EQ, BinOp.FCMP64_LT, BinOp.FCMP64_UNORD,
            ):
                w = 1
            else:
                w = lhs.width
        else:
            w = width
        return Binary(op, lhs, rhs, w)

    @staticmethod
    def extract(src: "Expr", lsb: int, width: int) -> "Extract":
        return Extract(src, lsb, width)

    @staticmethod
    def concat(hi: "Expr", lo: "Expr") -> "Concat":
        return Concat(hi, lo, hi.width + lo.width)

    @staticmethod
    def ite(cond: "Expr", then_e: "Expr", else_e: "Expr") -> "Ite":
        assert then_e.width == else_e.width, (
            f"Ite width mismatch: {then_e.width} vs {else_e.width}"
        )
        return Ite(cond, then_e, else_e, then_e.width)

    @staticmethod
    def load(
        addr: "Expr",
        byte_size: int,
        mem_id: int = 0,
        stores: Tuple[Tuple["Expr", "Expr", int], ...] = (),
    ) -> "Load":
        return Load(addr, byte_size, mem_id, byte_size * 8, stores)


class Const(Expr):
    value: int
    width: int

    def __new__(cls, value: int, width: int) -> "Const":
        return _intern_expr(cls, (value, width), {"value": value, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Const(value={self.value!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.value, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        return self.value & mask_bits(self.width)

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        return z3.BitVecVal(self.value & mask_bits(self.width), self.width)

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return set()

    def _cost_impl(self) -> int:
        return 1

    def _node_count_impl(self) -> int:
        return 1

    def to_c(self) -> str:
        if self.value <= 9:
            return str(self.value)
        return f"0x{self.value:x}"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        return self


class Var(Expr):
    name: str
    width: int

    def __new__(cls, name: str, width: int) -> "Var":
        return _intern_expr(cls, (name, width), {"name": name, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Var(name={self.name!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.name, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        if self.name not in env:
            return None
        return env[self.name] & mask_bits(self.width)

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        key = f"{self.name}:{self.width}"
        if key not in z3_vars:
            z3_vars[key] = z3.BitVec(self.name, self.width)
        return z3_vars[key]

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return {(self.name, self.width)}

    def _cost_impl(self) -> int:
        return 1

    def _node_count_impl(self) -> int:
        return 1

    def to_c(self) -> str:
        return self.name

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        if self.name in mapping:
            rep = mapping[self.name]
            if rep.width == self.width:
                return rep
            if rep.width > self.width:
                return Expr.unary(UnOp.TRUNC, rep, self.width)
            return Expr.unary(UnOp.ZEXT, rep, self.width)
        return self


class Unary(Expr):
    op: UnOp
    arg: Expr
    width: int

    def __new__(cls, op: UnOp, arg: Expr, width: int) -> "Unary":
        return _intern_expr(cls, (op, arg, width), {"op": op, "arg": arg, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Unary(op={self.op!r}, arg={self.arg!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.op, self.arg, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        a = self.arg.eval(env, _memo)
        if a is None:
            return None
        m = mask_bits(self.width)
        if self.op == UnOp.NOT:
            return (~a) & m
        if self.op == UnOp.NEG:
            return (-a) & m
        if self.op == UnOp.ZEXT:
            return (a & mask_bits(self.arg.width)) & m
        if self.op == UnOp.SEXT:
            return sign_extend(a, self.arg.width) & m
        if self.op == UnOp.TRUNC:
            return a & m
        if self.op == UnOp.BOOL_NOT:
            return 1 if (a & mask_bits(self.arg.width)) == 0 else 0
        if self.op == UnOp.BSWAP:
            nbytes = self.width // 8
            b = (a & m).to_bytes(nbytes, "little")
            return int.from_bytes(b[::-1], "little")
        if self.op == UnOp.FSQRT32:
            f = _bits_to_f32(a)
            if math.isnan(f) or f < 0.0:
                return 0x7FC00000
            return _f32_to_bits(math.sqrt(f))
        if self.op == UnOp.FSQRT64:
            f = _bits_to_f64(a)
            if math.isnan(f) or f < 0.0:
                return 0x7FF8000000000000
            return _f64_to_bits(math.sqrt(f))
        if self.op == UnOp.F32_TO_F64:
            return _f64_to_bits(_bits_to_f32(a))
        if self.op == UnOp.F64_TO_F32:
            return _f32_to_bits(_bits_to_f64(a))
        if self.op == UnOp.SI32_TO_F32:
            return _f32_to_bits(float(sign_extend(a, 32)))
        if self.op == UnOp.SI64_TO_F32:
            return _f32_to_bits(float(sign_extend(a, 64)))
        if self.op == UnOp.SI32_TO_F64:
            return _f64_to_bits(float(sign_extend(a, 32)))
        if self.op == UnOp.SI64_TO_F64:
            return _f64_to_bits(float(sign_extend(a, 64)))
        if self.op == UnOp.F32_TO_SI32_TRUNC:
            return _float_to_sint(_bits_to_f32(a), 32, rne=False)
        if self.op == UnOp.F32_TO_SI64_TRUNC:
            return _float_to_sint(_bits_to_f32(a), 64, rne=False)
        if self.op == UnOp.F64_TO_SI32_TRUNC:
            return _float_to_sint(_bits_to_f64(a), 32, rne=False)
        if self.op == UnOp.F64_TO_SI64_TRUNC:
            return _float_to_sint(_bits_to_f64(a), 64, rne=False)
        if self.op == UnOp.F32_TO_SI32_RNE:
            return _float_to_sint(_bits_to_f32(a), 32, rne=True)
        if self.op == UnOp.F32_TO_SI64_RNE:
            return _float_to_sint(_bits_to_f32(a), 64, rne=True)
        if self.op == UnOp.F64_TO_SI32_RNE:
            return _float_to_sint(_bits_to_f64(a), 32, rne=True)
        if self.op == UnOp.F64_TO_SI64_RNE:
            return _float_to_sint(_bits_to_f64(a), 64, rne=True)
        return None

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        a = self.arg.to_z3(z3_vars, _memo)
        if self.op == UnOp.NOT:
            return ~a
        if self.op == UnOp.NEG:
            return -a
        if self.op == UnOp.ZEXT:
            if self.width == self.arg.width:
                return a
            if self.width > self.arg.width:
                return z3.ZeroExt(self.width - self.arg.width, a)
            return z3.Extract(self.width - 1, 0, a)
        if self.op == UnOp.SEXT:
            if self.width == self.arg.width:
                return a
            if self.width > self.arg.width:
                return z3.SignExt(self.width - self.arg.width, a)
            return z3.Extract(self.width - 1, 0, a)
        if self.op == UnOp.TRUNC:
            if self.width == self.arg.width:
                return a
            return z3.Extract(self.width - 1, 0, a)
        if self.op == UnOp.BOOL_NOT:
            return z3.If(a == 0, z3.BitVecVal(1, self.width), z3.BitVecVal(0, self.width))
        if self.op == UnOp.BSWAP:
            nbytes = self.width // 8
            chunks = [z3.Extract(8 * (i + 1) - 1, 8 * i, a) for i in range(nbytes)]
            return z3.Concat(*chunks)
        if self.op == UnOp.FSQRT32:
            return z3.fpToIEEEBV(z3.fpSqrt(z3.RNE(), z3.fpBVToFP(a, z3.Float32())))
        if self.op == UnOp.FSQRT64:
            return z3.fpToIEEEBV(z3.fpSqrt(z3.RNE(), z3.fpBVToFP(a, z3.Float64())))
        if self.op == UnOp.F32_TO_F64:
            return z3.fpToIEEEBV(z3.fpFPToFP(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.Float64()))
        if self.op == UnOp.F64_TO_F32:
            return z3.fpToIEEEBV(z3.fpFPToFP(z3.RNE(), z3.fpBVToFP(a, z3.Float64()), z3.Float32()))
        if self.op in (UnOp.SI32_TO_F32, UnOp.SI64_TO_F32):
            return z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), a, z3.Float32()))
        if self.op in (UnOp.SI32_TO_F64, UnOp.SI64_TO_F64):
            return z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), a, z3.Float64()))
        if self.op in (UnOp.F32_TO_SI32_TRUNC, UnOp.F32_TO_SI64_TRUNC):
            return z3.fpToSBV(z3.RTZ(), z3.fpBVToFP(a, z3.Float32()), z3.BitVecSort(self.width))
        if self.op in (UnOp.F64_TO_SI32_TRUNC, UnOp.F64_TO_SI64_TRUNC):
            return z3.fpToSBV(z3.RTZ(), z3.fpBVToFP(a, z3.Float64()), z3.BitVecSort(self.width))
        if self.op in (UnOp.F32_TO_SI32_RNE, UnOp.F32_TO_SI64_RNE):
            return z3.fpToSBV(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.BitVecSort(self.width))
        if self.op in (UnOp.F64_TO_SI32_RNE, UnOp.F64_TO_SI64_RNE):
            return z3.fpToSBV(z3.RNE(), z3.fpBVToFP(a, z3.Float64()), z3.BitVecSort(self.width))
        raise ValueError(f"Unsupported unary op {self.op}")

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return self.arg.free_vars()

    def _cost_impl(self) -> int:
        op_cost = {
            UnOp.NOT: 2,
            UnOp.NEG: 2,
            UnOp.ZEXT: 1,
            UnOp.SEXT: 2,
            UnOp.TRUNC: 1,
            UnOp.BSWAP: 2,
            UnOp.BOOL_NOT: 2,
        }.get(self.op, 4)
        return op_cost + self.arg.cost()

    def _node_count_impl(self) -> int:
        return 1 + self.arg.node_count()

    def to_c(self) -> str:
        inner = self.arg.to_c()
        if self.op == UnOp.NOT:
            return f"(~{inner})"
        if self.op == UnOp.NEG:
            return f"(-{inner})"
        if self.op == UnOp.BOOL_NOT:
            return f"(!{inner})"
        if self.op == UnOp.ZEXT:
            return f"((uint{self.width}_t){inner})"
        if self.op == UnOp.SEXT:
            return f"((int{self.width}_t)(int{self.arg.width}_t){inner})"
        if self.op == UnOp.TRUNC:
            return f"((uint{self.width}_t){inner})"
        if self.op == UnOp.BSWAP:
            return f"bswap{self.width}({inner})"
        return f"{self.op.value}({inner})"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        return Unary(self.op, self.arg.substitute(mapping, _memo), self.width)


class Binary(Expr):
    op: BinOp
    lhs: Expr
    rhs: Expr
    width: int

    def __new__(cls, op: BinOp, lhs: Expr, rhs: Expr, width: int) -> "Binary":
        return _intern_expr(cls, (op, lhs, rhs, width), {"op": op, "lhs": lhs, "rhs": rhs, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Binary(op={self.op!r}, lhs={self.lhs!r}, rhs={self.rhs!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.op, self.lhs, self.rhs, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        l = self.lhs.eval(env, _memo)
        r = self.rhs.eval(env, _memo)
        if l is None or r is None:
            return None
        w = self.lhs.width
        m = mask_bits(w)
        out_m = mask_bits(self.width)
        l &= m
        r_m = r & mask_bits(self.rhs.width)
        if self.op == BinOp.ADD:
            return (l + r_m) & out_m
        if self.op == BinOp.SUB:
            return (l - r_m) & out_m
        if self.op == BinOp.MUL:
            return (l * r_m) & out_m
        if self.op == BinOp.MUL_HI_U:
            return ((l * r_m) >> w) & out_m
        if self.op == BinOp.MUL_HI_S:
            return ((sign_extend(l, w) * sign_extend(r_m, w)) >> w) & out_m
        if self.op == BinOp.UDIV:
            if r_m == 0:
                return None
            return (l // r_m) & out_m
        if self.op == BinOp.UREM:
            if r_m == 0:
                return None
            return (l % r_m) & out_m
        if self.op == BinOp.SDIV:
            rs = sign_extend(r_m, w)
            if rs == 0:
                return None
            ls = sign_extend(l, w)
            q = int(ls / rs) if (ls >= 0) == (rs >= 0) else -((abs(ls)) // abs(rs))
            return q & out_m
        if self.op == BinOp.SREM:
            rs = sign_extend(r_m, w)
            if rs == 0:
                return None
            ls = sign_extend(l, w)
            q = int(ls / rs) if (ls >= 0) == (rs >= 0) else -((abs(ls)) // abs(rs))
            return (ls - q * rs) & out_m
        if self.op == BinOp.AND:
            return (l & r_m) & out_m
        if self.op == BinOp.OR:
            return (l | r_m) & out_m
        if self.op == BinOp.XOR:
            return (l ^ r_m) & out_m
        if self.op == BinOp.NOR:
            return (~(l | r_m)) & out_m
        if self.op == BinOp.NAND:
            return (~(l & r_m)) & out_m
        if self.op == BinOp.SHL:
            sh = r_m & (63 if w == 64 else 31)
            return ((l << sh) & out_m) if sh < w else 0
        if self.op == BinOp.LSHR:
            sh = r_m & (63 if w == 64 else 31)
            return ((l >> sh) & out_m) if sh < w else 0
        if self.op == BinOp.ASHR:
            sh = r_m & (63 if w == 64 else 31)
            ls = sign_extend(l, w)
            return (ls >> min(sh, w - 1)) & out_m
        if self.op == BinOp.ROL:
            sh = r_m % w
            return (((l << sh) | (l >> ((w - sh) % w))) if sh else l) & out_m
        if self.op == BinOp.ROR:
            sh = r_m % w
            return (((l >> sh) | (l << ((w - sh) % w))) if sh else l) & out_m
        if self.op == BinOp.EQ:
            return 1 if l == r_m else 0
        if self.op == BinOp.NE:
            return 1 if l != r_m else 0
        if self.op == BinOp.ULT:
            return 1 if l < r_m else 0
        if self.op == BinOp.ULE:
            return 1 if l <= r_m else 0
        if self.op == BinOp.SLT:
            return 1 if sign_extend(l, w) < sign_extend(r_m, w) else 0
        if self.op == BinOp.SLE:
            return 1 if sign_extend(l, w) <= sign_extend(r_m, w) else 0
        if self.op == BinOp.CARRY_ADD:
            return 1 if (l + r_m) > m else 0
        if self.op == BinOp.BORROW_SUB:
            return 1 if l < r_m else 0
        if self.op == BinOp.OF_ADD:
            res = (l + r_m) & m
            sl, sr, sres = (l >> (w - 1)) & 1, (r_m >> (w - 1)) & 1, (res >> (w - 1)) & 1
            return 1 if (sl == sr and sres != sl) else 0
        if self.op == BinOp.OF_SUB:
            res = (l - r_m) & m
            sl, sr, sres = (l >> (w - 1)) & 1, (r_m >> (w - 1)) & 1, (res >> (w - 1)) & 1
            return 1 if (sl != sr and sres != sl) else 0
        # IEEE-754 f32 binary ops
        if self.op in (
            BinOp.FADD32, BinOp.FSUB32, BinOp.FMUL32, BinOp.FDIV32,
            BinOp.FMIN32, BinOp.FMAX32, BinOp.FCMP32_EQ, BinOp.FCMP32_LT, BinOp.FCMP32_UNORD,
        ):
            fl, fr = _bits_to_f32(l), _bits_to_f32(r_m)
            if self.op == BinOp.FADD32:
                return _f32_to_bits(fl + fr)
            if self.op == BinOp.FSUB32:
                return _f32_to_bits(fl - fr)
            if self.op == BinOp.FMUL32:
                return _f32_to_bits(fl * fr)
            if self.op == BinOp.FDIV32:
                if fr == 0.0:
                    if math.isnan(fl) or fl == 0.0:
                        return 0x7FC00000
                    sgn = (l ^ r_m) & 0x80000000
                    return sgn | 0x7F800000
                return _f32_to_bits(fl / fr)
            if self.op == BinOp.FMIN32:
                return l if (not math.isnan(fl) and not math.isnan(fr) and fl < fr) else r_m
            if self.op == BinOp.FMAX32:
                return l if (not math.isnan(fl) and not math.isnan(fr) and fl > fr) else r_m
            if self.op == BinOp.FCMP32_UNORD:
                return 1 if (math.isnan(fl) or math.isnan(fr)) else 0
            if self.op == BinOp.FCMP32_EQ:
                return 1 if (not math.isnan(fl) and not math.isnan(fr) and fl == fr) else 0
            if self.op == BinOp.FCMP32_LT:
                return 1 if (not math.isnan(fl) and not math.isnan(fr) and fl < fr) else 0
        # IEEE-754 f64 binary ops
        if self.op in (
            BinOp.FADD64, BinOp.FSUB64, BinOp.FMUL64, BinOp.FDIV64,
            BinOp.FMIN64, BinOp.FMAX64, BinOp.FCMP64_EQ, BinOp.FCMP64_LT, BinOp.FCMP64_UNORD,
        ):
            fl, fr = _bits_to_f64(l), _bits_to_f64(r_m)
            if self.op == BinOp.FADD64:
                return _f64_to_bits(fl + fr)
            if self.op == BinOp.FSUB64:
                return _f64_to_bits(fl - fr)
            if self.op == BinOp.FMUL64:
                return _f64_to_bits(fl * fr)
            if self.op == BinOp.FDIV64:
                if fr == 0.0:
                    if math.isnan(fl) or fl == 0.0:
                        return 0x7FF8000000000000
                    sgn = (l ^ r_m) & 0x8000000000000000
                    return sgn | 0x7FF0000000000000
                return _f64_to_bits(fl / fr)
            if self.op == BinOp.FMIN64:
                return l if (not math.isnan(fl) and not math.isnan(fr) and fl < fr) else r_m
            if self.op == BinOp.FMAX64:
                return l if (not math.isnan(fl) and not math.isnan(fr) and fl > fr) else r_m
            if self.op == BinOp.FCMP64_UNORD:
                return 1 if (math.isnan(fl) or math.isnan(fr)) else 0
            if self.op == BinOp.FCMP64_EQ:
                return 1 if (not math.isnan(fl) and not math.isnan(fr) and fl == fr) else 0
            if self.op == BinOp.FCMP64_LT:
                return 1 if (not math.isnan(fl) and not math.isnan(fr) and fl < fr) else 0
        return None

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        l = self.lhs.to_z3(z3_vars, _memo)
        r = self.rhs.to_z3(z3_vars, _memo)
        w = self.lhs.width
        if r.size() != w and self.op not in (BinOp.SHL, BinOp.LSHR, BinOp.ASHR, BinOp.ROL, BinOp.ROR):
            r = z3.ZeroExt(w - r.size(), r) if r.size() < w else z3.Extract(w - 1, 0, r)
        if self.op == BinOp.ADD:
            return l + r
        if self.op == BinOp.SUB:
            return l - r
        if self.op == BinOp.MUL:
            return l * r
        if self.op == BinOp.MUL_HI_U:
            prod = z3.ZeroExt(w, l) * z3.ZeroExt(w, r)
            return z3.Extract(2 * w - 1, w, prod)
        if self.op == BinOp.MUL_HI_S:
            prod = z3.SignExt(w, l) * z3.SignExt(w, r)
            return z3.Extract(2 * w - 1, w, prod)
        if self.op == BinOp.UDIV:
            return z3.UDiv(l, r)
        if self.op == BinOp.UREM:
            return z3.URem(l, r)
        if self.op == BinOp.SDIV:
            return l / r
        if self.op == BinOp.SREM:
            return z3.SRem(l, r)
        if self.op == BinOp.AND:
            return l & r
        if self.op == BinOp.OR:
            return l | r
        if self.op == BinOp.XOR:
            return l ^ r
        if self.op == BinOp.NOR:
            return ~(l | r)
        if self.op == BinOp.NAND:
            return ~(l & r)
        if self.op in (BinOp.SHL, BinOp.LSHR, BinOp.ASHR, BinOp.ROL, BinOp.ROR):
            r_fit = z3.ZeroExt(w - r.size(), r) if r.size() < w else z3.Extract(w - 1, 0, r)
            if self.op in (BinOp.SHL, BinOp.LSHR, BinOp.ASHR):
                shift_mask = 63 if w == 64 else 31
                r_eff = r_fit & z3.BitVecVal(shift_mask, w)
                if self.op == BinOp.SHL:
                    return l << r_eff
                if self.op == BinOp.LSHR:
                    return z3.LShR(l, r_eff)
                return l >> r_eff
            if self.op == BinOp.ROL:
                return z3.RotateLeft(l, z3.URem(r_fit, z3.BitVecVal(w, w)))
            return z3.RotateRight(l, z3.URem(r_fit, z3.BitVecVal(w, w)))
        if self.op == BinOp.EQ:
            return z3.If(l == r, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.NE:
            return z3.If(l != r, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.ULT:
            return z3.If(z3.ULT(l, r), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.ULE:
            return z3.If(z3.ULE(l, r), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.SLT:
            return z3.If(l < r, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.SLE:
            return z3.If(l <= r, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.CARRY_ADD:
            s = z3.ZeroExt(1, l) + z3.ZeroExt(1, r)
            return z3.Extract(w, w, s)
        if self.op == BinOp.BORROW_SUB:
            return z3.If(z3.ULT(l, r), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.OF_ADD:
            res = l + r
            sl = z3.Extract(w - 1, w - 1, l)
            sr = z3.Extract(w - 1, w - 1, r)
            sres = z3.Extract(w - 1, w - 1, res)
            return z3.If(z3.And(sl == sr, sres != sl), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op == BinOp.OF_SUB:
            res = l - r
            sl = z3.Extract(w - 1, w - 1, l)
            sr = z3.Extract(w - 1, w - 1, r)
            sres = z3.Extract(w - 1, w - 1, res)
            return z3.If(z3.And(sl != sr, sres != sl), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op in (
            BinOp.FADD32, BinOp.FSUB32, BinOp.FMUL32, BinOp.FDIV32,
            BinOp.FMIN32, BinOp.FMAX32, BinOp.FCMP32_EQ, BinOp.FCMP32_LT, BinOp.FCMP32_UNORD,
        ):
            fl, fr = z3.fpBVToFP(l, z3.Float32()), z3.fpBVToFP(r, z3.Float32())
            if self.op == BinOp.FADD32:
                return z3.fpToIEEEBV(z3.fpAdd(z3.RNE(), fl, fr))
            if self.op == BinOp.FSUB32:
                return z3.fpToIEEEBV(z3.fpSub(z3.RNE(), fl, fr))
            if self.op == BinOp.FMUL32:
                return z3.fpToIEEEBV(z3.fpMul(z3.RNE(), fl, fr))
            if self.op == BinOp.FDIV32:
                return z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), fl, fr))
            if self.op == BinOp.FMIN32:
                return z3.If(z3.fpLT(fl, fr), l, r)
            if self.op == BinOp.FMAX32:
                return z3.If(z3.fpGT(fl, fr), l, r)
            if self.op == BinOp.FCMP32_UNORD:
                return z3.If(z3.Or(z3.fpIsNaN(fl), z3.fpIsNaN(fr)), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            if self.op == BinOp.FCMP32_EQ:
                return z3.If(z3.fpEQ(fl, fr), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            if self.op == BinOp.FCMP32_LT:
                return z3.If(z3.fpLT(fl, fr), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if self.op in (
            BinOp.FADD64, BinOp.FSUB64, BinOp.FMUL64, BinOp.FDIV64,
            BinOp.FMIN64, BinOp.FMAX64, BinOp.FCMP64_EQ, BinOp.FCMP64_LT, BinOp.FCMP64_UNORD,
        ):
            fl, fr = z3.fpBVToFP(l, z3.Float64()), z3.fpBVToFP(r, z3.Float64())
            if self.op == BinOp.FADD64:
                return z3.fpToIEEEBV(z3.fpAdd(z3.RNE(), fl, fr))
            if self.op == BinOp.FSUB64:
                return z3.fpToIEEEBV(z3.fpSub(z3.RNE(), fl, fr))
            if self.op == BinOp.FMUL64:
                return z3.fpToIEEEBV(z3.fpMul(z3.RNE(), fl, fr))
            if self.op == BinOp.FDIV64:
                return z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), fl, fr))
            if self.op == BinOp.FMIN64:
                return z3.If(z3.fpLT(fl, fr), l, r)
            if self.op == BinOp.FMAX64:
                return z3.If(z3.fpGT(fl, fr), l, r)
            if self.op == BinOp.FCMP64_UNORD:
                return z3.If(z3.Or(z3.fpIsNaN(fl), z3.fpIsNaN(fr)), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            if self.op == BinOp.FCMP64_EQ:
                return z3.If(z3.fpEQ(fl, fr), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            if self.op == BinOp.FCMP64_LT:
                return z3.If(z3.fpLT(fl, fr), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        raise ValueError(f"Unsupported binary op {self.op}")

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return self.lhs.free_vars() | self.rhs.free_vars()

    def _cost_impl(self) -> int:
        weights = {
            BinOp.ADD: 2, BinOp.SUB: 2,
            BinOp.AND: 3, BinOp.OR: 3, BinOp.XOR: 3,
            BinOp.NOR: 5, BinOp.NAND: 5,
            BinOp.SHL: 4, BinOp.LSHR: 4, BinOp.ASHR: 4,
            BinOp.ROL: 3, BinOp.ROR: 3,
            BinOp.MUL: 6, BinOp.MUL_HI_U: 8, BinOp.MUL_HI_S: 8,
            BinOp.UDIV: 8, BinOp.SDIV: 8, BinOp.UREM: 8, BinOp.SREM: 8,
        }
        return weights.get(self.op, 3) + self.lhs.cost() + self.rhs.cost()

    def _node_count_impl(self) -> int:
        return 1 + self.lhs.node_count() + self.rhs.node_count()

    def to_c(self) -> str:
        l = self.lhs.to_c()
        r = self.rhs.to_c()
        sym_map = {
            BinOp.ADD: "+", BinOp.SUB: "-", BinOp.MUL: "*",
            BinOp.UDIV: "/", BinOp.SDIV: "/", BinOp.UREM: "%", BinOp.SREM: "%",
            BinOp.AND: "&", BinOp.OR: "|", BinOp.XOR: "^",
            BinOp.SHL: "<<", BinOp.LSHR: ">>", BinOp.ASHR: ">>",
            BinOp.EQ: "==", BinOp.NE: "!=",
            BinOp.ULT: "<", BinOp.ULE: "<=", BinOp.SLT: "<", BinOp.SLE: "<=",
        }
        if self.op in sym_map:
            return f"({l} {sym_map[self.op]} {r})"
        if self.op == BinOp.NOR:
            return f"(~({l} | {r}))"
        if self.op == BinOp.NAND:
            return f"(~({l} & {r}))"
        if self.op == BinOp.ROL:
            return f"rol{self.width}({l}, {r})"
        if self.op == BinOp.ROR:
            return f"ror{self.width}({l}, {r})"
        return f"{self.op.value}({l}, {r})"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        return Binary(
            self.op, self.lhs.substitute(mapping, _memo), self.rhs.substitute(mapping, _memo), self.width
        )


class Extract(Expr):
    src: Expr
    lsb: int
    width: int

    def __new__(cls, src: Expr, lsb: int, width: int) -> "Extract":
        return _intern_expr(cls, (src, lsb, width), {"src": src, "lsb": lsb, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Extract(src={self.src!r}, lsb={self.lsb!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.src, self.lsb, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        v = self.src.eval(env, _memo)
        if v is None:
            return None
        return (v >> self.lsb) & mask_bits(self.width)

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        return z3.Extract(self.lsb + self.width - 1, self.lsb, self.src.to_z3(z3_vars, _memo))

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return self.src.free_vars()

    def _cost_impl(self) -> int:
        return 2 + self.src.cost()

    def _node_count_impl(self) -> int:
        return 1 + self.src.node_count()

    def to_c(self) -> str:
        if self.lsb == 0:
            return f"((uint{self.width}_t){self.src.to_c()})"
        return f"((uint{self.width}_t)({self.src.to_c()} >> {self.lsb}))"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        return Extract(self.src.substitute(mapping, _memo), self.lsb, self.width)


class Concat(Expr):
    hi: Expr
    lo: Expr
    width: int

    def __new__(cls, hi: Expr, lo: Expr, width: int) -> "Concat":
        return _intern_expr(cls, (hi, lo, width), {"hi": hi, "lo": lo, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Concat(hi={self.hi!r}, lo={self.lo!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.hi, self.lo, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        hv = self.hi.eval(env, _memo)
        lv = self.lo.eval(env, _memo)
        if hv is None or lv is None:
            return None
        return ((hv & mask_bits(self.hi.width)) << self.lo.width) | (
            lv & mask_bits(self.lo.width)
        )

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        return z3.Concat(self.hi.to_z3(z3_vars, _memo), self.lo.to_z3(z3_vars, _memo))

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return self.hi.free_vars() | self.lo.free_vars()

    def _cost_impl(self) -> int:
        return 2 + self.hi.cost() + self.lo.cost()

    def _node_count_impl(self) -> int:
        return 1 + self.hi.node_count() + self.lo.node_count()

    def to_c(self) -> str:
        return f"concat({self.hi.to_c()}, {self.lo.to_c()})"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        return Concat(
            self.hi.substitute(mapping, _memo), self.lo.substitute(mapping, _memo), self.width
        )


class Ite(Expr):
    cond: Expr
    then_e: Expr
    else_e: Expr
    width: int

    def __new__(cls, cond: Expr, then_e: Expr, else_e: Expr, width: int) -> "Ite":
        return _intern_expr(cls, (cond, then_e, else_e, width), {"cond": cond, "then_e": then_e, "else_e": else_e, "width": width})  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Ite(cond={self.cond!r}, then_e={self.then_e!r}, else_e={self.else_e!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.cond, self.then_e, self.else_e, self.width)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        c = self.cond.eval(env, _memo)
        if c is None:
            return None
        return self.then_e.eval(env, _memo) if c != 0 else self.else_e.eval(env, _memo)

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        c = self.cond.to_z3(z3_vars, _memo)
        t = self.then_e.to_z3(z3_vars, _memo)
        e = self.else_e.to_z3(z3_vars, _memo)
        return z3.If(c != 0, t, e)

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        return self.cond.free_vars() | self.then_e.free_vars() | self.else_e.free_vars()

    def _cost_impl(self) -> int:
        return 3 + self.cond.cost() + self.then_e.cost() + self.else_e.cost()

    def _node_count_impl(self) -> int:
        return 1 + self.cond.node_count() + self.then_e.node_count() + self.else_e.node_count()

    def to_c(self) -> str:
        return f"({self.cond.to_c()} ? {self.then_e.to_c()} : {self.else_e.to_c()})"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        return Ite(
            self.cond.substitute(mapping, _memo),
            self.then_e.substitute(mapping, _memo),
            self.else_e.substitute(mapping, _memo),
            self.width,
        )


class Load(Expr):
    """Byte-addressed memory read modeled on Z3 Theory-of-Arrays `Select(Store*(MEM, ...), addr)`.

    `stores` is an immutable tuple of preceding non-stack `(store_addr, store_val, store_byte_size)`
    writes so overlapping reads/writes and algebraically equivalent addresses (`* 4` vs `<< 2`)
    prove cleanly under Z3 `QF_ABV` Theory-of-Arrays.
    """

    addr: Expr
    byte_size: int
    mem_id: int
    width: int
    stores: Tuple[Tuple[Expr, Expr, int], ...]

    def __new__(
        cls,
        addr: Expr,
        byte_size: int,
        mem_id: int,
        width: int,
        stores: Tuple[Tuple[Expr, Expr, int], ...] = (),
    ) -> "Load":
        return _intern_expr(
            cls,
            (addr, byte_size, mem_id, width, stores),
            {"addr": addr, "byte_size": byte_size, "mem_id": mem_id, "width": width, "stores": stores},
        )  # type: ignore[return-value]

    def __repr__(self) -> str:
        if self.stores:
            return f"Load(addr={self.addr!r}, byte_size={self.byte_size!r}, mem_id={self.mem_id!r}, width={self.width!r}, stores={len(self.stores)})"
        return f"Load(addr={self.addr!r}, byte_size={self.byte_size!r}, mem_id={self.mem_id!r}, width={self.width!r})"

    def _key(self) -> tuple:
        return (self.addr, self.byte_size, self.mem_id, self.width, self.stores)

    def _eval_impl(self, env: Mapping[str, int], _memo: Dict[Expr, Optional[int]]) -> Optional[int]:
        key = f"mem{self.mem_id}_{self.byte_size}@{self.addr.to_c()}"
        if key in env:
            return env[key] & mask_bits(self.width)
        return None

    def _to_z3_impl(self, z3_vars: Dict[str, z3.BitVecRef], _memo: Dict[Expr, z3.BitVecRef]) -> z3.BitVecRef:
        mem_name = f"MEM_BYTE_{self.mem_id}_{self.addr.width}"
        if mem_name not in z3_vars:
            z3_vars[mem_name] = z3.Array(
                mem_name, z3.BitVecSort(self.addr.width), z3.BitVecSort(8)
            )
        arr = z3_vars[mem_name]
        for sa, sv, ssz in self.stores:
            sa_z = sa.to_z3(z3_vars, _memo)
            sv_z = sv.to_z3(z3_vars, _memo)
            for b in range(ssz):
                byte_v = z3.Extract(b * 8 + 7, b * 8, sv_z)
                arr = z3.Store(arr, sa_z + z3.BitVecVal(b, self.addr.width), byte_v)
        addr_z = self.addr.to_z3(z3_vars, _memo)
        if self.byte_size == 1:
            return z3.Select(arr, addr_z)
        chunks = [
            z3.Select(arr, addr_z + z3.BitVecVal(b, self.addr.width))
            for b in reversed(range(self.byte_size))
        ]
        return z3.Concat(*chunks)

    def _free_vars_impl(self) -> set[tuple[str, int]]:
        out = set(self.addr.free_vars())
        for sa, sv, _ in self.stores:
            out |= sa.free_vars()
            out |= sv.free_vars()
        return out

    def _cost_impl(self) -> int:
        return 4 + self.addr.cost()

    def _node_count_impl(self) -> int:
        return 1 + self.addr.node_count()

    def to_c(self) -> str:
        return f"*(uint{self.width}_t *)({self.addr.to_c()})"

    def _substitute_impl(self, mapping: Mapping[str, Expr], _memo: Dict[Expr, Expr]) -> Expr:
        new_stores = tuple(
            (sa.substitute(mapping, _memo), sv.substitute(mapping, _memo), ssz)
            for sa, sv, ssz in self.stores
        )
        return Load(self.addr.substitute(mapping, _memo), self.byte_size, self.mem_id, self.width, new_stores)
