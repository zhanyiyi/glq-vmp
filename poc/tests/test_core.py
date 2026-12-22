"""Unit tests for GLQ-modeled core primitives: EpistemicTier, Expr IR, SiMBA, AEGraph, Z3 ProofGate, and x64 Lifter."""

from __future__ import annotations

import sys
from pathlib import Path
from keystone import Ks, KS_ARCH_X86, KS_MODE_64
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glq_vmp.epistemic import EpistemicTier, FrontierReason, ProofVerdict, TierRank
from glq_vmp.expr_ir import BinOp, Const, Expr, UnOp
from glq_vmp.simplify import (
    aegraph_simplify,
    check_opaque_predicate_z3,
    simba_solve_linear_mba,
    simplify_verified,
    verify_equivalence_z3,
)
from glq_vmp.x64_lifter import SymbolicState, lift_straight_block, simplify_state_outputs


def assemble_x64(asm_text: str, base_va: int = 0x140001000) -> bytes:
    ks = Ks(KS_ARCH_X86, KS_MODE_64)
    encoding, _ = ks.asm(asm_text, base_va)
    return bytes(encoding)


def make_buf_reader(buf: bytes, base_va: int):
    def reader(va: int, sz: int):
        off = va - base_va
        if off < 0 or off >= len(buf):
            return None
        return buf[off : off + sz]
    return reader


def test_epistemic_lattice_never_elevates_heuristic():
    proved = EpistemicTier.proved("mba", "z3-qfbv", "x + y")
    cand = EpistemicTier.candidate(860, "heuristic handler")
    front = EpistemicTier.frontier(FrontierReason.OPAQUE_HANDLER, "unknown op")
    assert EpistemicTier.weakest_all([proved, cand]).rank == TierRank.CANDIDATE
    assert EpistemicTier.weakest_all([proved, cand, front]).rank == TierRank.OPEN_FRONTIER
    assert EpistemicTier.weakest_all([proved]).is_proved


def test_simba_collapses_linear_mba_add_xor_and_vmp_nor_xor():
    x = Expr.var("x", 32)
    y = Expr.var("y", 32)

    # Classic MBA addition: (x ^ y) + 2*(x & y) == x + y
    mba_add = Expr.binary(
        BinOp.ADD,
        Expr.binary(BinOp.XOR, x, y, 32),
        Expr.binary(BinOp.MUL, Expr.const(2, 32), Expr.binary(BinOp.AND, x, y, 32), 32),
        32,
    )
    res_add = simplify_verified(mba_add, verify=True, tag="mba_add")
    assert res_add.epistemic.is_proved
    assert res_add.simplified == Expr.binary(BinOp.ADD, x, y, 32)

    # VMP-style NOR encoding of XOR:
    # ~(~(x | y) | ~(~x | ~y))  -> actually:
    # VMP constructs AND via NOR(~x, ~y), OR via ~NOR(x, y), XOR via NOR(NOR(x,y), x&y)
    # Specifically: NOR(NOR(x, y), NOR(NOR(x, x), NOR(y, y))) == x ^ y!
    not_x = Expr.binary(BinOp.NOR, x, x, 32)
    not_y = Expr.binary(BinOp.NOR, y, y, 32)
    x_and_y = Expr.binary(BinOp.NOR, not_x, not_y, 32)
    x_nor_y = Expr.binary(BinOp.NOR, x, y, 32)
    vmp_xor = Expr.binary(BinOp.NOR, x_nor_y, x_and_y, 32)
    res_xor = simplify_verified(vmp_xor, verify=True, tag="vmp_nor_xor")
    assert res_xor.epistemic.is_proved
    assert res_xor.simplified == Expr.binary(BinOp.XOR, x, y, 32)

    # VMP-style NAND encoding of OR: NAND(NAND(x, x), NAND(y, y)) == x | y
    vmp_or = Expr.binary(
        BinOp.NAND,
        Expr.binary(BinOp.NAND, x, x, 32),
        Expr.binary(BinOp.NAND, y, y, 32),
        32,
    )
    res_or = simplify_verified(vmp_or, verify=True, tag="vmp_nand_or")
    assert res_or.epistemic.is_proved
    assert res_or.simplified == Expr.binary(BinOp.OR, x, y, 32)


def test_simba_does_not_unsoundly_simplify_nonlinear_shift():
    x = Expr.var("x", 32)
    y = Expr.var("y", 32)
    nonlin = Expr.binary(BinOp.ADD, Expr.binary(BinOp.SHL, x, Expr.const(3, 32), 32), y, 32)
    assert simba_solve_linear_mba(nonlin) is None


def test_x64_lifter_opaque_predicate_and_mutated_mba_function():
    # Assemble a realistic VMP-mutated function:
    # Computes (ecx + edx) via MBA + junk stack push/pop + opaque predicate (x*(x+1)&1 == 0)!
    base = 0x140001000
    asm = """
        push rbx
        push r12
        mov ebx, ecx
        lea eax, [rbx + 1]
        imul eax, ebx
        test al, 1
        jnz dead_trap
        mov r12d, ecx
        xor r12d, edx
        mov eax, ecx
        and eax, edx
        add eax, eax
        add eax, r12d
        pop r12
        pop rbx
        ret
    dead_trap:
        mov eax, 0xdeadbeef
        pop r12
        pop rbx
        ret
    """
    code = assemble_x64(asm, base)
    blk = lift_straight_block(make_buf_reader(code, base), base)
    assert blk.terminator == "ret"
    assert blk.state.opaque_folds == 1
    assert blk.epistemic.is_proved

    # Simplify EAX (low 32 bits of RAX) and prove equivalence against (uint32_t)rcx + (uint32_t)rdx!
    eax = Expr.unary(UnOp.TRUNC, blk.state.regs["rax"], 32)
    res = simplify_verified(eax, verify=True, tag="mutated_add")
    assert res.epistemic.is_proved

    expected = Expr.binary(
        BinOp.ADD,
        Expr.unary(UnOp.TRUNC, Expr.var("rcx", 64), 32),
        Expr.unary(UnOp.TRUNC, Expr.var("rdx", 64), 32),
        32,
    )
    eq = verify_equivalence_z3(res.simplified, expected)
    assert eq.verdict == ProofVerdict.PROVED_MODEL
    # Also verify callee-saved registers restored & post-RET RSP == rsp + 8!
    assert verify_equivalence_z3(blk.state.regs["rbx"], Expr.var("rbx", 64)).verdict == ProofVerdict.PROVED_MODEL
    assert verify_equivalence_z3(blk.state.regs["r12"], Expr.var("r12", 64)).verdict == ProofVerdict.PROVED_MODEL
    assert (
        verify_equivalence_z3(
            blk.state.regs["rsp"], Expr.binary(BinOp.ADD, Expr.var("rsp", 64), Expr.const(8, 64), 64)
        ).verdict
        == ProofVerdict.PROVED_MODEL
    )


def test_virtual_stack_ssa_lowers_vmp_nor_sequence_to_xor():
    from glq_vmp.vmp_devirt import VirtualStackSsa

    a = Expr.var("arg0", 32)
    b = Expr.var("arg1", 32)
    vm = VirtualStackSsa({"arg0": Expr.unary(UnOp.ZEXT, a, 64), "arg1": Expr.unary(UnOp.ZEXT, b, 64)})

    # Simulate VMP bytecode lowering `a ^ b` using ONLY VNOR + stack/vreg ops:
    # ~a = NOR(a, a); ~b = NOR(b, b); t1 = NOR(~a, ~b) [= a & b]; t2 = NOR(a, b); res = NOR(t1, t2) [= a ^ b]
    vm.push(a, 4)
    vm.push(a, 4)
    vm.apply_binary_with_flags(BinOp.NOR, 4)
    _flags = vm.pop(8)
    vm.write_vreg(0x10, vm.pop(4), 4)  # vreg[0x10] = ~a

    vm.push(b, 4)
    vm.push(b, 4)
    vm.apply_binary_with_flags(BinOp.NOR, 4)
    _flags = vm.pop(8)
    vm.write_vreg(0x14, vm.pop(4), 4)  # vreg[0x14] = ~b

    vm.push(vm.read_vreg(0x10, 4), 4)
    vm.push(vm.read_vreg(0x14, 4), 4)
    vm.apply_binary_with_flags(BinOp.NOR, 4)
    _flags = vm.pop(8)
    vm.write_vreg(0x18, vm.pop(4), 4)  # vreg[0x18] = a & b

    vm.push(a, 4)
    vm.push(b, 4)
    vm.apply_binary_with_flags(BinOp.NOR, 4)
    _flags = vm.pop(8)
    vm.push(vm.read_vreg(0x18, 4), 4)
    vm.apply_binary_with_flags(BinOp.NOR, 4)
    _flags = vm.pop(8)
    raw_res = vm.pop(4)

    simp = simplify_verified(raw_res, verify=True, tag="vstack_nor_xor")
    assert simp.epistemic.is_proved
    assert simp.simplified in (Expr.binary(BinOp.XOR, a, b, 32), Expr.binary(BinOp.XOR, b, a, 32))


def test_x64_lifter_push_ret_obfuscated_jump():
    base = 0x140002000
    # Push target address onto stack and ret into second block
    asm = """
        mov eax, ecx
        lea r10, [rip + target]
        push r10
        ret
        ud2
    target:
        xor eax, 0x55
        ret
    """
    code = assemble_x64(asm, base)
    blk = lift_straight_block(make_buf_reader(code, base), base)
    assert blk.terminator == "ret"
    eax = Expr.unary(UnOp.TRUNC, blk.state.regs["rax"], 32)
    expected = Expr.binary(
        BinOp.XOR,
        Expr.unary(UnOp.TRUNC, Expr.var("rcx", 64), 32),
        Expr.const(0x55, 32),
        32,
    )
    assert verify_equivalence_z3(eax, expected).verdict == ProofVerdict.PROVED_MODEL


def test_z3_theory_of_arrays_proves_equivalent_load_addresses():
    """Byte-addressed Z3 QF_ABV memory proves `*(u32*)(base + (x&15)*4) == *(u32*)(base + ((x&15)<<2))`."""
    rcx = Expr.var("rcx", 64)
    idx = Expr.unary(UnOp.ZEXT, Expr.binary(BinOp.AND, Expr.unary(UnOp.TRUNC, rcx, 32), Expr.const(0xF, 32), 32), 64)
    base = Expr.const(0x140002140, 64)
    addr_mul = Expr.binary(BinOp.ADD, base, Expr.binary(BinOp.MUL, idx, Expr.const(4, 64), 64), 64)
    addr_shl = Expr.binary(BinOp.ADD, base, Expr.binary(BinOp.SHL, idx, Expr.const(2, 64), 64), 64)
    ld_orig = Expr.load(addr_mul, 4, mem_id=0)
    ld_vmp = Expr.load(addr_shl, 4, mem_id=0)
    assert verify_equivalence_z3(ld_orig, ld_vmp, tag="qfabv_table_lookup").verdict == ProofVerdict.PROVED_MODEL


def test_sse2_xmm_lifter_dot_product_and_sqrt():
    """Lifter models 128-bit XMM registers, packed mulps/addps/shufps/movhlps, and scalar sqrtsd."""
    import struct
    from glq_vmp.vmp_threaded_devirt import _eval_expr_with_pe

    base = 0x140003000
    asm = """
        movups xmm0, [rdx]
        movups xmm1, [rcx]
        mulps xmm1, xmm0
        movaps xmm0, xmm1
        movhlps xmm0, xmm1
        addps xmm0, xmm1
        movaps xmm1, xmm0
        shufps xmm1, xmm1, 1
        addss xmm0, xmm1
        ret
    """
    code = assemble_x64(asm, base)
    blk = lift_straight_block(make_buf_reader(code, base), base)
    assert blk.terminator == "ret"
    assert not blk.state.unmodeled
    a_buf = struct.pack("<4f", 1.5, -2.0, 3.25, 4.0)
    b_buf = struct.pack("<4f", 2.0, 5.0, -4.0, 0.5)
    got_bits = _eval_expr_with_pe(
        Expr.unary(UnOp.TRUNC, blk.state.regs["xmm0"], 32),
        {"rcx": 0x10000, "rdx": 0x20000},
        pe=None,
        mem_bufs={0x10000: a_buf, 0x20000: b_buf},
    )
    assert got_bits is not None
    got_f = struct.unpack("<f", struct.pack("<I", got_bits))[0]
    assert abs(got_f - (1.5 * 2.0 + (-2.0) * 5.0 + 3.25 * (-4.0) + 4.0 * 0.5)) < 1e-6

    # Scalar double sqrt
    code2 = assemble_x64("movq xmm1, xmm0; sqrtsd xmm0, xmm1; ret", base + 0x100)
    blk2 = lift_straight_block(make_buf_reader(code2, base + 0x100), base + 0x100)
    assert blk2.terminator == "ret"
    val9 = struct.unpack("<Q", struct.pack("<d", 9.0))[0]
    res_bits = Expr.unary(UnOp.TRUNC, blk2.state.regs["xmm0"], 64).eval({"xmm0": val9})
    assert res_bits == struct.unpack("<Q", struct.pack("<d", 3.0))[0]


def test_ret_imm16_and_dag_ssa_emission():
    """Verify commercial VMP `ret imm16` stack-chaff adjustment and O(|V|) DAG SSA C emission."""
    base = 0x140004000
    asm = "mov eax, ecx; add eax, 7; ret 0x10"
    code = assemble_x64(asm, base)
    st0 = SymbolicState.fresh({"rsp": Expr.const(0x7FFF_F000_0000, 64)})
    st0.store_mem(Expr.const(0x7FFF_F000_0000, 64), Expr.const(0x7FFF_F100_0000, 64), 8, 0, is_init=True)
    blk = lift_straight_block(make_buf_reader(code, base), base, init_state=st0, follow_direct_jumps=False)
    assert blk.terminator == "jump" and blk.next_ip == 0x7FFF_F100_0000
    # rsp += 8 (ret addr) + 0x10 (imm16) = +0x18
    assert blk.state.regs["rsp"] == Expr.const(0x7FFF_F000_0018, 64)

    # 8-round xorshift DAG: tree size > 2^24, DAG size ~60; to_c_ssa & to_c_bounded stay O(|V|)!
    x: Expr = Expr.unary(UnOp.TRUNC, Expr.var("rcx", 64), 32)
    b: Expr = Expr.unary(UnOp.TRUNC, Expr.var("rdx", 64), 32)
    for _ in range(8):
        x = Expr.binary(BinOp.XOR, x, Expr.binary(BinOp.SHL, x, Expr.const(13, 32), 32), 32)
        x = Expr.binary(BinOp.XOR, x, Expr.binary(BinOp.LSHR, x, Expr.const(17, 32), 32), 32)
        x = Expr.binary(BinOp.XOR, x, Expr.binary(BinOp.SHL, x, Expr.const(5, 32), 32), 32)
        x = Expr.binary(BinOp.ADD, x, b, 32)
    assert x.dag_size() < 120
    decls, final_c = x.to_c_ssa("xs")
    assert 16 <= len(decls) <= 64
    assert len(final_c) < 120
    assert len(x.to_c_bounded(180)) <= 180


def test_cegis_predicate_synthesis_circle_range_and_rel2():
    """Verify GLQ CircleRange 1-var and 2-var relational predicate synthesis via Z3 UNSAT."""
    from glq_vmp.vmp_threaded_devirt import synthesize_predicate_z3

    rcx = Expr.var("rcx", 64)
    rdx = Expr.var("rdx", 64)
    x32 = Expr.unary(UnOp.TRUNC, rcx, 32)
    y32 = Expr.unary(UnOp.TRUNC, rdx, 32)
    # Obfuscated `(x ^ 0x5A5A5A5A) == 0x1234ABCD` -> synthesizes `((uint32_t)rcx) == 0x486ef197`
    obf = Expr.binary(BinOp.EQ, Expr.binary(BinOp.XOR, x32, Expr.const(0x5A5A5A5A, 32), 32), Expr.const(0x1234ABCD, 32), 1)
    syn = synthesize_predicate_z3(obf)
    assert syn is not None and syn[1].is_proved
    assert syn[0] == Expr.binary(BinOp.EQ, x32, Expr.const(0x5A5A5A5A ^ 0x1234ABCD, 32), 1)

    # 2-var relational: `~(x >=_u y)` -> `x <_u y`
    obf2 = Expr.unary(UnOp.BOOL_NOT, Expr.binary(BinOp.ULE, y32, x32, 1), 1)
    syn2 = synthesize_predicate_z3(obf2)
    assert syn2 is not None and syn2[1].is_proved
    assert verify_equivalence_z3(obf2, syn2[0]).verdict == ProofVerdict.PROVED_MODEL


def test_cyclic_loop_node_eval_and_dead_phi_pruning():
    """Verify DecisionNode(kind='loop') execution and GLQ backward liveness dead-phi pruning."""
    from glq_vmp.vmp_threaded_devirt import DecisionNode, _eval_node, _prune_dead_phis

    phi_n = Expr.var("phi_n", 32)
    phi_cnt = Expr.var("phi_cnt", 32)
    phi_dead = Expr.var("phi_dead", 32)
    next_n = Expr.binary(BinOp.AND, phi_n, Expr.binary(BinOp.SUB, phi_n, Expr.const(1, 32), 32), 32)
    next_cnt = Expr.binary(BinOp.ADD, phi_cnt, Expr.const(1, 32), 32)
    cont = DecisionNode(
        kind="loop_continue",
        loop_updates=[
            ("phi_n", 32, next_n),
            ("phi_cnt", 32, next_cnt),
            ("phi_dead", 32, Expr.binary(BinOp.XOR, phi_dead, Expr.const(0x55, 32), 32)),
        ],
    )
    ret_nd = DecisionNode(kind="return", ret_expr=Expr.unary(UnOp.ZEXT, next_cnt, 64))
    body = DecisionNode(
        kind="branch",
        cond=Expr.binary(BinOp.NE, next_n, Expr.const(0, 32), 1),
        true_child=cont,
        false_child=ret_nd,
    )
    inits = [
        ("phi_n", 32, Expr.unary(UnOp.TRUNC, Expr.var("rcx", 64), 32)),
        ("phi_cnt", 32, Expr.const(0, 32)),
        ("phi_dead", 32, Expr.const(0x1234, 32)),
    ]
    live_inits = _prune_dead_phis(inits, body)
    assert [p for p, _, _ in live_inits] == ["phi_n", "phi_cnt"]
    assert [p for p, _, _ in cont.loop_updates] == ["phi_n", "phi_cnt"]
    loop_nd = DecisionNode(kind="loop", loop_inits=live_inits, loop_body=body)
    assert _eval_node(loop_nd, {"rcx": 0b10110111}, pe=None, ret_width=32) == 6
    assert _eval_node(loop_nd, {"rcx": 0xFFFFFFFF}, pe=None, ret_width=32) == 32


def test_handler_summary_cache_pure_register_handler():
    """Verify Parameterized HandlerSummaryCache compiles & instantiates a pure register handler."""
    from iced_x86 import Decoder
    from glq_vmp.vmp_loop_cache import HandlerSummaryCache

    base = 0x140010000
    code = assemble_x64("add eax, ecx; xor eax, 0x1234; jmp rdx", base)
    rdr = make_buf_reader(code, base)

    def dec_fn(va: int):
        b = rdr(va, 16)
        return Decoder(64, b, ip=va).decode() if b else None

    cache = HandlerSummaryCache(hot_threshold=1)
    summ = cache.note_entry(base, dec_fn, rdr)
    assert summ is not None and summ.insn_count == 3
    st = SymbolicState.fresh({"rax": Expr.const(10, 64), "rcx": Expr.const(5, 64), "rdx": Expr.const(0x140020000, 64)})
    nxt = cache.try_apply(summ, st, rdr, lambda va: va == 0x140020000)
    assert nxt == 0x140020000
    assert st.regs["rax"] == Expr.const((15 ^ 0x1234), 64)
    assert cache.apply_hits == 1


def test_merkle_weakest_all_order_sensitive_and_fail_closed():
    """Verify EpistemicTier.weakest_all computes an order-sensitive Merkle digest across proofs."""
    p1 = EpistemicTier.proved("pred_a", "z3-qfbv", "rcx <= 9")
    p2 = EpistemicTier.proved("arm_t", "z3-qfbv", "return 1")
    p3 = EpistemicTier.proved("arm_f", "z3-qfbv", "return 2")
    # Single-element list preserves exact leaf digest (zero single-path regression)
    assert EpistemicTier.weakest_all([p1]) == p1
    m_12 = EpistemicTier.weakest_all([p1, p2])
    m_13 = EpistemicTier.weakest_all([p1, p3])
    m_21 = EpistemicTier.weakest_all([p2, p1])
    assert m_12.is_proved and m_13.is_proved
    assert m_12.cert_digest != p1.cert_digest
    assert m_12.cert_digest != m_13.cert_digest  # same root guard, different bodies -> distinct Merkle hash!
    assert m_12.cert_digest != m_21.cert_digest  # order-sensitive
    # Weakest-link honesty invariant still holds
    cond = EpistemicTier.conditional("native_call", "WriteFile")
    assert EpistemicTier.weakest_all([p1, cond, p2]).rank == TierRank.CONDITIONAL


def test_handler_summary_cache_ordered_writes_and_raw_alias_fallback():
    """Verify ordered write-log replay AND fail-closed fallback on live read-after-write alias."""
    from iced_x86 import Decoder
    from glq_vmp.vmp_loop_cache import HandlerSummaryCache

    base = 0x140020000
    # Write to [rsp + rsi], then pop rbx from [rsp]: aliases iff rsi == 0!
    asm = "mov [rsp + rsi], rax; pop rbx; jmp rdx"
    code = assemble_x64(asm, base)
    rdr = make_buf_reader(code, base)

    def dec_fn(va: int):
        b = rdr(va, 16)
        return Decoder(64, b, ip=va).decode() if b else None

    cache = HandlerSummaryCache(hot_threshold=1)
    summ = cache.note_entry(base, dec_fn, rdr)
    assert summ is not None and len(summ.load_watermarks) >= 1

    # Case 1: Disjoint at runtime (rsi = 0x20 -> [rsp+0x20] disjoint from [rsp]) -> cache HIT!
    st_ok = SymbolicState.fresh({
        "rsp": Expr.const(0x7FFF_F000_0000, 64),
        "rsi": Expr.const(0x20, 64),
        "rax": Expr.const(0x11223344, 64),
        "rdx": Expr.const(0x140030000, 64),
    })
    st_ok.store_mem(Expr.const(0x7FFF_F000_0000, 64), Expr.const(0xAABBCCDD, 64), 8, 0, is_init=True)
    nxt_ok = cache.try_apply(summ, st_ok, rdr, lambda va: va == 0x140030000)
    assert nxt_ok == 0x140030000
    assert st_ok.regs["rbx"] == Expr.const(0xAABBCCDD, 64)
    assert st_ok.load_mem(Expr.const(0x7FFF_F000_0020, 64), 8) == Expr.const(0x11223344, 64)

    # Case 2: Aliased at runtime (rsi = 0 -> [rsp+0] aliases pop rbx at [rsp]!) -> MUST fail-closed (None)!
    st_alias = SymbolicState.fresh({
        "rsp": Expr.const(0x7FFF_F000_0000, 64),
        "rsi": Expr.const(0, 64),
        "rax": Expr.const(0x11223344, 64),
        "rdx": Expr.const(0x140030000, 64),
    })
    st_alias.store_mem(Expr.const(0x7FFF_F000_0000, 64), Expr.const(0xAABBCCDD, 64), 8, 0, is_init=True)
    nxt_alias = cache.try_apply(summ, st_alias, rdr, lambda va: va == 0x140030000)
    assert nxt_alias is None and cache.apply_fallbacks >= 1


def test_self_recursive_call_node_and_nested_loop_eval():
    """Verify concrete evaluation of self-recursive factorial AST AND depth-2 nested LoopNode."""
    import math
    from glq_vmp.vmp_threaded_devirt import DecisionNode, NativeCallEvent, _eval_node

    # 1. Self-recursive factorial AST
    rcx = Expr.var("rcx", 64)
    rcx32 = Expr.unary(UnOp.TRUNC, rcx, 32)
    rec_ev = NativeCallEvent(
        target_va=0x140001000,
        call_name="factorial",
        args={"rcx": Expr.unary(UnOp.ZEXT, Expr.binary(BinOp.SUB, rcx32, Expr.const(1, 32), 32), 64)},
        ret_var="rec1_factorial",
        is_virtualized_callee=True,
        is_recursive=True,
    )
    fac_ast = DecisionNode(
        kind="branch",
        cond=Expr.binary(BinOp.ULE, rcx32, Expr.const(1, 32), 1),
        true_child=DecisionNode(kind="return", ret_expr=Expr.const(1, 64)),
        false_child=DecisionNode(
            kind="return",
            calls=[rec_ev],
            ret_expr=Expr.binary(BinOp.MUL, Expr.unary(UnOp.ZEXT, rcx32, 64), Expr.var("rec1_factorial", 64), 64),
        ),
    )
    for n in range(0, 13):
        assert _eval_node(fac_ast, {"rcx": n}, pe=None, ret_width=32) == (math.factorial(n) & 0xFFFFFFFF)

    # 2. Nested depth-2 LoopNode: sum_{i=0..rcx-1} sum_{j=0..rdx-1} 1 == rcx * rdx
    outer_edge = (0x1000, 0x1010, 0)
    inner_edge = (0x2000, 0x2010, 0)
    phi_i = Expr.var("phi_i", 64)
    phi_j = Expr.var("phi_j", 64)
    phi_acc = Expr.var("phi_acc", 64)
    inner_loop = DecisionNode(
        kind="loop",
        loop_edge_key=inner_edge,
        loop_inits=[("phi_j", 64, Expr.const(0, 64)), ("phi_acc", 64, phi_acc)],
        loop_body=DecisionNode(
            kind="branch",
            cond=Expr.binary(BinOp.ULT, phi_j, Expr.var("rdx", 64), 1),
            true_child=DecisionNode(
                kind="loop_continue",
                loop_edge_key=inner_edge,
                loop_updates=[
                    ("phi_j", 64, Expr.binary(BinOp.ADD, phi_j, Expr.const(1, 64), 64)),
                    ("phi_acc", 64, Expr.binary(BinOp.ADD, phi_acc, Expr.const(1, 64), 64)),
                ],
            ),
            # Inner loop exits -> triggers OUTER loop continue!
            false_child=DecisionNode(
                kind="loop_continue",
                loop_edge_key=outer_edge,
                loop_updates=[
                    ("phi_i", 64, Expr.binary(BinOp.ADD, phi_i, Expr.const(1, 64), 64)),
                    ("phi_acc", 64, phi_acc),
                ],
            ),
        ),
    )
    outer_loop = DecisionNode(
        kind="loop",
        loop_edge_key=outer_edge,
        loop_inits=[("phi_i", 64, Expr.const(0, 64)), ("phi_acc", 64, Expr.const(0, 64))],
        loop_body=DecisionNode(
            kind="branch",
            cond=Expr.binary(BinOp.ULT, phi_i, rcx, 1),
            true_child=inner_loop,
            false_child=DecisionNode(kind="return", ret_expr=phi_acc),
        ),
    )
    for a, b in ((0, 5), (3, 0), (4, 7), (9, 11)):
        assert _eval_node(outer_loop, {"rcx": a, "rdx": b}, pe=None, ret_width=64) == a * b
