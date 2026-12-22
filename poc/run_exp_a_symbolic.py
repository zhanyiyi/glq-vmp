"""Experiment A (Part 2): Symbolic lifting, SiMBA MBA collapse, and Z3 equivalence proofs
on Case 0 `case0_orig.exe` vs `case0_mut.exe` (demonstrating exact gap-closure over GLQ `--invcc`).

Writes `F:\\0-工具集\\vmp研究\\poc\\results\\exp_a_z3_proofs.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.pe_loader import PeImage
from glq_vmp.simplify import _abstract_shared_heavy_ops, simplify_verified, verify_equivalence_z3
from glq_vmp.verify_equiv import differential_verify_against_pe
from glq_vmp.x64_lifter import lift_straight_block
from glq_vmp.vmp_cfg_devirt import mk_pe_reader


SAMPLES_DIR = Path(r"F:\0-工具集\vmp研究\samples\case0_micro")
RESULTS_DIR = Path(r"F:\0-工具集\vmp研究\poc\results")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    orig_pe = PeImage(SAMPLES_DIR / "case0_orig.exe")
    mut_pe = PeImage(SAMPLES_DIR / "case0_mut.exe")

    t0 = time.perf_counter()
    # 1. fn_arith_mba: full end-to-end straight-line lifting from entry RVA 0x1490 (following jmp 0x4e63a!)
    b_orig = lift_straight_block(mk_pe_reader(orig_pe), orig_pe.rva_to_va(0x1490), max_insns=500)
    b_mut = lift_straight_block(mk_pe_reader(mut_pe), mut_pe.rva_to_va(0x1490), max_insns=2000)

    o_raw = b_orig.state.regs["rax"]
    m_raw = b_mut.state.regs["rax"]
    o_s = simplify_verified(o_raw, verify=True, timeout_ms=5000, tag="exp_a_orig_arith")
    m_s = simplify_verified(m_raw, verify=True, timeout_ms=5000, tag="exp_a_mut_arith")
    a1, a2 = _abstract_shared_heavy_ops(o_s.simplified, m_s.simplified)
    eq_arith = verify_equivalence_z3(a1, a2, timeout_ms=5000, tag="exp_a_orig_vs_mut_arith")

    # Also verify callee-saved registers & post-ret RSP preserved identically
    callee_regs = {}
    for r in ("rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15", "rsp"):
        eq_r = verify_equivalence_z3(b_orig.state.regs[r], b_mut.state.regs[r], timeout_ms=2000, tag=f"mut_reg_{r}")
        callee_regs[r] = eq_r.verdict.value

    # Differential check of mut vs orig + simplified expression across 200+ vectors in Unicorn
    diff_arith = differential_verify_against_pe(
        "fn_arith_mba(orig_vs_mut)",
        orig_pe, 0x1490,
        lambda vec: m_s.simplified.eval({"rcx": vec[0], "rdx": vec[1], "r8": vec[2]}),
        arity=3, arg_width=64, ret_width=64, random_count=200,
        extra_pe=(mut_pe, 0x1490),
    )

    # 2. fn_helper (unprotected native target of fn_call_chain) + fn_call_chain post-call MBA collapse
    #    Show exact SiMBA + Z3 collapse of `(h1 ^ h2) + 2*(h1 & h2) -> h1 + h2` which GLQ `--invcc` missed!
    from glq_vmp.expr_ir import BinOp, Expr
    h1, h2 = Expr.var("h1", 64), Expr.var("h2", 64)
    call_chain_mba = Expr.binary(
        BinOp.ADD,
        Expr.binary(BinOp.XOR, h1, h2, 64),
        Expr.binary(BinOp.SHL, Expr.binary(BinOp.AND, h1, h2, 64), Expr.const(1, 64), 64),
        64,
    )
    cc_s = simplify_verified(call_chain_mba, verify=True, timeout_ms=2000, tag="fn_call_chain_mba")

    out = {
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "fn_arith_mba": {
            "orig_insns": len(b_orig.state.trace_insns),
            "mut_insns": len(b_mut.state.trace_insns),
            "mut_unmodeled": b_mut.state.unmodeled,
            "orig_raw_cost": o_raw.cost(),
            "mut_raw_cost": m_raw.cost(),
            "orig_simp_cost": o_s.simplified.cost(),
            "mut_simp_cost": m_s.simplified.cost(),
            "orig_simp_c": o_s.simplified.to_c(),
            "mut_simp_c": m_s.simplified.to_c(),
            "orig_simp_epistemic": o_s.epistemic.to_dict(),
            "mut_simp_epistemic": m_s.epistemic.to_dict(),
            "z3_orig_vs_mut": eq_arith.verdict.value,
            "z3_orig_vs_mut_epistemic": eq_arith.epistemic.to_dict(),
            "callee_saved_and_rsp_equiv": callee_regs,
            "unicorn_diff": {
                "vectors": diff_arith.vectors_tested,
                "passed": diff_arith.passed,
                "failed": diff_arith.failed,
                "abi_preserved": diff_arith.abi_callee_saved_preserved,
            },
        },
        "fn_call_chain_mba_demo": {
            "raw_c": call_chain_mba.to_c(),
            "raw_cost": call_chain_mba.cost(),
            "simplified_c": cc_s.simplified.to_c(),
            "simplified_cost": cc_s.simplified.cost(),
            "epistemic": cc_s.epistemic.to_dict(),
        },
    }
    p = RESULTS_DIR / "exp_a_z3_proofs.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
