"""Experiment B Runner: Full GLQ-Modeled VMP 3.12 Devirtualizer + Dual Equivalence Verification.

Runs zero-hardcoding devirtualization directly on Case 0 PE binaries:
  1. case0_virt.exe::fn_arith_mba   (0x1490) -> Z3 Universal Proof + 256 Unicorn vectors
  2. case0_virt.exe::fn_branch_loop (0x1520) -> Complete Multi-Block Loop Virtual CFG + 128 Unicorn vectors
  3. case0_ultra.exe::fn_arith_mba  (0x1490) -> Ultra (4 vBBs) -> Z3 Universal Proof + 256 Unicorn vectors
  4. case0_virt.exe::fn_call_chain  (0x1800) -> VM -> Native fn_helper@0x17c0 bridge detection
  5. case0_virt.exe::fn_switch      (0x15c0) -> Virtual indirect jump-table frontier analysis
  6. case0_virt_packed.exe::fn_arith_mba     -> Honest Packed OpenFrontier detection

Saves full structured JSON report to `F:\\0-工具集\\vmp研究\\poc\\results\\exp_b_devirt.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.epistemic import ProofVerdict
from glq_vmp.pe_loader import PeImage
from glq_vmp.simplify import (
    simplify_verified,
    verify_equivalence_congruence_z3,
)
from glq_vmp.verify_equiv import UnicornPeRunner, differential_verify_against_pe
from glq_vmp.vmp_cfg_devirt import devirtualize_function, mk_pe_reader
from glq_vmp.x64_lifter import lift_straight_block


SAMPLES_DIR = Path(r"F:\0-工具集\vmp研究\samples\case0_micro")
RESULTS_DIR = Path(r"F:\0-工具集\vmp研究\poc\results")


def summarize_result(res) -> Dict[str, Any]:
    return {
        "function": res.function_name,
        "binary": Path(res.binary_path).name,
        "entry_rva": hex(res.entry_rva),
        "elapsed_ms": round(res.elapsed_ms, 1),
        "epistemic": res.epistemic.to_dict(),
        "vm": None if res.vm is None else {
            "vm_entry_va": hex(res.vm.vm_entry_va),
            "init_vip_va": hex(res.vm.init_vip_va),
            "dispatcher_va": hex(res.vm.dispatcher_va),
            "handler_table_va": hex(res.vm.handler_table_va),
            "handler_count": res.vm.handler_count,
            "vjmp_opcodes": [hex(x) for x in sorted(res.vm.vjmp_opcodes)],
            "vm_exit_opcodes": [hex(x) for x in sorted(res.vm.vm_exit_opcodes)],
        },
        "prologue_notes": res.prologue_notes,
        "core_entry_vip": hex(res.core_entry_vip) if res.core_entry_vip else None,
        "vblock_count": len(res.blocks),
        "total_vops": sum(b.vop_count for b in res.blocks.values()),
        "total_native_insns": sum(b.native_insn_count for b in res.blocks.values()),
        "blocks": [
            {
                "vip": hex(vip),
                "vops": res.blocks[vip].vop_count,
                "native_insns": res.blocks[vip].native_insn_count,
                "terminator": res.blocks[vip].terminator,
                "target_true": hex(res.blocks[vip].target_true) if res.blocks[vip].target_true else None,
                "target_false": hex(res.blocks[vip].target_false) if res.blocks[vip].target_false else None,
                "branch_cond": res.blocks[vip].branch_cond.to_c() if res.blocks[vip].branch_cond else None,
                "live_in_slots": sorted(res.blocks[vip].live_in_slots),
                "native_call_target": hex(res.blocks[vip].native_call_target) if res.blocks[vip].native_call_target else None,
                "epistemic": res.blocks[vip].epistemic.badge(),
            }
            for vip in res.block_order
        ],
        "closed_form_c": res.closed_form_rax.to_c() if res.closed_form_rax else None,
        "pseudocode_c": res.pseudocode_c,
        "frontiers": res.frontiers,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    orig_pe = PeImage(SAMPLES_DIR / "case0_orig.exe")
    virt_pe = PeImage(SAMPLES_DIR / "case0_virt.exe")
    ultra_pe = PeImage(SAMPLES_DIR / "case0_ultra.exe")
    packed_pe = PeImage(SAMPLES_DIR / "case0_virt_packed.exe")

    # Lift ground-truth original fn_arith_mba directly from case0_orig.exe bytes!
    b_orig_arith = lift_straight_block(mk_pe_reader(orig_pe), orig_pe.rva_to_va(0x1490), max_insns=500)
    orig_arith_s = simplify_verified(b_orig_arith.state.regs["rax"], verify=True, timeout_ms=5000, tag="orig_fn_arith_mba")
    print(f"[ORIG] fn_arith_mba lifted & proved: {orig_arith_s.epistemic.badge()} cost={orig_arith_s.simplified.cost()}", flush=True)

    report: Dict[str, Any] = {
        "orig_fn_arith_mba": {
            "c": orig_arith_s.simplified.to_c(),
            "cost": orig_arith_s.simplified.cost(),
            "epistemic": orig_arith_s.epistemic.to_dict(),
        },
        "cases": {},
    }

    # --- Case B1: case0_virt.exe :: fn_arith_mba ---
    print("\n=== B1: case0_virt.exe :: fn_arith_mba (0x1490) ===", flush=True)
    res_virt_arith = devirtualize_function(virt_pe, 0x1490, "fn_arith_mba")
    rec_b1 = summarize_result(res_virt_arith)
    print(f"  vBBs={rec_b1['vblock_count']} vOps={rec_b1['total_vops']} time={rec_b1['elapsed_ms']}ms tier={res_virt_arith.epistemic.badge()}", flush=True)
    print(res_virt_arith.pseudocode_c, flush=True)
    if res_virt_arith.closed_form_rax is not None:
        z3_eq = verify_equivalence_congruence_z3(
            orig_arith_s.simplified, res_virt_arith.closed_form_rax, timeout_ms=5000, tag="orig_vs_virt_fn_arith_mba"
        )
        rec_b1["z3_equiv_vs_orig"] = {"verdict": z3_eq.verdict.value, "epistemic": z3_eq.epistemic.to_dict()}
        print(f"  Z3 vs case0_orig: {z3_eq.verdict.value} {z3_eq.epistemic.badge()}", flush=True)
        # Concrete Unicorn differential (200+ vectors + exact case0.c digest vectors!)
        diff = differential_verify_against_pe(
            "fn_arith_mba(virt)", orig_pe, 0x1490,
            lambda vec: res_virt_arith.eval_concrete(vec, ret_width=64),
            arity=3, arg_width=64, ret_width=64, random_count=200,
        )
        # Check exact case0.c golden digest
        g1 = res_virt_arith.eval_concrete((0x1122334455667788, 0x0FEDCBA987654321, 19), ret_width=64)
        g2 = res_virt_arith.eval_concrete((0xCAFEBABE00001337, 0x00000000DEADBEEF, 5), ret_width=64)
        golden_ok = (g1 is not None and g2 is not None and ((g1 ^ g2) == 0x8F70F4A8EC2F1E0D))
        rec_b1["differential"] = {
            "vectors": diff.vectors_tested, "passed": diff.passed, "failed": diff.failed,
            "golden_digest": hex(g1 ^ g2) if (g1 is not None and g2 is not None) else None,
            "golden_ok": golden_ok,
        }
        print(f"  Unicorn diff: {diff.passed}/{diff.vectors_tested} passed | golden_ok={golden_ok} (0x{(g1^g2):016x})", flush=True)
    report["cases"]["virt_fn_arith_mba"] = rec_b1

    # --- Case B2: case0_virt.exe :: fn_branch_loop (MULTI-BLOCK LOOP!) ---
    print("\n=== B2: case0_virt.exe :: fn_branch_loop (0x1520) ===", flush=True)
    res_virt_loop = devirtualize_function(virt_pe, 0x1520, "fn_branch_loop", max_vblocks=32)
    rec_b2 = summarize_result(res_virt_loop)
    print(f"  vBBs={rec_b2['vblock_count']} vOps={rec_b2['total_vops']} time={rec_b2['elapsed_ms']}ms tier={res_virt_loop.epistemic.badge()}", flush=True)
    print(res_virt_loop.pseudocode_c[:2500], flush=True)
    if res_virt_loop.core_entry_vip is not None:
        # Differential test across rounds in [0..40] + edge seeds + case0.c golden digest!
        runner = UnicornPeRunner(orig_pe)
        test_vecs = [
            (0x12345678, 32), (0xA5A5F00D, 16), (0, 0), (0xFFFFFFFF, 0),
            (0, 1), (1, 1), (0xDEADBEEF, 7), (0xCAFEBABE, 25),
        ]
        import random
        rng = random.Random(2026)
        for _ in range(120):
            test_vecs.append((rng.getrandbits(32), rng.randint(0, 48)))
        passed = 0
        first_err = None
        for seed, rounds in test_vecs:
            exp, _ = runner.call_win64(0x1520, (seed, rounds), ret_width=32)
            got = res_virt_loop.eval_concrete((seed, rounds), ret_width=32, max_block_hops=2000)
            if got == exp:
                passed += 1
            elif first_err is None:
                first_err = {"seed": hex(seed), "rounds": rounds, "expected": hex(exp), "got": hex(got) if got is not None else None}
        g1 = res_virt_loop.eval_concrete((0x12345678, 32), ret_width=32)
        g2 = res_virt_loop.eval_concrete((0xA5A5F00D, 16), ret_width=32)
        golden_ok = (g1 is not None and g2 is not None and ((g1 ^ g2) == 0x8DE0FCDA))
        rec_b2["differential"] = {
            "vectors": len(test_vecs), "passed": passed, "failed": len(test_vecs) - passed,
            "first_mismatch": first_err,
            "golden_digest": hex(g1 ^ g2) if (g1 is not None and g2 is not None) else None,
            "golden_ok": golden_ok,
        }
        g_hex = f"0x{(g1^g2):08x}" if (g1 is not None and g2 is not None) else "None"
        print(f"  Unicorn diff: {passed}/{len(test_vecs)} passed | golden_ok={golden_ok} ({g_hex}) | err={first_err}", flush=True)
    report["cases"]["virt_fn_branch_loop"] = rec_b2

    # --- Case B3: case0_ultra.exe :: fn_arith_mba (ULTRA = MUTATION + VIRTUALIZATION!) ---
    print("\n=== B3: case0_ultra.exe :: fn_arith_mba (0x1490) ===", flush=True)
    res_ultra_arith = devirtualize_function(ultra_pe, 0x1490, "fn_arith_mba_ultra")
    rec_b3 = summarize_result(res_ultra_arith)
    print(f"  vBBs={rec_b3['vblock_count']} vOps={rec_b3['total_vops']} time={rec_b3['elapsed_ms']}ms tier={res_ultra_arith.epistemic.badge()}", flush=True)
    if res_ultra_arith.closed_form_rax is not None:
        z3_eq = verify_equivalence_congruence_z3(
            orig_arith_s.simplified, res_ultra_arith.closed_form_rax, timeout_ms=5000, tag="orig_vs_ultra_fn_arith_mba"
        )
        rec_b3["z3_equiv_vs_orig"] = {"verdict": z3_eq.verdict.value, "epistemic": z3_eq.epistemic.to_dict()}
        print(f"  Z3 vs case0_orig: {z3_eq.verdict.value} {z3_eq.epistemic.badge()}", flush=True)
        diff = differential_verify_against_pe(
            "fn_arith_mba(ultra)", orig_pe, 0x1490,
            lambda vec: res_ultra_arith.eval_concrete(vec, ret_width=64),
            arity=3, arg_width=64, ret_width=64, random_count=200,
        )
        g1 = res_ultra_arith.eval_concrete((0x1122334455667788, 0x0FEDCBA987654321, 19), ret_width=64)
        g2 = res_ultra_arith.eval_concrete((0xCAFEBABE00001337, 0x00000000DEADBEEF, 5), ret_width=64)
        golden_ok = (g1 is not None and g2 is not None and ((g1 ^ g2) == 0x8F70F4A8EC2F1E0D))
        rec_b3["differential"] = {
            "vectors": diff.vectors_tested, "passed": diff.passed, "failed": diff.failed,
            "golden_digest": hex(g1 ^ g2) if (g1 is not None and g2 is not None) else None,
            "golden_ok": golden_ok,
        }
        print(f"  Unicorn diff: {diff.passed}/{diff.vectors_tested} passed | golden_ok={golden_ok}", flush=True)
    else:
        print(f"  Frontiers: {res_ultra_arith.frontiers}", flush=True)
    report["cases"]["ultra_fn_arith_mba"] = rec_b3

    # --- Case B4: case0_virt.exe :: fn_call_chain (VM -> Native call bridge!) ---
    print("\n=== B4: case0_virt.exe :: fn_call_chain (0x1800) ===", flush=True)
    res_call = devirtualize_function(virt_pe, 0x1800, "fn_call_chain", max_vblocks=16)
    rec_b4 = summarize_result(res_call)
    print(f"  vBBs={rec_b4['vblock_count']} vOps={rec_b4['total_vops']} tier={res_call.epistemic.badge()} frontiers={res_call.frontiers}", flush=True)
    report["cases"]["virt_fn_call_chain"] = rec_b4

    # --- Case B5: case0_virt.exe :: fn_switch (Virtual indirect jump table!) ---
    print("\n=== B5: case0_virt.exe :: fn_switch (0x15c0) ===", flush=True)
    res_sw = devirtualize_function(virt_pe, 0x15C0, "fn_switch", max_vblocks=16)
    rec_b5 = summarize_result(res_sw)
    print(f"  vBBs={rec_b5['vblock_count']} vOps={rec_b5['total_vops']} tier={res_sw.epistemic.badge()} frontiers={res_sw.frontiers}", flush=True)
    report["cases"]["virt_fn_switch"] = rec_b5

    # --- Case B6: case0_virt_packed.exe :: fn_arith_mba (Packed -> Honest OpenFrontier!) ---
    print("\n=== B6: case0_virt_packed.exe :: fn_arith_mba (0x1490) ===", flush=True)
    res_pack = devirtualize_function(packed_pe, 0x1490, "fn_arith_mba_packed")
    rec_b6 = summarize_result(res_pack)
    print(f"  tier={res_pack.epistemic.badge()} frontiers={res_pack.frontiers}", flush=True)
    report["cases"]["virt_packed_fn_arith_mba"] = rec_b6

    out_path = RESULTS_DIR / "exp_b_devirt.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full Experiment B results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
