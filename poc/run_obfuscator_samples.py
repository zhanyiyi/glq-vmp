"""Comprehensive Reproducible Evaluation Runner for `SamuelTulach/obfuscator-samples` VMP 3.12.0.

Executes zero-hardcoding direct-threaded GLQ-VMP devirtualization (`vmp_threaded_devirt.py`)
across representative VMP 3.12.0 Ultra binaries spanning all tiers:
  - Tier 0: Entry / Native + Virtualized IAT calls (`00-hello_world` selected A/B + full A)
  - Tier 1: Arithmetic, Shifts, MBA + non-deterministic builds A/B/C + full A (`01-arithmetic`)
  - Tier 2: Constants, Range Predicates, Hashing, `.rdata` Tables & Switch (`02-constants`)
  - Tier 3: Branching with Strings, Switches, Crackme, FuncPtr helpers (`04-if_else`, `06-switch`, `08-crackme`, `09-function_pointers`)
  - Tier 4: Honest Frontiers — Data-Dependent Loops, Recursion, Float/SIMD, Memory Loops (`01-arithmetic::op_xorshift`, `05-loops::popcount`, `07-recursion::factorial`, `11-float_simd::matmul_sse`, `19-hashes::crc32`)

For every pure/branching devirtualized target, performs dual automated verification against
the clean `original/*.exe` binary:
  1. Z3 QF_BV formal equivalence proof (when straight-line original lifts cleanly)
  2. Concrete Unicorn Win64 differential testing (50-128 vectors against clean `original/*.exe`)

Saves complete machine-readable output to:
  `F:\\0-工具集\\vmp研究\\poc\\results\\obfuscator_samples_vmp312.json`
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.epistemic import ProofVerdict
from glq_vmp.expr_ir import Expr, UnOp
from glq_vmp.pdb_symbols import (
    match_selected_functions,
    parse_pdb_publics,
    parse_vmp_readme_selected,
)
from glq_vmp.pe_loader import PeImage
from glq_vmp.simplify import aegraph_simplify, verify_equivalence_congruence_z3
from glq_vmp.verify_equiv import UnicornPeRunner
from glq_vmp.vmp_cfg_devirt import RET_SENTINEL, VSP_BASE, mk_pe_reader
from glq_vmp.vmp_threaded_devirt import DecisionNode, ThreadedDevirtResult, devirtualize_threaded
from glq_vmp.x64_lifter import SymbolicState, step_instruction
from iced_x86 import Decoder

REPO = Path(r"F:\0-工具集\vmp研究\samples\obfuscator-samples")
SAMPLES = REPO / "samples"
RESULTS_DIR = Path(r"F:\0-工具集\vmp研究\poc\results")
STD_SECS = {".text", ".rdata", ".data", ".pdata", ".rsrc", ".reloc", ".tls", "_RDATA", ".fptable"}


def lift_clean_straight_line(orig_pe: PeImage, rva: int, max_insns: int = 200) -> Optional[Expr]:
    """Lift a straight-line clean original function from PE bytes for Z3 formal comparison."""
    reader = mk_pe_reader(orig_pe)
    st = SymbolicState.fresh({"rsp": Expr.const(VSP_BASE, 64)})
    st.store_mem(Expr.const(VSP_BASE, 64), Expr.const(RET_SENTINEL, 64), 8, 0)
    ip = orig_pe.rva_to_va(rva)
    for _ in range(max_insns):
        if ip == RET_SENTINEL:
            return aegraph_simplify(st.regs["rax"])
        buf = reader(ip, 16)
        if not buf:
            return None
        ins = Decoder(64, buf, ip=ip).decode()
        out = step_instruction(ins, st, image_reader=reader)
        if out.kind in ("jump", "call", "fallthrough"):
            ip = out.next_ip  # type: ignore[assignment]
        elif out.kind == "cond_branch" and out.cond_expr is not None:
            from glq_vmp.expr_ir import Const
            if isinstance(out.cond_expr, Const):
                ip = out.next_ip if out.cond_expr.value else out.fallthrough_ip  # type: ignore[assignment]
            else:
                return None
        else:
            return None
    return None


def collect_inventory() -> Dict[str, Any]:
    """Inventory all 27 programs and 81 VMP 3.12 selected binaries (accurate VMP section detection)."""
    sel_map = parse_vmp_readme_selected(SAMPLES / "VMProtect" / "README.txt")
    progs = []
    for prog, fns in sorted(sel_map.items()):
        orig_pe = PeImage(SAMPLES / "original" / f"{prog}.exe")
        pubs = parse_pdb_publics(SAMPLES / "original" / f"{prog}.pdb", orig_pe)
        matched = match_selected_functions(fns, pubs)
        var_info = {}
        for suf in ("A", "B", "C"):
            p = SAMPLES / "VMProtect" / "3_12_0" / "selected" / f"{prog}-{suf}.exe"
            vpe = PeImage(p)
            vmp_secs = [s for s in vpe.sections if s.name not in STD_SECS and s.raw_size > 0]
            vsec = max(vmp_secs, key=lambda s: s.raw_size) if vmp_secs else None
            var_info[suf] = {
                "size": p.stat().st_size,
                "ep": hex(vpe.entry_rva),
                "ep_same_as_orig": vpe.entry_rva == orig_pe.entry_rva,
                "pdata": len(vpe.pdata),
                "vmp_sec": (
                    {
                        "name": vsec.name,
                        "rva": hex(vsec.rva),
                        "raw_size": vsec.raw_size,
                        "entropy": round(vsec.entropy, 3),
                    }
                    if vsec
                    else None
                ),
            }
        progs.append(
            {
                "program": prog,
                "orig_size": orig_pe.path.stat().st_size,
                "orig_ep": hex(orig_pe.entry_rva),
                "orig_pdata": len(orig_pe.pdata),
                "selected_count": len(fns),
                "pdb_matched": len(matched),
                "variants": var_info,
            }
        )
    return {
        "repo": "https://github.com/SamuelTulach/obfuscator-samples",
        "commit": "0fbbf3198af1d7dcef0c6270bf8b396477fff52b",
        "total_programs": len(progs),
        "total_vmp312_selected_binaries": len(progs) * 3,
        "total_vmp312_full_binaries_in_repo": len(progs) * 3,
        "programs": progs,
    }


def make_test_vectors(fn: str, arity: int) -> List[Tuple[int, ...]]:
    rng = random.Random(20261219)
    if fn == "is_magic":
        return [(0xDEADBEEF,), (0xDEADBEF0,), (0xDEADBEEE,), (0,), (0xFFFFFFFF,)] + [
            (rng.getrandbits(32),) for _ in range(55)
        ]
    if fn == "is_in_range":
        return [(0,), (0x0FFF,), (0x1000,), (0x4000,), (0x7FFF,), (0x8000,), (0xFFFFFFFF,)] + [
            (rng.getrandbits(32),) for _ in range(53)
        ]
    if fn == "check_key":
        k = 0x5A5A5A5A ^ 0x1234ABCD
        return [(k,), (k ^ 1,), (0,), (0x5A5A5A5A,), (0x1234ABCD,)] + [
            (rng.getrandbits(32),) for _ in range(55)
        ]
    if fn == "classify":
        return [(42,), (0x1337,), (0x8BADF00D,), (0xCAFEBABE,), (0,), (41,), (43,), (0x1338,)] + [
            (rng.getrandbits(32),) for _ in range(52)
        ]
    if fn == "month_days":
        return [(m, lp) for m in range(0, 15) for lp in (0, 1)] + [
            (rng.randint(0, 20), rng.randint(0, 1)) for _ in range(30)
        ]
    if fn == "op_name":
        return [(op,) for op in range(0, 15)]
    if fn == "hex_digit":
        return [(c,) for c in range(0, 128)]
    if fn == "checksum":
        return [
            (rng.getrandbits(16), rng.getrandbits(16), rng.getrandbits(16), md)
            for md in range(6)
            for _ in range(10)
        ]
    if fn == "table_lookup":
        return [(i,) for i in range(32)] + [(rng.getrandbits(32),) for _ in range(28)]
    # Default arithmetic vectors
    edges = [(0,) * arity, (1,) * arity, (0xFFFFFFFF,) * arity]
    return edges + [tuple(rng.getrandbits(32) for _ in range(arity)) for _ in range(57)]


def run_benchmark() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== Step 1: Inventorying all 27 programs (81 VMP 3.12 selected binaries) ===", flush=True)
    inventory = collect_inventory()

    # Load Phase A blind baseline summary if present
    phase_a_path = RESULTS_DIR / "obf_phase_a_blind.json"
    phase_a_summary = None
    if phase_a_path.exists():
        pa = json.loads(phase_a_path.read_text(encoding="utf-8"))
        phase_a_summary = {
            "selected_binaries_audited": pa.get("selected_binaries_audited"),
            "blind_pass": pa.get("blind_pass"),
            "blind_total": pa.get("blind_total"),
            "glq_baseline": pa.get("glq_baseline"),
        }

    # Comprehensive cross-tier benchmark targets:
    # (tier, label, prog, scope, variant, fn_name, arity, ret_width, max_paths, max_insns_path, max_total_insns)
    TARGETS = [
        # Tier 0: Entry / Native + Virtualized IAT calls (A, B, and full/A)
        ("T0_entry_iat", "00-hw_selA_entry", "00-hello_world", "selected", "A", "entry", 0, 64, 4, 60000, 120000),
        ("T0_entry_iat", "00-hw_selB_entry", "00-hello_world", "selected", "B", "entry", 0, 64, 4, 60000, 120000),
        ("T0_entry_iat", "00-hw_fullA_entry", "00-hello_world", "full", "A", "entry", 0, 64, 4, 60000, 120000),

        # Tier 1: All 10 straight-line arithmetic functions in 01-arithmetic-A + B/C/full generalization
        ("T1_arith", "01-arith_selA_op_sub", "01-arithmetic", "selected", "A", "op_sub", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selB_op_sub", "01-arithmetic", "selected", "B", "op_sub", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selC_op_sub", "01-arithmetic", "selected", "C", "op_sub", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_fullA_op_sub", "01-arithmetic", "full", "A", "op_sub", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_mul", "01-arithmetic", "selected", "A", "op_mul", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_xor", "01-arithmetic", "selected", "A", "op_xor", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_and", "01-arithmetic", "selected", "A", "op_and", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_or", "01-arithmetic", "selected", "A", "op_or", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_not", "01-arithmetic", "selected", "A", "op_not", 1, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_neg", "01-arithmetic", "selected", "A", "op_neg", 1, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_shl", "01-arithmetic", "selected", "A", "op_shl", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_shr", "01-arithmetic", "selected", "A", "op_shr", 2, 32, 4, 60000, 120000),
        ("T1_arith", "01-arith_selA_op_mixed", "01-arithmetic", "selected", "A", "op_mixed", 2, 32, 4, 80000, 150000),

        # Tier 2: Constants, predicates, hashing, .rdata lookup table & 5-way switch
        ("T2_const", "02-const_selA_is_magic", "02-constants", "selected", "A", "is_magic", 1, 32, 4, 60000, 120000),
        ("T2_const", "02-const_selA_is_in_range", "02-constants", "selected", "A", "is_in_range", 1, 32, 4, 60000, 120000),
        ("T2_const", "02-const_selA_check_key", "02-constants", "selected", "A", "check_key", 1, 32, 4, 60000, 120000),
        ("T2_const", "02-const_selA_scramble", "02-constants", "selected", "A", "scramble", 1, 32, 4, 60000, 120000),
        ("T2_const", "02-const_selA_mix64", "02-constants", "selected", "A", "mix64", 1, 64, 4, 60000, 120000),
        ("T2_const", "02-const_selA_table_lookup", "02-constants", "selected", "A", "table_lookup", 1, 32, 4, 60000, 120000),
        ("T2_const", "02-const_selA_classify", "02-constants", "selected", "A", "classify", 1, 32, 16, 40000, 260000),

        # Tier 3: Branching with string-literal native calls, switch, crackme, func-ptr ops
        ("T3_branch_switch", "04-ifelse_selA_print_sign", "04-if_else", "selected", "A", "print_sign", 1, 32, 8, 40000, 200000),
        ("T3_branch_switch", "06-switch_selA_month_days", "06-switch", "selected", "A", "month_days", 2, 32, 24, 40000, 350000),
        ("T3_branch_switch", "08-crackme_selA_hex_digit", "08-crackme", "selected", "A", "hex_digit", 1, 32, 16, 40000, 260000),
        ("T3_branch_switch", "08-crackme_selA_checksum", "08-crackme", "selected", "A", "checksum", 4, 16, 16, 40000, 260000),
        ("T3_branch_switch", "09-fnptr_selA_op_rotate", "09-function_pointers", "selected", "A", "op_rotate", 2, 32, 4, 60000, 120000),
        ("T3_branch_switch", "09-fnptr_selA_op_blend", "09-function_pointers", "selected", "A", "op_blend", 2, 32, 4, 60000, 120000),
        ("T3_branch_switch", "09-fnptr_selA_op_scale", "09-function_pointers", "selected", "A", "op_scale", 2, 32, 4, 60000, 120000),

        # Tier 4: Honest Frontiers (loops, recursion, SIMD float, memory loops)
        ("T4_frontiers", "01-arith_selA_op_xorshift", "01-arithmetic", "selected", "A", "op_xorshift", 2, 32, 12, 80000, 300000),
        ("T4_frontiers", "05-loops_selA_popcount", "05-loops", "selected", "A", "popcount", 1, 32, 12, 40000, 200000),
        ("T4_frontiers", "07-recur_selA_factorial", "07-recursion", "selected", "A", "factorial", 1, 64, 8, 40000, 160000),
        ("T4_frontiers", "11-simd_selA_matmul_sse", "11-float_simd", "selected", "A", "matmul_sse", 3, 64, 4, 40000, 100000),
        ("T4_frontiers", "19-hash_selA_crc32", "19-hashes", "selected", "A", "crc32", 2, 32, 8, 40000, 180000),
    ]

    pe_cache: Dict[Path, PeImage] = {}
    pub_cache: Dict[str, Dict[str, int]] = {}
    runner_cache: Dict[str, UnicornPeRunner] = {}

    def get_pe(p: Path) -> PeImage:
        if p not in pe_cache:
            pe_cache[p] = PeImage(p)
        return pe_cache[p]

    results: List[Dict[str, Any]] = []
    counts = {"proved": 0, "conditional": 0, "frontier": 0, "z3_proved": 0, "unicorn_100pct": 0}

    print(f"\n=== Step 2: Running {len(TARGETS)} cross-tier VMP 3.12 Ultra devirtualization targets ===", flush=True)
    for tier, label, prog, scope, var, fn_name, arity, rw, mp, mip, mti in TARGETS:
        orig_path = SAMPLES / "original" / f"{prog}.exe"
        vmp_path = SAMPLES / "VMProtect" / "3_12_0" / scope / f"{prog}-{var}.exe"
        orig_pe = get_pe(orig_path)
        vmp_pe = get_pe(vmp_path)

        if prog not in pub_cache:
            pub_cache[prog] = parse_pdb_publics(SAMPLES / "original" / f"{prog}.pdb", orig_pe)
        pubs = pub_cache[prog]
        rva = pubs.get(fn_name)
        if rva is None:
            print(f"[SKIP] {label}: symbol {fn_name} not in PDB", flush=True)
            continue
        sym_by_rva = {v: k for k, v in pubs.items()}

        res = devirtualize_threaded(
            vmp_pe,
            rva,
            fn_name,
            symbol_map=sym_by_rva,
            max_insns_per_path=mip,
            max_total_insns=mti,
            max_paths=mp,
            max_loop_revisits=10,
            verify_z3=True,
        )

        # Formal Z3 comparison vs clean original (for straight-line closed-form returns!)
        z3_rec = None
        if res.closed_form_rax is not None:
            orig_expr = lift_clean_straight_line(orig_pe, rva)
            if orig_expr is not None:
                o_cmp = orig_expr if rw == 64 else aegraph_simplify(Expr.unary(UnOp.TRUNC, orig_expr, rw))
                v_cmp = res.closed_form_rax if rw == 64 else aegraph_simplify(Expr.unary(UnOp.TRUNC, res.closed_form_rax, rw))
                eq = verify_equivalence_congruence_z3(o_cmp, v_cmp, timeout_ms=4000, tag=f"z3_{label}")
                z3_rec = {"verdict": eq.verdict.value, "epistemic": eq.epistemic.to_dict()}
                if eq.verdict == ProofVerdict.PROVED_MODEL:
                    counts["z3_proved"] += 1

        # Concrete Unicorn differential testing against clean original binary!
        diff_rec = None
        if arity > 0 and not res.native_calls and not res.frontiers and prog not in ("11-float_simd", "19-hashes"):
            if prog not in runner_cache:
                runner_cache[prog] = UnicornPeRunner(orig_pe)
            runner = runner_cache[prog]
            vecs = make_test_vectors(fn_name, arity)
            passed = 0
            first_err = None
            for v in vecs:
                try:
                    exp, _ = runner.call_win64(rva, v, ret_width=rw)
                    got = res.eval_concrete(v, pe=vmp_pe, ret_width=rw)
                    if got == exp:
                        passed += 1
                    elif first_err is None:
                        first_err = {"args": [hex(x) for x in v], "expected": hex(exp), "got": hex(got) if got is not None else None}
                except Exception as exc:
                    if first_err is None:
                        first_err = {"args": [hex(x) for x in v], "err": str(exc)}
            diff_rec = {
                "vectors": len(vecs),
                "passed": passed,
                "failed": len(vecs) - passed,
                "first_mismatch": first_err,
            }
            if passed == len(vecs) and len(vecs) > 0:
                counts["unicorn_100pct"] += 1

        if res.epistemic.is_proved:
            counts["proved"] += 1
        elif res.epistemic.is_frontier:
            counts["frontier"] += 1
        else:
            counts["conditional"] += 1

        z3_s = z3_rec["verdict"] if z3_rec else "-"
        diff_s = f"{diff_rec['passed']}/{diff_rec['vectors']}" if diff_rec else "-"
        calls_s = [(c.call_name, c.resolved_strings) for c in res.native_calls]
        print(
            f"  [{tier:16s}] {label:28s} | {res.epistemic.badge():26s} | "
            f"insns={res.total_insns:6d} paths={res.total_paths:2d} | z3={z3_s:12s} | diff={diff_s:7s} | {res.elapsed_ms:6.0f}ms",
            flush=True,
        )
        if calls_s:
            print(f"      calls={calls_s[:6]}", flush=True)

        results.append(
            {
                "tier": tier,
                "label": label,
                "program": prog,
                "scope": scope,
                "variant": var,
                "binary": str(vmp_path.relative_to(SAMPLES)),
                "function": fn_name,
                "rva": hex(rva),
                "ret_width": rw,
                "elapsed_ms": round(res.elapsed_ms, 1),
                "total_insns": res.total_insns,
                "total_dispatches": res.total_dispatches,
                "total_paths": res.total_paths,
                "epistemic": res.epistemic.to_dict(),
                "abi_preserved": res.root.abi_preserved,
                "native_calls": [
                    {
                        "target_va": hex(c.target_va),
                        "name": c.call_name,
                        "args": {k: v.to_c() for k, v in c.args.items()},
                        "resolved_strings": c.resolved_strings,
                        "terminating": c.terminating,
                    }
                    for c in res.native_calls
                ],
                "closed_form_c": res.closed_form_rax.to_c() if res.closed_form_rax else None,
                "pseudocode_c": res.pseudocode_c,
                "frontiers": res.frontiers,
                "z3_equiv_vs_orig": z3_rec,
                "differential": diff_rec,
            }
        )

    out = {
        "elapsed_total_s": round(time.perf_counter() - t_all, 1),
        "inventory": inventory,
        "phase_a_blind_baseline": phase_a_summary,
        "summary_counts": {
            "total_targets": len(results),
            **counts,
        },
        "targets": results,
    }
    out_path = RESULTS_DIR / "obfuscator_samples_vmp312.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== DONE in {out['elapsed_total_s']}s | {out['summary_counts']} | saved {out_path} ===",
        flush=True,
    )


if __name__ == "__main__":
    run_benchmark()
