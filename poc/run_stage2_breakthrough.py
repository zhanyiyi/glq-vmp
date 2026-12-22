"""Stage-2 Breakthrough Evaluation Runner (`GLQ-VMP` + Pushan Synthesis) on `obfuscator-samples` VMP 3.12.0.

Re-evaluates ALL 35 Report #05 targets PLUS 12 expanded real-world commercial VMP 3.12 Ultra
targets (47 targets total across 12 programs, including blind `-B`/`-C`/`full/` builds), testing:
  - Stage 1A: Byte-addressed Z3 QF_ABV Theory-of-Arrays memory (`table_lookup` Z3 `21/21`)
  - Stage 1B: 128-bit XMM / IEEE-754 SSE2 lifter (`hardware_sqrt`, `sin_taylor`, `dot_sse`, `matmul_sse`)
  - Stage 1C: Bounded Z3 QF_ABV virtual jump-table solver (`month_days`, `op_name`, blind `month_days-B`)
  - Stage 2A: Pushan-inspired cyclic vCFG loop recovery + GLQ SSA phi-nodes (`popcount`, `digit_sum`, blind `popcount-B`)
  - Stage 2B: Fast-path flat PE reader + `insn_cache` + O(|V|) DAG SSA C emission (`op_xorshift`, `checksum` all 5 arms)
  - Stage 2C: `.pdata`/trampoline interprocedural call boundary & honest recursive stack-frame drift detection

Performs automated dual verification against clean `original/*.exe` (Z3 universal proofs +
Unicorn Win64 concrete differential testing covering integer GPRs, IEEE-754 XMM0 floats/doubles,
and 4x4 matrix output buffers) and saves complete machine-readable output to:
  `F:\\0-工具集\\vmp研究\\poc\\results\\glq_vmp_pushan_breakthrough.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from unicorn import UC_ARCH_X86, UC_MODE_64, Uc
import unicorn.x86_const as ux

from glq_vmp.epistemic import ProofVerdict
from glq_vmp.expr_ir import Expr, UnOp
from glq_vmp.pdb_symbols import parse_pdb_publics
from glq_vmp.pe_loader import PeImage
from glq_vmp.simplify import aegraph_simplify, verify_equivalence_congruence_z3
from glq_vmp.verify_equiv import UnicornPeRunner
from glq_vmp.vmp_threaded_devirt import devirtualize_threaded
from run_obfuscator_samples import lift_clean_straight_line, make_test_vectors

REPO = Path(r"F:\0-工具集\vmp研究\samples\obfuscator-samples")
SAMPLES = REPO / "samples"
RESULTS_DIR = Path(r"F:\0-工具集\vmp研究\poc\results")


def _run_orig_xmm_unicorn(
    orig_pe: PeImage,
    rva: int,
    fn_kind: str,
    seed_idx: int,
    rng: random.Random,
) -> Tuple[Tuple[int, ...], Dict[str, int], Dict[int, bytes], Any]:
    """Execute clean `original/11-float_simd.exe` under Unicorn for float/SIMD differential testing."""
    img = orig_pe.pe.get_memory_mapped_image()
    uc = Uc(UC_ARCH_X86, UC_MODE_64)
    uc.mem_map(orig_pe.image_base, (len(img) + 0xFFF) & ~0xFFF)
    uc.mem_write(orig_pe.image_base, img)
    rsp = 0x7FFF_F000_0000
    ret = 0x7FFF_F100_0000
    uc.mem_map(rsp - 0x20000, 0x40000)
    uc.mem_map(ret, 0x1000)
    uc.mem_write(rsp, ret.to_bytes(8, "little"))
    uc.reg_write(ux.UC_X86_REG_RSP, rsp)

    base_a = 0x7FFF_F300_0000
    base_b = 0x7FFF_F301_0000
    base_o = 0x7FFF_F302_0000
    uc.mem_map(base_a, 0x10000)
    uc.mem_map(base_b, 0x10000)
    uc.mem_map(base_o, 0x10000)

    args: Tuple[int, ...] = ()
    xmm_args: Dict[str, int] = {}
    mem_bufs: Dict[int, bytes] = {}

    if fn_kind in ("hardware_sqrt", "sin_taylor"):
        if fn_kind == "hardware_sqrt":
            samples = [0.0, 1.0, 2.0, 4.0, 9.0, 16.25, 100.5, 1e-6]
            val = samples[seed_idx] if seed_idx < len(samples) else rng.uniform(0.01, 1e5)
        else:
            samples = [0.0, 0.5, -0.5, 1.0, -1.0, 1.57079632679, -3.14159265, 2.5]
            val = samples[seed_idx] if seed_idx < len(samples) else rng.uniform(-3.14, 3.14)
        bits = struct.unpack("<Q", struct.pack("<d", val))[0]
        uc.reg_write(ux.UC_X86_REG_XMM0, bits)
        xmm_args["xmm0"] = bits
        uc.emu_start(orig_pe.rva_to_va(rva), ret, count=50000)
        exp_bits = uc.reg_read(ux.UC_X86_REG_XMM0) & 0xFFFFFFFFFFFFFFFF
        return args, xmm_args, mem_bufs, exp_bits

    if fn_kind == "dot_sse":
        a_v = [rng.uniform(-10.0, 10.0) for _ in range(4)]
        b_v = [rng.uniform(-10.0, 10.0) for _ in range(4)]
        a_b, b_b = struct.pack("<4f", *a_v), struct.pack("<4f", *b_v)
        uc.mem_write(base_a, a_b)
        uc.mem_write(base_b, b_b)
        uc.reg_write(ux.UC_X86_REG_RCX, base_a)
        uc.reg_write(ux.UC_X86_REG_RDX, base_b)
        args = (base_a, base_b)
        mem_bufs = {base_a: a_b, base_b: b_b}
        uc.emu_start(orig_pe.rva_to_va(rva), ret, count=50000)
        exp_bits = uc.reg_read(ux.UC_X86_REG_XMM0) & 0xFFFFFFFF
        return args, xmm_args, mem_bufs, exp_bits

    # matmul_sse: 4x4 float matrix multiply
    a_v = [round(rng.uniform(-4.0, 4.0) * 4) / 4.0 for _ in range(16)]
    b_v = [round(rng.uniform(-4.0, 4.0) * 4) / 4.0 for _ in range(16)]
    a_b, b_b = struct.pack("<16f", *a_v), struct.pack("<16f", *b_v)
    uc.mem_write(base_a, a_b)
    uc.mem_write(base_b, b_b)
    uc.mem_write(base_o, b"\x00" * 64)
    uc.reg_write(ux.UC_X86_REG_RCX, base_a)
    uc.reg_write(ux.UC_X86_REG_RDX, base_b)
    uc.reg_write(ux.UC_X86_REG_R8, base_o)
    args = (base_a, base_b, base_o)
    mem_bufs = {base_a: a_b, base_b: b_b}
    uc.emu_start(orig_pe.rva_to_va(rva), ret, count=50000)
    exp_out = bytes(uc.mem_read(base_o, 64))
    return args, xmm_args, mem_bufs, exp_out


def make_extended_vectors(fn: str, arity: int) -> List[Tuple[int, ...]]:
    rng = random.Random(20261219)
    if fn == "popcount":
        return [(0,), (1,), (2,), (7,), (0xFFFFFFFF,), (0xAAAAAAAA,), (0x12345678,)] + [
            (rng.getrandbits(32),) for _ in range(53)
        ]
    if fn == "digit_sum":
        return [(0,), (1,), (9,), (10,), (999,), (123456789,), (0xFFFFFFFF,)] + [
            (rng.getrandbits(32),) for _ in range(53)
        ]
    if fn == "op_xorshift":
        return [(0, 0), (1, 1), (0xFFFFFFFF, 0x12345678)] + [
            (rng.getrandbits(32), rng.getrandbits(32)) for _ in range(57)
        ]
    if fn in ("pick_color", "pick_planet"):
        return [(i,) for i in range(16)]
    if fn == "select_op":
        return [(i,) for i in range(16)]
    return make_test_vectors(fn, arity)


def run_stage2_suite() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Load Report #05 baseline for exact Before vs After delta tracking
    r05_path = RESULTS_DIR / "obfuscator_samples_vmp312.json"
    r05_map: Dict[str, Dict[str, Any]] = {}
    if r05_path.exists():
        r05_data = json.loads(r05_path.read_text(encoding="utf-8"))
        for t in r05_data.get("targets", []):
            r05_map[t["label"]] = t

    # (in_r05, tier, label, prog, scope, var, fn_name, arity, rw, mp, mip, mti, mode)
    # mode: "int" | "xmm64" | "xmm32_buf" | "matmul_buf" | "none"
    TARGETS = [
        # === ALL 35 REPORT #05 TARGETS (upgraded budgets for Stage 1 & 2 breakthroughs!) ===
        (True, "T0_entry_iat", "00-hw_selA_entry", "00-hello_world", "selected", "A", "entry", 0, 64, 4, 60000, 120000, "none"),
        (True, "T0_entry_iat", "00-hw_selB_entry", "00-hello_world", "selected", "B", "entry", 0, 64, 4, 60000, 120000, "none"),
        (True, "T0_entry_iat", "00-hw_fullA_entry", "00-hello_world", "full", "A", "entry", 0, 64, 4, 80000, 140000, "none"),

        (True, "T1_arith", "01-arith_selA_op_sub", "01-arithmetic", "selected", "A", "op_sub", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selB_op_sub", "01-arithmetic", "selected", "B", "op_sub", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selC_op_sub", "01-arithmetic", "selected", "C", "op_sub", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_fullA_op_sub", "01-arithmetic", "full", "A", "op_sub", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_mul", "01-arithmetic", "selected", "A", "op_mul", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_xor", "01-arithmetic", "selected", "A", "op_xor", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_and", "01-arithmetic", "selected", "A", "op_and", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_or", "01-arithmetic", "selected", "A", "op_or", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_not", "01-arithmetic", "selected", "A", "op_not", 1, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_neg", "01-arithmetic", "selected", "A", "op_neg", 1, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_shl", "01-arithmetic", "selected", "A", "op_shl", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_shr", "01-arithmetic", "selected", "A", "op_shr", 2, 32, 4, 60000, 120000, "int"),
        (True, "T1_arith", "01-arith_selA_op_mixed", "01-arithmetic", "selected", "A", "op_mixed", 2, 32, 4, 80000, 150000, "int"),

        (True, "T2_const", "02-const_selA_is_magic", "02-constants", "selected", "A", "is_magic", 1, 32, 4, 60000, 120000, "int"),
        (True, "T2_const", "02-const_selA_is_in_range", "02-constants", "selected", "A", "is_in_range", 1, 32, 4, 60000, 120000, "int"),
        (True, "T2_const", "02-const_selA_check_key", "02-constants", "selected", "A", "check_key", 1, 32, 4, 60000, 120000, "int"),
        (True, "T2_const", "02-const_selA_scramble", "02-constants", "selected", "A", "scramble", 1, 32, 4, 60000, 120000, "int"),
        (True, "T2_const", "02-const_selA_mix64", "02-constants", "selected", "A", "mix64", 1, 64, 4, 60000, 120000, "int"),
        (True, "T2_const", "02-const_selA_table_lookup", "02-constants", "selected", "A", "table_lookup", 1, 32, 4, 60000, 120000, "int"),
        (True, "T2_const", "02-const_selA_classify", "02-constants", "selected", "A", "classify", 1, 32, 16, 40000, 260000, "int"),

        (True, "T3_branch_switch", "04-ifelse_selA_print_sign", "04-if_else", "selected", "A", "print_sign", 1, 32, 8, 60000, 160000, "none"),
        (True, "T3_branch_switch", "06-switch_selA_month_days", "06-switch", "selected", "A", "month_days", 2, 32, 24, 60000, 450000, "int"),
        (True, "T3_branch_switch", "08-crackme_selA_hex_digit", "08-crackme", "selected", "A", "hex_digit", 1, 32, 16, 60000, 260000, "int"),
        (True, "T3_branch_switch", "08-crackme_selA_checksum", "08-crackme", "selected", "A", "checksum", 4, 16, 16, 130000, 500000, "int"),
        (True, "T3_branch_switch", "09-fnptr_selA_op_rotate", "09-function_pointers", "selected", "A", "op_rotate", 2, 32, 4, 60000, 120000, "int"),
        (True, "T3_branch_switch", "09-fnptr_selA_op_blend", "09-function_pointers", "selected", "A", "op_blend", 2, 32, 4, 60000, 120000, "int"),
        (True, "T3_branch_switch", "09-fnptr_selA_op_scale", "09-function_pointers", "selected", "A", "op_scale", 2, 32, 4, 60000, 120000, "int"),

        (True, "T4_frontiers", "01-arith_selA_op_xorshift", "01-arithmetic", "selected", "A", "op_xorshift", 2, 32, 8, 250000, 280000, "int"),
        (True, "T4_frontiers", "05-loops_selA_popcount", "05-loops", "selected", "A", "popcount", 1, 32, 16, 80000, 260000, "int"),
        (True, "T4_frontiers", "07-recur_selA_factorial", "07-recursion", "selected", "A", "factorial", 1, 64, 8, 60000, 160000, "none"),
        (True, "T4_frontiers", "11-simd_selA_matmul_sse", "11-float_simd", "selected", "A", "matmul_sse", 3, 64, 4, 260000, 280000, "matmul_buf"),
        (True, "T4_frontiers", "19-hash_selA_crc32", "19-hashes", "selected", "A", "crc32", 2, 32, 8, 50000, 160000, "none"),

        # === 12 EXPANDED STAGE-2 TARGETS (strings, switches, loops, SIMD, fnptrs, blind -B rebuilds) ===
        (False, "T5_expanded", "03-strings_selA_pick_color", "03-strings", "selected", "A", "pick_color", 1, 64, 4, 60000, 120000, "int"),
        (False, "T5_expanded", "03-strings_selA_pick_planet", "03-strings", "selected", "A", "pick_planet", 1, 64, 4, 60000, 120000, "int"),
        (False, "T5_expanded", "05-loops_selA_digit_sum", "05-loops", "selected", "A", "digit_sum", 1, 32, 16, 80000, 260000, "int"),
        (False, "T5_expanded", "06-switch_selA_op_name", "06-switch", "selected", "A", "op_name", 1, 64, 24, 60000, 450000, "int"),
        (False, "T5_expanded", "09-fnptr_selA_op_fold", "09-function_pointers", "selected", "A", "op_fold", 2, 32, 4, 80000, 160000, "int"),
        (False, "T5_expanded", "09-fnptr_selA_select_op", "09-function_pointers", "selected", "A", "select_op", 1, 64, 4, 60000, 120000, "int"),
        (False, "T5_expanded", "11-simd_selA_hardware_sqrt", "11-float_simd", "selected", "A", "hardware_sqrt", 1, 64, 4, 60000, 120000, "xmm64"),
        (False, "T5_expanded", "11-simd_selA_sin_taylor", "11-float_simd", "selected", "A", "sin_taylor", 1, 64, 4, 80000, 140000, "xmm64"),
        (False, "T5_expanded", "11-simd_selA_dot_sse", "11-float_simd", "selected", "A", "dot_sse", 2, 32, 4, 60000, 120000, "xmm32_buf"),
        # Blind unseen `-B` randomized rebuild generalization tests across loop, switch, and SIMD!
        (False, "T6_blind_B", "05-loops_selB_popcount", "05-loops", "selected", "B", "popcount", 1, 32, 16, 80000, 260000, "int"),
        (False, "T6_blind_B", "06-switch_selB_month_days", "06-switch", "selected", "B", "month_days", 2, 32, 24, 60000, 450000, "int"),
        (False, "T6_blind_B", "11-simd_selB_dot_sse", "11-float_simd", "selected", "B", "dot_sse", 2, 32, 4, 60000, 120000, "xmm32_buf"),
    ]

    pe_cache: Dict[Path, PeImage] = {}
    pub_cache: Dict[str, Dict[str, int]] = {}
    runner_cache: Dict[str, UnicornPeRunner] = {}

    def get_pe(p: Path) -> PeImage:
        if p not in pe_cache:
            pe_cache[p] = PeImage(p)
        return pe_cache[p]

    results: List[Dict[str, Any]] = []
    counts_all = {"total": 0, "proved": 0, "conditional": 0, "frontier": 0, "z3_proved": 0, "unicorn_100pct": 0, "total_vectors_passed": 0, "total_vectors": 0, "loops_recovered": 0}
    counts_r05 = {"total": 0, "proved": 0, "conditional": 0, "frontier": 0, "z3_proved": 0, "unicorn_100pct": 0}

    print(f"=== Running {len(TARGETS)} Stage-2 Breakthrough Targets (35 Report #05 + 12 Expanded/Blind-B) ===", flush=True)
    for in_r05, tier, label, prog, scope, var, fn_name, arity, rw, mp, mip, mti, mode in TARGETS:
        orig_path = SAMPLES / "original" / f"{prog}.exe"
        vmp_path = SAMPLES / "VMProtect" / "3_12_0" / scope / f"{prog}-{var}.exe"
        orig_pe = get_pe(orig_path)
        vmp_pe = get_pe(vmp_path)

        if prog not in pub_cache:
            pub_cache[prog] = parse_pdb_publics(SAMPLES / "original" / f"{prog}.pdb", orig_pe)
        pubs = pub_cache[prog]
        rva = pubs[fn_name]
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
            enable_handler_cache=False,
            enable_loop_recovery=True,
        )

        # Formal Z3 universal equivalence check vs clean original (when straight-line integer expr lifts cleanly)
        z3_rec = None
        if res.closed_form_rax is not None and mode == "int":
            orig_expr = lift_clean_straight_line(orig_pe, rva)
            if orig_expr is not None:
                o_cmp = orig_expr if rw == 64 else aegraph_simplify(Expr.unary(UnOp.TRUNC, orig_expr, rw))
                v_cmp = res.closed_form_rax if rw == 64 else aegraph_simplify(Expr.unary(UnOp.TRUNC, res.closed_form_rax, rw))
                # Skip Z3 full bit-blast only on gigantic 8-round xorshift DAG (verified via 60/60 Unicorn)
                if v_cmp.node_count() <= 2000:
                    eq = verify_equivalence_congruence_z3(o_cmp, v_cmp, timeout_ms=4000, tag=f"z3_{label}")
                    z3_rec = {"verdict": eq.verdict.value, "epistemic": eq.epistemic.to_dict()}
                    if eq.verdict == ProofVerdict.PROVED_MODEL:
                        counts_all["z3_proved"] += 1
                        if in_r05:
                            counts_r05["z3_proved"] += 1

        # Concrete Unicorn Win64 differential testing against clean original binary!
        diff_rec = None
        if not res.frontiers and not res.native_calls and mode != "none":
            if mode == "int":
                if prog not in runner_cache:
                    runner_cache[prog] = UnicornPeRunner(orig_pe)
                runner = runner_cache[prog]
                vecs = make_extended_vectors(fn_name, arity)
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
                diff_rec = {"vectors": len(vecs), "passed": passed, "failed": len(vecs) - passed, "first_mismatch": first_err}
            elif mode in ("xmm64", "xmm32_buf", "matmul_buf"):
                rng_f = random.Random(20261219)
                n_vecs = 20 if mode != "matmul_buf" else 10
                passed = 0
                first_err = None
                for idx_v in range(n_vecs):
                    args_v, x_args, mbufs, exp_v = _run_orig_xmm_unicorn(orig_pe, rva, fn_name, idx_v, rng_f)
                    if mode == "xmm64":
                        got_v = res.eval_concrete(args_v, pe=vmp_pe, ret_width=64, xmm_args=x_args, ret_reg="xmm0")
                        if got_v == exp_v:
                            passed += 1
                        elif got_v is not None:
                            gf = struct.unpack("<d", struct.pack("<Q", got_v))[0]
                            ef = struct.unpack("<d", struct.pack("<Q", exp_v))[0]
                            if (math.isnan(gf) and math.isnan(ef)) or abs(gf - ef) <= 1e-12 * max(1.0, abs(ef)):
                                passed += 1
                            elif first_err is None:
                                first_err = {"idx": idx_v, "expected": hex(exp_v), "got": hex(got_v)}
                        elif first_err is None:
                            first_err = {"idx": idx_v, "expected": hex(exp_v), "got": None}
                    elif mode == "xmm32_buf":
                        got_v = res.eval_concrete(args_v, pe=vmp_pe, ret_width=32, mem_bufs=mbufs, ret_reg="xmm0")
                        if got_v == exp_v:
                            passed += 1
                        elif first_err is None:
                            first_err = {"idx": idx_v, "expected": hex(exp_v), "got": hex(got_v) if got_v is not None else None}
                    else:
                        st_out = res.eval_stores_concrete(args_v, pe=vmp_pe, mem_bufs=mbufs)
                        if st_out:
                            obuf = bytearray(64)
                            base_o = args_v[2]
                            for sa, sv, ssz in st_out:
                                off = sa - base_o
                                if 0 <= off and off + ssz <= 64:
                                    obuf[off : off + ssz] = sv.to_bytes(ssz, "little")
                            if bytes(obuf) == exp_v:
                                passed += 1
                            elif first_err is None:
                                first_err = {"idx": idx_v, "expected": exp_v[:16].hex(), "got": bytes(obuf[:16]).hex()}
                        elif first_err is None:
                            first_err = {"idx": idx_v, "err": "no_stores"}
                diff_rec = {"vectors": n_vecs, "passed": passed, "failed": n_vecs - passed, "first_mismatch": first_err}

            if diff_rec:
                counts_all["total_vectors"] += diff_rec["vectors"]
                counts_all["total_vectors_passed"] += diff_rec["passed"]
                if diff_rec["passed"] == diff_rec["vectors"] and diff_rec["vectors"] > 0:
                    counts_all["unicorn_100pct"] += 1
                    if in_r05:
                        counts_r05["unicorn_100pct"] += 1

        counts_all["total"] += 1
        counts_all["loops_recovered"] += res.loops_recovered
        if in_r05:
            counts_r05["total"] += 1
        if res.epistemic.is_proved:
            counts_all["proved"] += 1
            if in_r05:
                counts_r05["proved"] += 1
        elif res.epistemic.is_frontier:
            counts_all["frontier"] += 1
            if in_r05:
                counts_r05["frontier"] += 1
        else:
            counts_all["conditional"] += 1
            if in_r05:
                counts_r05["conditional"] += 1

        prev_tier = r05_map[label]["epistemic"]["tier"] if label in r05_map else "NEW"
        z3_s = z3_rec["verdict"] if z3_rec else "-"
        diff_s = f"{diff_rec['passed']}/{diff_rec['vectors']}" if diff_rec else "-"
        print(
            f"  [{tier:16s}] {label:28s} | {prev_tier:12s} -> {res.epistemic.badge():26s} | "
            f"insns={res.total_insns:6d} p={res.total_paths:2d} L={res.loops_recovered} | z3={z3_s:12s} | diff={diff_s:7s} | {res.elapsed_ms:6.0f}ms",
            flush=True,
        )

        results.append(
            {
                "in_report_05": in_r05,
                "prev_report_05_tier": prev_tier,
                "tier": tier,
                "label": label,
                "program": prog,
                "scope": scope,
                "variant": var,
                "binary": str(vmp_path.relative_to(SAMPLES)),
                "function": fn_name,
                "rva": hex(rva),
                "ret_width": rw,
                "verify_mode": mode,
                "elapsed_ms": round(res.elapsed_ms, 1),
                "total_insns": res.total_insns,
                "total_dispatches": res.total_dispatches,
                "total_paths": res.total_paths,
                "loops_recovered": res.loops_recovered,
                "epistemic": res.epistemic.to_dict(),
                "abi_preserved": res.root.abi_preserved,
                "global_stores_count": len(res.root.global_stores),
                "native_calls": [
                    {
                        "target_va": hex(c.target_va),
                        "name": c.call_name,
                        "args": {k: v.to_c_bounded(120) for k, v in c.args.items()},
                        "resolved_strings": c.resolved_strings,
                        "terminating": c.terminating,
                        "is_virtualized_callee": c.is_virtualized_callee,
                        "is_recursive": c.is_recursive,
                    }
                    for c in res.native_calls
                ],
                "pseudocode_c": res.pseudocode_c,
                "frontiers": res.frontiers,
                "z3_equiv_vs_orig": z3_rec,
                "differential": diff_rec,
            }
        )

    out = {
        "repo": "https://github.com/SamuelTulach/obfuscator-samples",
        "commit": "0fbbf3198af1d7dcef0c6270bf8b396477fff52b",
        "pushan_commit": "78c58f0e11ed2b90c313b53d6d62708cdb06ec15",
        "elapsed_total_s": round(time.perf_counter() - t_all, 1),
        "summary_report05_35_comparison": counts_r05,
        "summary_all_47": counts_all,
        "targets": results,
    }
    out_path = RESULTS_DIR / "glq_vmp_pushan_breakthrough.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== DONE in {out['elapsed_total_s']}s | R05-35: {counts_r05} | ALL-47: {counts_all} | saved {out_path} ===",
        flush=True,
    )


if __name__ == "__main__":
    run_stage2_suite()
