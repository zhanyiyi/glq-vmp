"""Phase A: Blind Out-of-the-Box Baseline across ALL 81 VMP 3.12 selected binaries
(27 programs x A/B/C) + representative `full/` builds + `glq.exe` baseline.

Runs BEFORE any commercial VMP 3.12 upgrades are made to `glq_vmp/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.glq_bridge import DEFAULT_GLQ_DEBUG, GlqBridge
from glq_vmp.pdb_symbols import (
    match_selected_functions,
    parse_pdb_publics,
    parse_vmp_readme_selected,
)
from glq_vmp.pe_loader import PeImage
from glq_vmp.vmp_cfg_devirt import discover_vm

REPO = Path(r"F:\0-工具集\vmp研究\samples\obfuscator-samples")
SAMPLES = REPO / "samples"
RESULTS_DIR = Path(r"F:\0-工具集\vmp研究\poc\results")
STD_SECS = {".text", ".rdata", ".data", ".pdata", ".rsrc", ".reloc", ".tls", "_RDATA"}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sel_map = parse_vmp_readme_selected(SAMPLES / "VMProtect" / "README.txt")

    inv = []
    blind_pass = 0
    blind_total = 0
    total_selected_binaries = 0

    for prog, fns in sorted(sel_map.items()):
        orig_pe = PeImage(SAMPLES / "original" / f"{prog}.exe")
        pubs = parse_pdb_publics(SAMPLES / "original" / f"{prog}.pdb", orig_pe)
        matched = match_selected_functions(fns, pubs)

        variants: Dict[str, Any] = {}
        for suf in ("A", "B", "C"):
            p = SAMPLES / "VMProtect" / "3_12_0" / "selected" / f"{prog}-{suf}.exe"
            total_selected_binaries += 1
            vpe = PeImage(p)
            vmp_secs = [s for s in vpe.sections if s.name not in STD_SECS]
            vsec = vmp_secs[0] if vmp_secs else None

            # Test unmodified discover_vm on ALL matched functions on -A and first 2 on -B/-C
            test_items = list(matched.items()) if suf == "A" else list(matched.items())[:2]
            fn_res: Dict[str, Any] = {}
            for fn, rva in test_items:
                blind_total += 1
                vm, err = discover_vm(vpe, rva)
                if vm is not None:
                    blind_pass += 1
                    fn_res[fn] = {"rva": hex(rva), "discover": "OK", "vm_entry": hex(vm.vm_entry_va)}
                else:
                    fn_res[fn] = {
                        "rva": hex(rva),
                        "discover": "FAIL",
                        "reason": err.detail if err else "unknown",
                    }
            variants[suf] = {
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
                "blind_fns": fn_res,
            }

        va = variants["A"]
        vs = va["vmp_sec"]
        sec_str = f"{vs['name']!r} ({vs['raw_size']//1024}KB H={vs['entropy']})" if vs else "NONE"
        print(
            f"{prog:22s}: matched={len(matched):2d}/{len(fns):2d} | -A sec={sec_str:24s} "
            f"pdata={len(orig_pe.pdata):3d}->{va['pdata']:3d} ep_same={va['ep_same_as_orig']}",
            flush=True,
        )
        inv.append(
            {
                "program": prog,
                "orig_size": orig_pe.path.stat().st_size,
                "orig_ep": hex(orig_pe.entry_rva),
                "orig_pdata": len(orig_pe.pdata),
                "selected_count": len(fns),
                "pdb_matched": len(matched),
                "matched_rvas": {k: hex(v) for k, v in matched.items()},
                "variants": variants,
            }
        )

    print(
        f"\n=== PHASE A BLIND BASELINE: {blind_pass}/{blind_total} functions discovered "
        f"across {total_selected_binaries} VMP 3.12 selected binaries ===",
        flush=True,
    )

    # Quick glq.exe baseline on representative targets
    bridge = GlqBridge(DEFAULT_GLQ_DEBUG, timeout_s=30)
    glq_tests: Dict[str, Any] = {}
    for label, rel, rva in [
        ("01-arith_orig_entry", r"original\01-arithmetic.exe", "0x13a0"),
        ("01-arith_orig_op_sub", r"original\01-arithmetic.exe", "0x1010"),
        ("01-arith_vmpA_op_sub", r"VMProtect\3_12_0\selected\01-arithmetic-A.exe", "0x1010"),
        ("02-const_vmpA_scramble", r"VMProtect\3_12_0\selected\02-constants-A.exe", "0x1090"),
        ("05-loops_vmpA_collatz", r"VMProtect\3_12_0\selected\05-loops-A.exe", "0x12e0"),
        ("06-switch_vmpA_apply_op", r"VMProtect\3_12_0\selected\06-switch-A.exe", "0x11b0"),
        ("08-crackme_vmpA_check_license", r"VMProtect\3_12_0\selected\08-crackme-A.exe", "0x1250"),
    ]:
        r = bridge.decompile(SAMPLES / rel, rva, profile="readable_v2", json_out=True)
        d = bridge.dispatch(SAMPLES / rel, rva, fmt="json")
        status = (r.parsed_json or {}).get("status", "error" if r.returncode != 0 else "ok")
        glq_tests[label] = {
            "rva": rva,
            "decompile_rc": r.returncode,
            "decompile_status": status,
            "decompile_ms": round(r.elapsed_ms, 1),
            "decompile_err": (r.stderr or r.stdout)[:240],
            "dispatch_rc": d.returncode,
            "dispatch_out": (d.stdout or d.stderr)[:240],
        }
        print(
            f"  glq {label:32s}: dec_rc={r.returncode} status={status} ({r.elapsed_ms:.0f}ms) | disp_rc={d.returncode}",
            flush=True,
        )

    out = {
        "commit": "0fbbf3198af1d7dcef0c6270bf8b396477fff52b",
        "selected_binaries_audited": total_selected_binaries,
        "blind_pass": blind_pass,
        "blind_total": blind_total,
        "programs": inv,
        "glq_baseline": glq_tests,
    }
    out_path = RESULTS_DIR / "obf_phase_a_blind.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
