"""Experiment A Runner: Rigorous evaluation of GLQ (`ReadableV2`, `--audit`, `--invcc`, `dispatch`)
and GLQ-modeled symbolic lifting/Z3 verification on Case 0 (`orig`, `mut`, `virt`, `ultra`).

All results are written to `F:\\0-工具集\\vmp研究\\poc\\results\\exp_a_mutation.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

from iced_x86 import Decoder, Formatter, FormatterSyntax

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.glq_bridge import DEFAULT_GLQ_DEBUG, GlqBridge
from glq_vmp.pe_loader import PeImage
from glq_vmp.mutation_eval import _extract_glq_metrics


SAMPLES_DIR = Path(r"F:\0-工具集\vmp研究\samples\case0_micro")
RESULTS_DIR = Path(r"F:\0-工具集\vmp研究\poc\results")

TARGETS = [
    ("fn_arith_mba",   0x1490, 0x4E63A, 0x16183, 0x2072C),
    ("fn_branch_loop", 0x1520, 0x4E161, 0x11608, 0x19030),
    ("fn_switch",      0x15C0, 0x521DA, 0x1FAC8, 0x1F050),
    ("fn_mem_struct",  0x1700, 0x523FB, 0x11325, 0x2259D),
    ("fn_call_chain",  0x1800, 0x51243, 0x12444, 0x164B8),
]


def inspect_mut_mnemonics(mut_pe: PeImage) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, _, mut_rva, _, _ in TARGETS:
        pd = mut_pe.pdata_for_rva(mut_rva)
        if not pd:
            out[name] = {"pdata": None}
            continue
        size = pd.end_rva - pd.begin_rva
        code = mut_pe.read_rva(pd.begin_rva, size)
        dec = Decoder(64, code, ip=mut_pe.rva_to_va(pd.begin_rva))
        mnems: Dict[str, int] = {}
        total = 0
        for ins in dec:
            total += 1
            k = str(ins.mnemonic)
            mnems[k] = mnems.get(k, 0) + 1
        out[name] = {
            "pdata": {"begin": hex(pd.begin_rva), "end": hex(pd.end_rva), "bytes": size},
            "insn_count": total,
            "mnemonics": dict(sorted(mnems.items())),
        }
    return out


def run_glq_case(bridge: GlqBridge, binary: Path, rva: int, profile: str, invcc: bool) -> Dict[str, Any]:
    r_json = bridge.decompile(binary, f"0x{rva:x}", profile=profile, invcc=invcc, json_out=True)
    r_txt = bridge.decompile(binary, f"0x{rva:x}", profile=profile, invcc=invcc, json_out=False)
    data = r_json.parsed_json or {}
    # Extract exact fields from GLQ JSON schema
    fn_info = data.get("function", {}) if isinstance(data.get("function"), dict) else {}
    cfg = data.get("cfg", {}) if isinstance(data.get("cfg"), dict) else {}
    ssa = data.get("ssa", {}) if isinstance(data.get("ssa"), dict) else {}
    sq = data.get("structured_quality", {}) if isinstance(data.get("structured_quality"), dict) else {}
    reasons = data.get("reasons", [])
    if not isinstance(reasons, list):
        reasons = []
    # Also check nested artifact if present
    art = data.get("artifact", data) if isinstance(data.get("artifact"), dict) else data
    status = art.get("status", data.get("status", "error" if r_json.returncode != 0 else "unknown"))
    if isinstance(art.get("cfg"), dict):
        cfg = art["cfg"]
    if isinstance(art.get("ssa"), dict):
        ssa = art["ssa"]
    if isinstance(art.get("structured_quality"), dict):
        sq = art["structured_quality"]
    if isinstance(art.get("reasons"), list):
        reasons = art["reasons"]

    lines = [ln for ln in r_txt.stdout.splitlines() if ln.strip()]
    return {
        "rva": hex(rva),
        "profile": profile,
        "invcc": invcc,
        "rc_json": r_json.returncode,
        "rc_txt": r_txt.returncode,
        "elapsed_ms": round(r_json.elapsed_ms, 1),
        "status": status,
        "json_top_keys": sorted(list(data.keys()))[:20],
        "cfg": cfg,
        "ssa": ssa,
        "structured_quality": sq,
        "reasons_count": len(reasons),
        "reasons_sample": [str(x)[:160] for x in reasons[:5]],
        "stderr_head": (r_json.stderr or r_txt.stderr)[:240],
        "pseudocode_lines": len(lines),
        "pseudocode": r_txt.stdout[:4000],
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bridge = GlqBridge(DEFAULT_GLQ_DEBUG, timeout_s=120)

    orig_path = SAMPLES_DIR / "case0_orig.exe"
    mut_path = SAMPLES_DIR / "case0_mut.exe"
    virt_path = SAMPLES_DIR / "case0_virt.exe"
    ultra_path = SAMPLES_DIR / "case0_ultra.exe"

    orig_pe = PeImage(orig_path)
    mut_pe = PeImage(mut_path)

    report: Dict[str, Any] = {
        "glq_exe": str(DEFAULT_GLQ_DEBUG),
        "mut_mnemonics": inspect_mut_mnemonics(mut_pe),
        "functions": {},
        "dispatch_tests": {},
    }

    for name, orig_rva, mut_rva, virt_rva, ultra_rva in TARGETS:
        print(f"Evaluating {name}...")
        fn_res: Dict[str, Any] = {}
        fn_res["orig_v2"] = run_glq_case(bridge, orig_path, orig_rva, "readable_v2", False)
        fn_res["orig_v2_invcc"] = run_glq_case(bridge, orig_path, orig_rva, "readable_v2", True)
        fn_res["mut_stub_v2"] = run_glq_case(bridge, mut_path, orig_rva, "readable_v2", False)
        fn_res["mut_body_v2"] = run_glq_case(bridge, mut_path, mut_rva, "readable_v2", False)
        fn_res["mut_body_audit"] = run_glq_case(bridge, mut_path, mut_rva, "audit", False)
        fn_res["mut_body_invcc"] = run_glq_case(bridge, mut_path, mut_rva, "readable_v2", True)
        fn_res["virt_stub_v2"] = run_glq_case(bridge, virt_path, orig_rva, "readable_v2", False)
        fn_res["virt_body_v2"] = run_glq_case(bridge, virt_path, virt_rva, "readable_v2", False)
        fn_res["ultra_body_v2"] = run_glq_case(bridge, ultra_path, ultra_rva, "readable_v2", False)
        report["functions"][name] = fn_res

        print(
            f"  {name}: orig={fn_res['orig_v2']['status']}({fn_res['orig_v2']['pseudocode_lines']}L) | "
            f"mut_stub={fn_res['mut_stub_v2']['status']}({fn_res['mut_stub_v2']['pseudocode_lines']}L) | "
            f"mut_body_v2={fn_res['mut_body_v2']['status']}({fn_res['mut_body_v2']['pseudocode_lines']}L) | "
            f"mut_body_invcc={fn_res['mut_body_invcc']['status']}({fn_res['mut_body_invcc']['pseudocode_lines']}L) | "
            f"virt_body={fn_res['virt_body_v2']['status']} | ultra_body={fn_res['ultra_body_v2']['status']}"
        )

    # Also test `glq dispatch` on orig fn_switch vs mut fn_switch vs virt fn_arith_mba & VM_ENTRY (0x4aaca)
    for label, path, target in [
        ("orig_fn_switch", orig_path, "0x15c0"),
        ("mut_fn_switch_body", mut_path, "0x521da"),
        ("virt_fn_arith_body", virt_path, "0x16183"),
        ("virt_vm_entry_4aaca", virt_path, "0x4aaca"),
    ]:
        d = bridge.dispatch(path, target, fmt="json")
        report["dispatch_tests"][label] = {
            "rc": d.returncode,
            "elapsed_ms": round(d.elapsed_ms, 1),
            "stdout_head": d.stdout[:1200],
            "stderr_head": d.stderr[:400],
        }

    out_path = RESULTS_DIR / "exp_a_mutation.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Experiment A report to {out_path}")


if __name__ == "__main__":
    main()
