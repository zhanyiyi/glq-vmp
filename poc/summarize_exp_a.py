"""Print structured summary of Experiment A (exp_a_mutation.json) + run GLQ-modeled
symbolic Z3 equivalence across Case 0 orig vs mut functions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glq_vmp.pe_loader import PeImage
from glq_vmp.simplify import _abstract_shared_heavy_ops, simplify_verified, verify_equivalence_z3
from glq_vmp.x64_lifter import lift_straight_block


def main() -> None:
    d = json.loads(Path(r"F:\0-工具集\vmp研究\poc\results\exp_a_mutation.json").read_text(encoding="utf-8"))
    print("=== EXPERIMENT A: GLQ DECOMPILE TABLE (target/debug/glq.exe v118/v55) ===")
    for fn, runs in d["functions"].items():
        print(f"\n[{fn}]")
        for mode in ["orig_v2", "orig_v2_invcc", "mut_stub_v2", "mut_body_v2", "mut_body_audit", "mut_body_invcc", "virt_stub_v2", "virt_body_v2", "ultra_body_v2"]:
            x = runs[mode]
            cfg = x.get("cfg") or {}
            ssa = x.get("ssa") or {}
            sq = x.get("structured_quality") or {}
            rva = x["rva"]
            status = x["status"]
            lines = x["pseudocode_lines"]
            ms = x["elapsed_ms"]
            bbs = cfg.get("blocks")
            edges = cfg.get("edges")
            cfg_st = cfg.get("status")
            vedges = sq.get("virtualized_edge_count")
            rgoto = sq.get("residual_goto_regions")
            rfops = ssa.get("rfop_count") or ssa.get("ops")
            print(f"  {mode:15s} | {rva:7s} | {status:19s} | {lines:3d}L | {ms:6.1f}ms | BBs={str(bbs):3s} E={str(edges):3s} cfg={str(cfg_st):7s} vEdge={str(vedges):2s} goto={str(rgoto):2s} ssa_keys={list(ssa.keys())[:4]}")

    print("\n=== DISPATCH RESULTS ===")
    for k, v in d["dispatch_tests"].items():
        out = json.loads(v["stdout_head"]) if v["stdout_head"].strip().endswith("}") else None
        print(f"  {k:22s}: rc={v['rc']} ms={v['elapsed_ms']} head={v['stdout_head'][:180]}")


if __name__ == "__main__":
    main()
