"""Experiment A harness: Evaluate GLQ & GLQ-inspired lifting on VMP Mutation vs Original."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .epistemic import EpistemicTier, ProofVerdict
from .expr_ir import Expr
from .glq_bridge import GlqBridge
from .pe_loader import PeImage, parse_map_symbols
from .simplify import simplify_verified, verify_equivalence_z3
from .x64_lifter import lift_straight_block, simplify_state_outputs


@dataclass
class GlqDecompileMetrics:
    mode: str
    returncode: int
    elapsed_ms: float
    status: str
    cfg_complete: Optional[bool]
    rfop_count: Optional[int]
    basic_blocks: Optional[int]
    unresolved_edges: Optional[int]
    residual_gotos: Optional[int]
    frontiers: List[str]
    pseudocode_lines: int
    pseudocode_preview: str


@dataclass
class MutationEvalRecord:
    function_name: str
    orig_rva: int
    mut_rva: int
    orig_has_pdata: bool
    mut_has_pdata: bool
    glq_orig_v2: GlqDecompileMetrics
    glq_mut_v2: GlqDecompileMetrics
    glq_mut_audit: GlqDecompileMetrics
    glq_mut_invcc: GlqDecompileMetrics
    lifter_orig_insns: int
    lifter_mut_insns: int
    lifter_mut_opaque_folds: int
    lifter_orig_expr_c: Optional[str]
    lifter_mut_raw_cost: Optional[int]
    lifter_mut_simplified_c: Optional[str]
    lifter_mut_simplified_cost: Optional[int]
    z3_equiv_verdict: str
    epistemic: Dict[str, Any]


def _extract_glq_metrics(mode: str, run) -> GlqDecompileMetrics:
    data = run.parsed_json or {}
    # Support both `glq decompile --json-compact` and `glq read --format json` shapes
    status = str(data.get("status") or data.get("decompile_status") or "unknown")
    cfg = data.get("cfg") if isinstance(data.get("cfg"), dict) else {}
    ssa = data.get("ssa") if isinstance(data.get("ssa"), dict) else {}
    sq = data.get("structured_quality") if isinstance(data.get("structured_quality"), dict) else {}
    facts = data.get("artifact_facts") if isinstance(data.get("artifact_facts"), dict) else {}

    cfg_complete = cfg.get("is_complete") if "is_complete" in cfg else facts.get("cfg_complete")
    rfop_count = (
        data.get("rfop_count")
        or ssa.get("rfop_count")
        or facts.get("rfop_count")
        or (data.get("function", {}) if isinstance(data.get("function"), dict) else {}).get("rfop_count")
    )
    basic_blocks = cfg.get("block_count") or facts.get("basic_blocks")
    unresolved_edges = cfg.get("unresolved_edges") or facts.get("unresolved_edges")
    residual_gotos = sq.get("residual_goto_regions") or facts.get("residual_goto_regions")

    raw_frontiers = data.get("frontiers") or data.get("partial_reasons") or []
    frontiers = [str(x) for x in raw_frontiers[:8]] if isinstance(raw_frontiers, list) else []

    code_text = ""
    if isinstance(data.get("pseudocode"), str):
        code_text = data["pseudocode"]
    elif isinstance(data.get("code"), str):
        code_text = data["code"]
    elif isinstance(data.get("view"), dict) and isinstance(data["view"].get("text"), str):
        code_text = data["view"]["text"]
    elif run.stdout and not run.parsed_json:
        code_text = run.stdout

    lines = [ln for ln in code_text.splitlines() if ln.strip()]
    preview = "\n".join(lines[:25])
    return GlqDecompileMetrics(
        mode=mode,
        returncode=run.returncode,
        elapsed_ms=round(run.elapsed_ms, 2),
        status=status if run.returncode == 0 else f"error(rc={run.returncode})",
        cfg_complete=cfg_complete,
        rfop_count=rfop_count,
        basic_blocks=basic_blocks,
        unresolved_edges=unresolved_edges,
        residual_gotos=residual_gotos,
        frontiers=frontiers,
        pseudocode_lines=len(lines),
        pseudocode_preview=preview,
    )


def evaluate_mutated_function(
    orig_pe: PeImage,
    mut_pe: PeImage,
    fn_name: str,
    orig_rva: int,
    mut_rva: int,
    bridge: Optional[GlqBridge] = None,
    return_width: int = 32,
) -> MutationEvalRecord:
    """Compare GLQ default/audit/invcc and GLQ-modeled symbolic lifting on orig vs mutated."""
    glq = bridge or GlqBridge()

    def _safe_decompile(pe: PeImage, rva: int, profile: str, invcc: bool, label: str) -> GlqDecompileMetrics:
        r_json = glq.decompile(pe.path, f"0x{rva:x}", profile=profile, invcc=invcc, json_out=True)
        m = _extract_glq_metrics(label, r_json)
        if m.pseudocode_lines == 0:
            r_txt = glq.decompile(pe.path, f"0x{rva:x}", profile=profile, invcc=invcc, json_out=False)
            lines = [ln for ln in r_txt.stdout.splitlines() if ln.strip()]
            m.pseudocode_lines = len(lines)
            m.pseudocode_preview = "\n".join(lines[:30])
        return m

    glq_orig_v2 = _safe_decompile(orig_pe, orig_rva, "readable_v2", False, "orig_readable_v2")
    glq_mut_v2 = _safe_decompile(mut_pe, mut_rva, "readable_v2", False, "mut_readable_v2")
    glq_mut_audit = _safe_decompile(mut_pe, mut_rva, "audit", False, "mut_audit")
    glq_mut_invcc = _safe_decompile(mut_pe, mut_rva, "readable_v2", True, "mut_readable_v2_invcc")

    # GLQ-modeled symbolic lifting & verified simplification on straight-line / opaque-branch functions
    def _mk_reader(pe: PeImage):
        def _read(va: int, sz: int) -> Optional[bytes]:
            if not pe.contains_va(va):
                return None
            rva = pe.va_to_rva(va)
            if rva + sz > pe.size_of_image:
                sz = pe.size_of_image - rva
            return pe.read_rva(rva, sz) if sz > 0 else None
        return _read

    orig_blk = lift_straight_block(_mk_reader(orig_pe), orig_pe.rva_to_va(orig_rva), max_insns=1024)
    mut_blk = lift_straight_block(_mk_reader(mut_pe), mut_pe.rva_to_va(mut_rva), max_insns=4096)

    orig_expr_c: Optional[str] = None
    mut_raw_cost: Optional[int] = None
    mut_simp_c: Optional[str] = None
    mut_simp_cost: Optional[int] = None
    verdict_str = "skipped_non_straightline"
    epistemic = EpistemicTier.candidate(500, f"terminators: orig={orig_blk.terminator}, mut={mut_blk.terminator}")

    if orig_blk.terminator == "ret" and mut_blk.terminator == "ret":
        orig_raw = orig_blk.state.regs["rax"]
        mut_raw = mut_blk.state.regs["rax"]
        if return_width < 64:
            from .expr_ir import UnOp
            orig_raw = Expr.unary(UnOp.TRUNC, orig_raw, return_width)
            mut_raw = Expr.unary(UnOp.TRUNC, mut_raw, return_width)
        orig_s = simplify_verified(orig_raw, verify=True, tag=f"{fn_name}_orig")
        mut_s = simplify_verified(mut_raw, verify=True, tag=f"{fn_name}_mut")
        orig_expr_c = orig_s.simplified.to_c()
        mut_raw_cost = mut_raw.cost()
        mut_simp_c = mut_s.simplified.to_c()
        mut_simp_cost = mut_s.simplified.cost()

        eq = verify_equivalence_z3(
            orig_s.simplified, mut_s.simplified, timeout_ms=5000, tag=f"{fn_name}_orig_vs_mut"
        )
        verdict_str = eq.verdict.value
        epistemic = EpistemicTier.weakest_all([orig_blk.epistemic, mut_blk.epistemic, orig_s.epistemic, mut_s.epistemic, eq.epistemic])

    return MutationEvalRecord(
        function_name=fn_name,
        orig_rva=orig_rva,
        mut_rva=mut_rva,
        orig_has_pdata=orig_pe.pdata_for_rva(orig_rva) is not None,
        mut_has_pdata=mut_pe.pdata_for_rva(mut_rva) is not None,
        glq_orig_v2=glq_orig_v2,
        glq_mut_v2=glq_mut_v2,
        glq_mut_audit=glq_mut_audit,
        glq_mut_invcc=glq_mut_invcc,
        lifter_orig_insns=len(orig_blk.state.trace_insns),
        lifter_mut_insns=len(mut_blk.state.trace_insns),
        lifter_mut_opaque_folds=mut_blk.state.opaque_folds,
        lifter_orig_expr_c=orig_expr_c,
        lifter_mut_raw_cost=mut_raw_cost,
        lifter_mut_simplified_c=mut_simp_c,
        lifter_mut_simplified_cost=mut_simp_cost,
        z3_equiv_verdict=verdict_str,
        epistemic=epistemic.to_dict(),
    )
