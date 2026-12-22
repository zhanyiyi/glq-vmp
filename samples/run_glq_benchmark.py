#!/usr/bin/env python3
"""Run comprehensive GLQ empirical comparisons (release v54 + debug v55, read/audit/decompile/invcc/dispatch)."""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
from pathlib import Path

GLQ_REL = r"F:\0-工具集\ghidra-small\GLQ\target\release\glq.exe"
GLQ_DBG = r"F:\0-工具集\ghidra-small\GLQ\target\debug\glq.exe"
TMP_DIR = r"F:\0-工具集\vmp研究\samples\_tmp"


def make_env():
    env = os.environ.copy()
    env["TEMP"] = TMP_DIR
    env["TMP"] = TMP_DIR
    return env


def parse_decompile_json(stdout_text: str):
    d = json.loads(stdout_text)
    art = d.get("artifact", {})
    cfg = art.get("cfg", {})
    ssa = art.get("ssa", {})
    sq = art.get("structured_quality", {})
    vf = art.get("value_folding", {})
    cv = art.get("canon_validation", {})
    ic = art.get("input_capture", {})
    fn = art.get("function", {})
    sv = art.get("structured_view", {})
    return {
        "engine_version": d.get("engine_version"),
        "status": art.get("status"),
        "provenance": fn.get("provenance"),
        "entry_rva": hex(fn["entry_rva"]) if isinstance(fn.get("entry_rva"), int) else fn.get("entry_rva"),
        "ranges_count": len(fn.get("ranges", [])),
        "code_bytes": ic.get("code_bytes"),
        "reasons": art.get("reasons", []),
        "cfg_status": cfg.get("status"),
        "cfg_blocks": cfg.get("blocks"),
        "cfg_edges": cfg.get("edges"),
        "unresolved_edges": len(cfg.get("unresolved", [])),
        "external_transfers": len(cfg.get("external_transfers", [])),
        "rfop_count": len(art.get("ir", [])),
        "ssa_built": ssa.get("built"),
        "ssa_scope": ssa.get("scope"),
        "ssa_phi_count": ssa.get("phi_count"),
        "value_folds": len(vf.get("folds", [])) if isinstance(vf, dict) else 0,
        "canon_checked": cv.get("checked_count") if isinstance(cv, dict) else 0,
        "residual_goto_regions": sq.get("residual_goto_regions") if isinstance(sq, dict) else None,
        "switch_regions": sq.get("switch_regions") if isinstance(sq, dict) else None,
        "virtualized_edge_count": sq.get("virtualized_edge_count") if isinstance(sq, dict) else None,
        "structured_truncated": sv.get("truncated") if isinstance(sv, dict) else None,
        "structured_lines": len(sv.get("text", "").splitlines()) if isinstance(sv, dict) else 0,
        "diagnostics": art.get("diagnostics", [])[:6],
    }


def eval_target(glq_exe: str, binary: str, target: str, run_invcc: bool = False, timeout_s: int = 90):
    env = make_env()
    res = {"target": target, "glq_bin": Path(glq_exe).parent.name}

    # 1. decompile --json-compact --omit-spans --no-cache
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [glq_exe, "decompile", binary, target, "--json-compact", "--omit-spans", "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace", env=env
        )
        res["decompile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        res["decompile_rc"] = p.returncode
        if p.stderr.strip():
            res["decompile_stderr"] = p.stderr.strip()[:300]
        try:
            d_raw = json.loads(p.stdout)
            if "artifact" in d_raw:
                res["decompile"] = parse_decompile_json(p.stdout)
            else:
                res["decompile_envelope"] = {
                    "execution": d_raw.get("execution"),
                    "coverage": d_raw.get("coverage"),
                }
        except Exception as e:
            res["decompile_error"] = f"{e}: {(p.stderr or p.stdout)[:300]}"
    except subprocess.TimeoutExpired:
        res["decompile_timeout"] = True

    # 2. decompile --invcc --json-compact --omit-spans --no-cache
    if run_invcc:
        t0 = time.perf_counter()
        try:
            pi = subprocess.run(
                [glq_exe, "decompile", binary, target, "--invcc", "--json-compact", "--omit-spans", "--no-cache"],
                capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace", env=env
            )
            res["invcc_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            res["invcc_rc"] = pi.returncode
            try:
                res["invcc"] = parse_decompile_json(pi.stdout)
            except Exception as e:
                res["invcc_error"] = f"{e}: {(pi.stderr or pi.stdout)[:300]}"
        except subprocess.TimeoutExpired:
            res["invcc_timeout"] = True

    # 3. read (default) --summary --no-cache
    try:
        r = subprocess.run(
            [glq_exe, "read", binary, target, "--summary", "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace", env=env
        )
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        res["read_rc"] = r.returncode
        res["read_header"] = lines[0] if lines else ""
        res["read_meta"] = lines[1] if len(lines) > 1 else ""
        res["read_fallback_audit"] = ("profile: audit" in r.stdout.lower() or "lightweight" in r.stdout.lower() or "oversized" in r.stdout.lower())
    except subprocess.TimeoutExpired:
        res["read_timeout"] = True

    # 4. read --audit --summary --no-cache
    try:
        ra = subprocess.run(
            [glq_exe, "read", binary, target, "--audit", "--summary", "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace", env=env
        )
        lines = [ln for ln in ra.stdout.splitlines() if ln.strip()]
        res["read_audit_rc"] = ra.returncode
        res["read_audit_header"] = lines[0] if lines else ""
        res["read_audit_meta"] = lines[1] if len(lines) > 1 else ""
    except subprocess.TimeoutExpired:
        res["read_audit_timeout"] = True

    # 5. dispatch --no-cache
    try:
        dp = subprocess.run(
            [glq_exe, "dispatch", binary, target, "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace", env=env
        )
        res["dispatch_rc"] = dp.returncode
        switches = len(re.findall(r"\|\s*`switch`\s*\|", dp.stdout))
        vm_rows = len(re.findall(r"\|\s*`vm[^`]*`\s*\|", dp.stdout, re.IGNORECASE))
        has_vm_hdr = bool(re.search(r"vm_table|vm opcode|bytecode vm|vm_dispatch", dp.stdout, re.IGNORECASE))
        # Distinguish table header ("Bytecode VM ISA Matrix") from actual VM rows
        res["dispatch_switch_rows"] = switches
        res["dispatch_vm_rows"] = vm_rows
        res["dispatch_vm_triggered"] = vm_rows > 0
        res["dispatch_head"] = "\n".join(dp.stdout.splitlines()[:8])
    except subprocess.TimeoutExpired:
        res["dispatch_timeout"] = True

    return res


def run_peek(glq_exe: str, binary: str, timeout_s: int = 60):
    env = make_env()
    try:
        p = subprocess.run(
            [glq_exe, "peek", binary, "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace", env=env
        )
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        pdata_m = re.search(r"Functions \(\.pdata\):\s*(\d+)", p.stdout)
        exports_m = re.search(r"Exports:\s*(.+)", p.stdout)
        return {
            "rc": p.returncode,
            "header": lines[0] if lines else "",
            "summary": lines[1] if len(lines) > 1 else "",
            "pdata_funcs": int(pdata_m.group(1)) if pdata_m else None,
            "exports": exports_m.group(1).strip() if exports_m else None,
        }
    except subprocess.TimeoutExpired:
        return {"timeout": True}


def eval_entry(entry):
    label = entry["label"]
    binary = entry["binary"]
    glq_mode = entry.get("glq", "release")
    glq_exe = GLQ_DBG if glq_mode == "debug" else GLQ_REL
    run_invcc = entry.get("invcc", False)
    timeout_s = entry.get("timeout_s", 75)
    print(f"==> [{glq_mode}] {label} ({Path(binary).name})", flush=True)
    item = {
        "binary": binary,
        "glq_exe": glq_exe,
        "peek": run_peek(glq_exe, binary, timeout_s=timeout_s),
        "targets": {},
    }
    for t in entry["targets"]:
        tname = t["name"]
        taddr = t["target"]
        t_invcc = t.get("invcc", run_invcc)
        print(f"    [{label}] target {tname} ({taddr})...", flush=True)
        item["targets"][tname] = eval_target(glq_exe, binary, taddr, run_invcc=t_invcc, timeout_s=timeout_s)
    print(f"<== DONE {label}", flush=True)
    return label, item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON spec file listing binaries and targets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    results = {}
    if args.workers <= 1:
        for entry in spec:
            label, item = eval_entry(entry)
            results[label] = item
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(eval_entry, entry) for entry in spec]
            for fut in concurrent.futures.as_completed(futs):
                label, item = fut.result()
                results[label] = item
        # Preserve spec order
        results = {e["label"]: results[e["label"]] for e in spec}

    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
