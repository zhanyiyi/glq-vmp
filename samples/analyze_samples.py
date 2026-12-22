#!/usr/bin/env python3
"""Reusable PE, runtime benchmark, LOC, and GLQ analysis harness for VMP research."""
import argparse
import collections
import ctypes
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import capstone
import pefile


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = collections.Counter(data)
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def count_c_loc(paths):
    """Count total, non-blank, and non-comment C/H lines."""
    total = 0
    nonblank = 0
    code = 0
    for p in paths:
        text = Path(p).read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total += len(lines)
        in_block = False
        for line in lines:
            s = line.strip()
            if s:
                nonblank += 1
            # Strip block/line comments conservatively for LOC counting
            out = []
            i = 0
            while i < len(s):
                if in_block:
                    end = s.find("*/", i)
                    if end == -1:
                        i = len(s)
                    else:
                        in_block = False
                        i = end + 2
                else:
                    if s.startswith("//", i):
                        break
                    elif s.startswith("/*", i):
                        in_block = True
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
            if "".join(out).strip():
                code += 1
    return {"total_lines": total, "nonblank_lines": nonblank, "code_loc": code}


def section_for_rva(pe: pefile.PE, rva: int) -> str:
    for s in pe.sections:
        start = s.VirtualAddress
        end = start + max(s.Misc_VirtualSize, s.SizeOfRawData)
        if start <= rva < end:
            return s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
    return "<none>"


def parse_pdata(pe: pefile.PE):
    """Return list of (begin_rva, end_rva, unwind_rva) from .pdata / Exception directory."""
    entries = []
    exc_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXCEPTION"]
    ]
    if exc_dir.VirtualAddress and exc_dir.Size:
        raw = pe.get_data(exc_dir.VirtualAddress, exc_dir.Size)
        for off in range(0, len(raw) - (len(raw) % 12), 12):
            b, e, u = struct.unpack_from("<III", raw, off)
            if b == 0 and e == 0:
                continue
            entries.append((b, e, u))
    return entries


def inspect_pe(path: str, target_names=None):
    p = Path(path)
    pe = pefile.PE(str(p), fast_load=False)
    image_base = pe.OPTIONAL_HEADER.ImageBase
    ep_rva = pe.OPTIONAL_HEADER.AddressOfEntryPoint
    sections = []
    for s in pe.sections:
        name = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
        raw = s.get_data()
        flags = []
        if s.Characteristics & 0x40000000:
            flags.append("R")
        if s.Characteristics & 0x80000000:
            flags.append("W")
        if s.Characteristics & 0x20000000:
            flags.append("X")
        sections.append({
            "name": name,
            "rva": s.VirtualAddress,
            "vsize": s.Misc_VirtualSize,
            "raw_size": s.SizeOfRawData,
            "entropy": round(shannon_entropy(raw), 4),
            "flags": "".join(flags),
        })

    # Imports
    import_dlls = []
    import_func_count = 0
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            dll = entry.dll.decode("ascii", errors="replace")
            funcs = [imp.name.decode("ascii", errors="replace") if imp.name else f"ord_{imp.ordinal}"
                     for imp in entry.imports]
            import_dlls.append({"dll": dll, "count": len(funcs)})
            import_func_count += len(funcs)

    # Exports
    exports = {}
    if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            if sym.name:
                exports[sym.name.decode("ascii", errors="replace")] = sym.address

    # .pdata
    pdata = parse_pdata(pe)

    # Disassemble stubs at target exports
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    targets_info = {}
    names = target_names if target_names else list(exports.keys())
    for name in names:
        rva = exports.get(name)
        if rva is None:
            continue
        sec = section_for_rva(pe, rva)
        pdata_hit = None
        for b, e, u in pdata:
            if b <= rva < e:
                pdata_hit = {"begin": hex(b), "end": hex(e), "size": e - b, "unwind": hex(u)}
                break
        try:
            code = pe.get_data(rva, 32)
        except Exception:
            code = b""
        insns = []
        direct_jump_target = None
        for idx, ins in enumerate(md.disasm(code, image_base + rva)):
            if idx >= 8:
                break
            insns.append(f"0x{ins.address - image_base:x}: {ins.mnemonic} {ins.op_str}".strip())
            if direct_jump_target is None and idx < 3 and ins.mnemonic in ("jmp", "call") and ins.op_str.startswith("0x"):
                try:
                    tva = int(ins.op_str, 16)
                    trva = tva - image_base
                    direct_jump_target = {
                        "rva": hex(trva),
                        "section": section_for_rva(pe, trva),
                    }
                except ValueError:
                    pass
        targets_info[name] = {
            "rva": hex(rva),
            "va": hex(image_base + rva),
            "section": sec,
            "pdata": pdata_hit,
            "first_bytes": code[:16].hex(),
            "stub_insns": insns,
            "first_branch_target": direct_jump_target,
        }

    file_bytes = p.read_bytes()
    pe.close()
    return {
        "file": p.name,
        "path": str(p),
        "file_size": len(file_bytes),
        "file_entropy": round(shannon_entropy(file_bytes), 4),
        "image_base": hex(image_base),
        "entry_point_rva": hex(ep_rva),
        "entry_point_section": section_for_rva(pe, ep_rva) if False else next(
            (s["name"] for s in sections if s["rva"] <= ep_rva < s["rva"] + max(s["vsize"], s["raw_size"])),
            "<none>",
        ),
        "num_sections": len(sections),
        "sections": sections,
        "import_dll_count": len(import_dlls),
        "import_func_count": import_func_count,
        "import_dlls": import_dlls,
        "export_count": len(exports),
        "pdata_count": len(pdata),
        "targets": targets_info,
    }


def _ack_vmp_demo_dialog():
    """Click OK on VMProtect Demo informational startup banner if present."""
    user32 = ctypes.windll.user32
    BM_CLICK = 0x00F5
    clicked = 0
    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(hwnd, _lp):
        nonlocal clicked
        if user32.IsWindowVisible(hwnd):
            has_demo = False
            ok_btn = None
            @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            def ccb(chwnd, _lp2):
                nonlocal has_demo, ok_btn
                cbuf = ctypes.create_unicode_buffer(512)
                user32.GetWindowTextW(chwnd, cbuf, 512)
                if "demo version of VMProtect" in cbuf.value:
                    has_demo = True
                if cbuf.value in ("OK", "确定"):
                    ok_btn = chwnd
                return True
            user32.EnumChildWindows(hwnd, ccb, 0)
            if has_demo and ok_btn:
                user32.PostMessageW(ok_btn, BM_CLICK, 0, 0)
                clicked += 1
        return True
    user32.EnumWindows(cb, 0)
    return clicked


def run_verify_and_bench(exe_path: str, bench_iters: int = 0, bench_runs: int = 3, timeout_s: int = 25):
    stop = threading.Event()
    demo_dialogs = [0]
    def watcher():
        while not stop.is_set():
            demo_dialogs[0] += _ack_vmp_demo_dialog()
            time.sleep(0.08)
    th = threading.Thread(target=watcher, daemon=True)
    th.start()
    try:
        r = subprocess.run([exe_path], capture_output=True, text=True, timeout=timeout_s)
        res = {
            "returncode": r.returncode,
            "stdout": r.stdout,
            "stderr": r.stderr,
        }
        if bench_iters > 0 and r.returncode == 0:
            samples_us = []
            raw_lines = []
            for _ in range(bench_runs):
                br = subprocess.run([exe_path, "--bench", str(bench_iters)],
                                    capture_output=True, text=True, timeout=max(timeout_s, 90))
                line = br.stdout.strip().splitlines()[-1] if br.stdout.strip() else ""
                raw_lines.append(line)
                m = re.search(r"avg_us=([0-9.]+)", line)
                if m:
                    samples_us.append(float(m.group(1)))
            res["bench_iters"] = bench_iters
            res["bench_samples_us"] = samples_us
            res["bench_median_us"] = round(statistics.median(samples_us), 4) if samples_us else None
            res["bench_mean_us"] = round(statistics.mean(samples_us), 4) if samples_us else None
            res["bench_raw"] = raw_lines
        res["demo_dialogs_acked"] = demo_dialogs[0]
        return res
    finally:
        stop.set()
        th.join(timeout=1.0)


def run_glq_on_target(glq_exe: str, binary_path: str, target: str, timeout_s: int = 60):
    out = {"target": target}
    # 1. decompile --json-compact --omit-spans --no-cache
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [glq_exe, "decompile", binary_path, target, "--json-compact", "--omit-spans", "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace"
        )
        out["decompile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["decompile_rc"] = p.returncode
        try:
            d = json.loads(p.stdout)
            art = d.get("artifact", {})
            cfg = art.get("cfg", {})
            ssa = art.get("ssa", {})
            sq = art.get("structured_quality", {})
            vf = art.get("value_folding", {})
            cv = art.get("canon_validation", {})
            ic = art.get("input_capture", {})
            fn = art.get("function", {})
            sv = art.get("structured_view", {})
            out["engine_version"] = d.get("engine_version")
            out["status"] = art.get("status")
            out["provenance"] = fn.get("provenance")
            out["entry_rva"] = hex(fn["entry_rva"]) if isinstance(fn.get("entry_rva"), int) else fn.get("entry_rva")
            out["ranges_count"] = len(fn.get("ranges", []))
            out["code_bytes"] = ic.get("code_bytes")
            out["reasons"] = art.get("reasons", [])
            out["cfg_status"] = cfg.get("status")
            out["cfg_blocks"] = cfg.get("blocks")
            out["cfg_edges"] = cfg.get("edges")
            out["unresolved_edges"] = len(cfg.get("unresolved", []))
            out["external_transfers"] = len(cfg.get("external_transfers", []))
            out["rfop_count"] = len(art.get("ir", []))
            out["ssa_built"] = ssa.get("built")
            out["ssa_scope"] = ssa.get("scope")
            out["ssa_phi_count"] = ssa.get("phi_count")
            out["value_folds"] = len(vf.get("folds", [])) if isinstance(vf, dict) else 0
            out["canon_checked"] = cv.get("checked_count") if isinstance(cv, dict) else 0
            out["residual_goto_regions"] = sq.get("residual_goto_regions") if isinstance(sq, dict) else None
            out["switch_regions"] = sq.get("switch_regions") if isinstance(sq, dict) else None
            out["virtualized_edge_count"] = sq.get("virtualized_edge_count") if isinstance(sq, dict) else None
            out["structured_truncated"] = sv.get("truncated") if isinstance(sv, dict) else None
            out["structured_lines"] = len(sv.get("text", "").splitlines()) if isinstance(sv, dict) else 0
            out["diagnostics"] = art.get("diagnostics", [])[:5]
        except Exception as e:
            out["json_parse_error"] = str(e)
            out["decompile_stderr"] = (p.stderr or p.stdout)[:400]
    except subprocess.TimeoutExpired:
        out["decompile_timeout"] = True

    # 2. read (default ReadableV2) --summary --no-cache
    try:
        r2 = subprocess.run(
            [glq_exe, "read", binary_path, target, "--summary", "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace"
        )
        first_line = next((ln for ln in r2.stdout.splitlines() if ln.strip()), "")
        out["read_v2_rc"] = r2.returncode
        out["read_v2_header"] = first_line
        out["read_v2_fallback_audit"] = ("Audit" in r2.stdout or "lightweight" in r2.stdout.lower() or "fallback" in r2.stdout.lower())
        out["read_v2_snippet"] = "\n".join(r2.stdout.splitlines()[:12])
    except subprocess.TimeoutExpired:
        out["read_v2_timeout"] = True

    # 3. read --audit --summary --no-cache
    try:
        ra = subprocess.run(
            [glq_exe, "read", binary_path, target, "--audit", "--summary", "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace"
        )
        first_line = next((ln for ln in ra.stdout.splitlines() if ln.strip()), "")
        out["read_audit_rc"] = ra.returncode
        out["read_audit_header"] = first_line
    except subprocess.TimeoutExpired:
        out["read_audit_timeout"] = True

    # 4. dispatch --no-cache
    try:
        dp = subprocess.run(
            [glq_exe, "dispatch", binary_path, target, "--no-cache"],
            capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace"
        )
        out["dispatch_rc"] = dp.returncode
        has_vm = ("vm" in dp.stdout.lower() and "opcode" in dp.stdout.lower() and "| `vm" in dp.stdout.lower()) or ("vm_table" in dp.stdout.lower())
        switches = len(re.findall(r"\|\s*`switch`\s*\|", dp.stdout))
        vm_rows = len(re.findall(r"\|\s*`vm[^`]*`\s*\|", dp.stdout, re.IGNORECASE))
        out["dispatch_switch_rows"] = switches
        out["dispatch_vm_rows"] = vm_rows
        out["dispatch_vm_triggered"] = has_vm or vm_rows > 0
        out["dispatch_snippet"] = "\n".join(dp.stdout.splitlines()[:15])
    except subprocess.TimeoutExpired:
        out["dispatch_timeout"] = True

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pe", "bench", "glq", "loc"])
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--targets", nargs="*", default=[])
    ap.add_argument("--bench-iters", type=int, default=0)
    ap.add_argument("--bench-runs", type=int, default=3)
    ap.add_argument("--glq", default=r"F:\0-工具集\ghidra-small\GLQ\target\release\glq.exe")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    result = {}
    if args.cmd == "loc":
        result = count_c_loc(args.files)
    elif args.cmd == "pe":
        for f in args.files:
            result[Path(f).name] = inspect_pe(f, args.targets or None)
    elif args.cmd == "bench":
        orig_stdout = None
        for i, f in enumerate(args.files):
            r = run_verify_and_bench(f, args.bench_iters, args.bench_runs)
            if i == 0:
                orig_stdout = r["stdout"]
                r["matches_orig"] = True
            else:
                r["matches_orig"] = (r["stdout"] == orig_stdout and r["returncode"] == 0)
            result[Path(f).name] = r
    elif args.cmd == "glq":
        for f in args.files:
            pk = subprocess.run([args.glq, "peek", f, "--no-cache"],
                                capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
            per_file = {
                "peek_rc": pk.returncode,
                "peek_header": next((ln for ln in pk.stdout.splitlines() if ln.strip()), ""),
                "targets": {},
            }
            for t in args.targets:
                per_file["targets"][t] = run_glq_on_target(args.glq, f, t)
            result[Path(f).name] = per_file

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
