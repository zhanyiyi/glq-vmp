#!/usr/bin/env python3
"""Aggregate all measured JSON artifacts (LOC, PE, bench, VMP timings, GLQ) for Report #01."""
import json
from pathlib import Path

BASE = Path(r"F:\0-工具集\vmp研究\samples")


def load(rel):
    return json.loads((BASE / rel).read_text(encoding="utf-8-sig"))


def fmt_pe_rows(pe_dict, bench_dict, timings_map):
    orig_key = next(iter(pe_dict.keys()))
    orig_size = pe_dict[orig_key]["file_size"]
    orig_us = bench_dict[orig_key]["bench_median_us"]
    rows = []
    for k, v in pe_dict.items():
        secs = {s["name"]: s for s in v["sections"]}
        t = secs.get(".text", {})
        v0 = secs.get(".vmp0", {})
        v1 = secs.get(".vmp1", {})
        v2 = secs.get(".vmp2", {})
        b = bench_dict.get(k, {})
        med = b.get("bench_median_us")
        speedup = (med / orig_us) if (med and orig_us) else 0.0
        rows.append({
            "file": k,
            "size": v["file_size"],
            "size_ratio": round(v["file_size"] / orig_size, 2),
            "file_entropy": v["file_entropy"],
            "num_sections": v["num_sections"],
            "ep": f"{v['entry_point_rva']} ({v['entry_point_section']})",
            "text_raw": t.get("raw_size", 0),
            "text_vsize": t.get("vsize", 0),
            "text_ent": t.get("entropy", 0.0),
            "vmp0_raw": v0.get("raw_size", 0),
            "vmp0_ent": v0.get("entropy", 0.0),
            "vmp1_raw": v1.get("raw_size", 0),
            "vmp2_raw": v2.get("raw_size", 0),
            "vmp2_ent": v2.get("entropy", 0.0),
            "pdata": v["pdata_count"],
            "imports": f"{v['import_dll_count']}/{v['import_func_count']}",
            "exports": v["export_count"],
            "build_s": timings_map.get(k),
            "rc": b.get("returncode"),
            "match": b.get("matches_orig"),
            "median_us": med,
            "slowdown_x": round(speedup, 2),
        })
    return rows


def main():
    timings = {}
    if (BASE / "vmp_build_timings.json").exists():
        for item in load("vmp_build_timings.json"):
            timings[item["output"]] = item["build_s"]

    print("=== PE + BENCH TABLES ===")
    for cname, p_pe, p_bench in [
        ("Case 0 (case0_micro)", "case0_micro/case0_pe.json", "case0_micro/case0_bench.json"),
        ("Case 1 (sha256, 136 LOC)", "case1_100loc/case1_pe.json", "case1_100loc/case1_bench.json"),
        ("Case 2 (mjson, 1,091 LOC)", "case2_1kloc/case2_pe.json", "case2_1kloc/case2_bench.json"),
        ("Case 3 (zlib, 9,346 LOC)", "case3_10kloc/case3_pe.json", "case3_10kloc/case3_bench.json"),
    ]:
        print(f"\n--- {cname} ---")
        rows = fmt_pe_rows(load(p_pe), load(p_bench), timings)
        for r in rows:
            print(
                f"| `{r['file']}` | {r['size']:,} ({r['size_ratio']:.2f}x) | {r['file_entropy']:.4f} | "
                f"{r['num_sections']} | `{r['ep']}` | {r['text_raw']:,} | {r['vmp0_raw']:,} ({r['vmp0_ent']:.2f}) | "
                f"{r['vmp2_raw']:,} ({r['vmp2_ent']:.2f}) | {r['pdata']} | {r['imports']} | "
                f"{'PASS' if r['match'] and r['rc']==0 else 'FAIL'} | {r['median_us']} ({r['slowdown_x']:.2f}x) |"
            )

    print("\n=== GLQ SUMMARY ===")
    for glq_file in ["case0_micro/case0_glq.json", "cases123_glq.json"]:
        p = BASE / glq_file
        if not p.exists():
            print(f"[pending] {glq_file}")
            continue
        print(f"\n--- {glq_file} ---")
        g = json.loads(p.read_text(encoding="utf-8"))
        for label, item in g.items():
            for tname, t in item["targets"].items():
                dc = t.get("decompile") or {}
                iv = t.get("invcc") or {}
                status = dc.get("status")
                if not status:
                    if t.get("decompile_timeout"):
                        status = "TIMEOUT"
                    elif t.get("decompile_stderr"):
                        err = t["decompile_stderr"]
                        if "unknown bounds" in err.lower():
                            status = "UnknownBounds"
                        elif "not fully file-backed" in err.lower():
                            status = "NotFileBacked"
                        elif "invalid EH metadata" in err:
                            status = "EHMetadataErr"
                        else:
                            status = f"ERR(rc={t.get('decompile_rc')})"
                    else:
                        status = f"NONE(rc={t.get('decompile_rc')})"
                cfg_s = f"{dc.get('cfg_status')}({dc.get('cfg_blocks')}/{dc.get('cfg_edges')})" if dc else "-"
                unres = dc.get("unresolved_edges", "-") if dc else "-"
                ext = dc.get("external_transfers", "-") if dc else "-"
                rfops = dc.get("rfop_count", "-") if dc else "-"
                cbytes = dc.get("code_bytes", "-") if dc else "-"
                fb_aud = t.get("read_fallback_audit", False)
                sw = t.get("dispatch_switch_rows", "-")
                vm = t.get("dispatch_vm_triggered", False)
                iv_s = "-"
                if iv:
                    iv_s = f"{iv.get('status')}(L={iv.get('structured_lines')})"
                elif t.get("invcc_timeout"):
                    iv_s = "TIMEOUT"
                elif t.get("invcc_rc") == 64:
                    iv_s = "UNSUPPORTED(rc=64)"
                print(
                    f"| `{label}` | `{tname}` (`{t['target']}`) | `{status}` | `{dc.get('provenance','-')}` | "
                    f"`{cfg_s}` | {unres}/{ext} | {rfops} | {cbytes} | {dc.get('structured_lines','-')} | "
                    f"{'Yes' if fb_aud else 'No'} | `{iv_s}` | sw={sw}, vm={vm} |"
                )


if __name__ == "__main__":
    main()
