#!/usr/bin/env python3
"""
pe_diff.py - Reusable PE64 structural & VMP section/pdata/stub inspector.
Inspects sections, entropy, .pdata RUNTIME_FUNCTION coverage, imports, exports,
map-file symbols, and entry stubs across unprotected vs VMP-protected binaries.
"""
import argparse
import json
import math
import os
import re
import struct
import sys
from collections import Counter

import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    ent = 0.0
    for c in counts.values():
        p = c / length
        ent -= p * math.log2(p)
    return ent


def parse_map_file(map_path: str, image_base: int = 0x140000000):
    """Parse GNU ld (.map) or MSVC (.map) symbol addresses -> {name: rva}."""
    symbols = {}
    if not map_path or not os.path.exists(map_path):
        return symbols
    with open(map_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # GNU ld format: "                0x0000000140001560                fn_arith_mba"
    for m in re.finditer(r"^\s+0x([0-9a-fA-F]{8,16})\s+([A-Za-z_][A-Za-z0-9_@$.]*)\s*$", text, re.M):
        addr = int(m.group(1), 16)
        name = m.group(2)
        if addr >= image_base:
            symbols[name] = addr - image_base
        else:
            symbols[name] = addr

    # MSVC format: " 0001:00000560       fn_arith_mba              0000000140001560 f   case0.obj"
    for m in re.finditer(r"^\s+[0-9a-fA-F]{4}:[0-9a-fA-F]{8}\s+(\S+)\s+([0-9a-fA-F]{8,16})\s+", text, re.M):
        name = m.group(1)
        addr = int(m.group(2), 16)
        if addr >= image_base:
            symbols[name] = addr - image_base
    return symbols


def get_pdata_entries(pe: pefile.PE):
    """Extract x64 RUNTIME_FUNCTION entries from Exception Directory (.pdata)."""
    entries = []
    if hasattr(pe, "DIRECTORY_ENTRY_EXCEPTION") and pe.DIRECTORY_ENTRY_EXCEPTION:
        for entry in pe.DIRECTORY_ENTRY_EXCEPTION:
            s = entry.struct
            entries.append({
                "begin_rva": s.BeginAddress,
                "end_rva": s.EndAddress,
                "unwind_rva": s.UnwindData,
                "size": s.EndAddress - s.BeginAddress,
            })
        return entries

    # Fallback: read Exception directory manually
    exc_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[3]
    if exc_dir.VirtualAddress and exc_dir.Size:
        raw = pe.get_data(exc_dir.VirtualAddress, exc_dir.Size)
        for off in range(0, len(raw) - 11, 12):
            b, e, u = struct.unpack_from("<III", raw, off)
            if b == 0 and e == 0:
                continue
            entries.append({
                "begin_rva": b,
                "end_rva": e,
                "unwind_rva": u,
                "size": e - b,
            })
    return entries


def section_name_for_rva(pe: pefile.PE, rva: int) -> str:
    sec = pe.get_section_by_rva(rva)
    if sec:
        return sec.Name.rstrip(b"\x00").decode("ascii", errors="replace")
    return "<none>"


def disasm_preview(pe: pefile.PE, rva: int, nbytes: int = 32, max_insns: int = 8):
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    image_base = pe.OPTIONAL_HEADER.ImageBase
    try:
        data = pe.get_data(rva, nbytes)
    except Exception:
        return []
    out = []
    for insn in md.disasm(data, image_base + rva):
        out.append({
            "va": hex(insn.address),
            "rva": hex(insn.address - image_base),
            "bytes": insn.bytes.hex(),
            "text": f"{insn.mnemonic} {insn.op_str}".strip(),
        })
        if len(out) >= max_insns:
            break
    return out


def analyze_pe(path: str, map_symbols=None, target_funcs=None):
    pe = pefile.PE(path, fast_load=False)
    image_base = pe.OPTIONAL_HEADER.ImageBase
    ep_rva = pe.OPTIONAL_HEADER.AddressOfEntryPoint

    sections = []
    for s in pe.sections:
        name = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
        raw_data = s.get_data()
        chars = s.Characteristics
        perms = (
            ("R" if chars & 0x40000000 else "-")
            + ("W" if chars & 0x80000000 else "-")
            + ("X" if chars & 0x20000000 else "-")
        )
        sections.append({
            "name": name,
            "va_rva": hex(s.VirtualAddress),
            "vsize": s.Misc_VirtualSize,
            "raw_ptr": hex(s.PointerToRawData),
            "raw_size": s.SizeOfRawData,
            "perms": perms,
            "characteristics": hex(chars),
            "entropy": round(shannon_entropy(raw_data), 4),
        })

    pdata = get_pdata_entries(pe)
    pdata_by_sec = Counter(section_name_for_rva(pe, p["begin_rva"]) for p in pdata)
    pdata_total_bytes = sum(p["size"] for p in pdata)

    imports = {}
    import_descriptor_count = 0
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        for dll in pe.DIRECTORY_ENTRY_IMPORT:
            import_descriptor_count += 1
            dname = dll.dll.decode("ascii", errors="replace")
            funcs = []
            for imp in dll.imports:
                funcs.append(imp.name.decode("ascii", errors="replace") if imp.name else f"ord_{imp.ordinal}")
            imports.setdefault(dname, []).extend(funcs)

    exports = {}
    if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            ename = exp.name.decode("ascii", errors="replace") if exp.name else f"ord_{exp.ordinal}"
            exports[ename] = exp.address

    tls_callbacks = []
    if hasattr(pe, "DIRECTORY_ENTRY_TLS") and pe.DIRECTORY_ENTRY_TLS:
        cb_va = pe.DIRECTORY_ENTRY_TLS.struct.AddressOfCallBacks
        if cb_va and cb_va > image_base:
            cb_rva = cb_va - image_base
            for i in range(16):
                val = struct.unpack_from("<Q", pe.get_data(cb_rva + i * 8, 8))[0]
                if val == 0:
                    break
                tls_callbacks.append(hex(val - image_base))

    # Resolve target functions from exports or map_symbols
    func_checks = {}
    combined_syms = dict(map_symbols or {})
    combined_syms.update(exports)
    names_to_check = target_funcs or [
        k for k in combined_syms.keys()
        if k.startswith("fn_") or k == "main"
    ]
    for fname in names_to_check:
        if fname not in combined_syms:
            continue
        rva = combined_syms[fname]
        sec_name = section_name_for_rva(pe, rva)
        matching_pdata = [
            p for p in pdata if p["begin_rva"] <= rva < p["end_rva"]
        ]
        preview = disasm_preview(pe, rva, nbytes=48, max_insns=10)
        # Detect immediate JMP/CALL target
        jump_target = None
        if preview:
            t0 = preview[0]["text"]
            m = re.match(r"^(?:jmp|call)\s+0x([0-9a-fA-F]+)$", t0)
            if m:
                tgt_va = int(m.group(1), 16)
                tgt_rva = tgt_va - image_base
                jump_target = {
                    "target_rva": hex(tgt_rva),
                    "target_section": section_name_for_rva(pe, tgt_rva),
                    "target_preview": disasm_preview(pe, tgt_rva, nbytes=48, max_insns=10),
                }
        func_checks[fname] = {
            "rva": hex(rva),
            "section": sec_name,
            "pdata": [
                {
                    "begin": hex(p["begin_rva"]),
                    "end": hex(p["end_rva"]),
                    "size": p["size"],
                    "unwind": hex(p["unwind_rva"]),
                }
                for p in matching_pdata
            ],
            "preview": preview,
            "immediate_redirect": jump_target,
        }

    return {
        "file": os.path.basename(path),
        "path": os.path.abspath(path),
        "file_size": os.path.getsize(path),
        "image_base": hex(image_base),
        "entry_point_rva": hex(ep_rva),
        "entry_point_section": section_name_for_rva(pe, ep_rva),
        "num_sections": len(sections),
        "sections": sections,
        "pdata_count": len(pdata),
        "pdata_total_bytes": pdata_total_bytes,
        "pdata_by_section": dict(pdata_by_sec),
        "import_descriptor_count": import_descriptor_count,
        "import_dll_count": len(imports),
        "import_func_count": sum(len(v) for v in imports.values()),
        "imports": imports,
        "export_count": len(exports),
        "exports": {k: hex(v) for k, v in exports.items()},
        "tls_callbacks": tls_callbacks,
        "functions": func_checks,
    }


def print_summary(reports):
    for r in reports:
        print("=" * 88)
        print(f"FILE: {r['file']}  ({r['file_size']:,} bytes)  ImageBase={r['image_base']}  EP={r['entry_point_rva']} ({r['entry_point_section']})")
        print(f"Imports: {r['import_dll_count']} DLLs / {r['import_func_count']} funcs  |  Exports: {r['export_count']}  |  TLS: {r['tls_callbacks']}")
        print(f".pdata entries: {r['pdata_count']} (total {r['pdata_total_bytes']:,} B) by section: {r['pdata_by_section']}")
        print("Sections:")
        print(f"  {'Name':10s} {'RVA':10s} {'VSize':10s} {'RawSize':10s} {'Perms':6s} {'Entropy':8s}")
        for s in r["sections"]:
            print(f"  {s['name']:10s} {s['va_rva']:10s} {s['vsize']:10d} {s['raw_size']:10d} {s['perms']:6s} {s['entropy']:8.4f}")
        if r["functions"]:
            print("Target Functions:")
            for fn, info in r["functions"].items():
                pd = info["pdata"][0] if info["pdata"] else None
                pd_str = f"pdata=[{pd['begin']}..{pd['end']} ({pd['size']}B)]" if pd else "pdata=NONE"
                print(f"  {fn:20s} @ {info['rva']} ({info['section']})  {pd_str}")
                for ins in info["preview"][:4]:
                    print(f"      {ins['rva']}: {ins['bytes']:22s} {ins['text']}")
                if info["immediate_redirect"]:
                    red = info["immediate_redirect"]
                    print(f"      --> REDIRECTS TO {red['target_rva']} ({red['target_section']}):")
                    for ins in red["target_preview"][:5]:
                        print(f"          {ins['rva']}: {ins['bytes']:22s} {ins['text']}")


def main():
    ap = argparse.ArgumentParser(description="Inspect and diff PE64 binaries (VMP analysis).")
    ap.add_argument("files", nargs="+", help="PE files to inspect")
    ap.add_argument("--map", help="Optional .map file from original unprotected build")
    ap.add_argument("--funcs", nargs="*", help="Specific function names to inspect")
    ap.add_argument("--json-out", help="Write full JSON report to path")
    args = ap.parse_args()

    # Determine image base from first file for map parsing
    pe0 = pefile.PE(args.files[0], fast_load=True)
    ib = pe0.OPTIONAL_HEADER.ImageBase
    pe0.close()
    map_syms = parse_map_file(args.map, ib) if args.map else {}

    reports = [analyze_pe(p, map_syms, args.funcs) for p in args.files]
    print_summary(reports)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"\n[+] JSON saved to {args.json_out}")


if __name__ == "__main__":
    main()
