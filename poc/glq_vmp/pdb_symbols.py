"""Minimal pure-Python Microsoft MSF 7.0 PDB public-symbol (`S_PUB32`) parser.

Used strictly for ground-truth RVA resolution against clean benchmark `.pdb`
files when running automated differential & devirtualization evaluations.
Never used to feed hints into the devirtualizer itself.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Dict, List, Tuple

from .pe_loader import PeImage


def parse_pdb_publics(pdb_path: str | Path, pe: PeImage) -> Dict[str, int]:
    """Return `{symbol_name: rva}` for all `S_PUB32` (`0x110e`) records in an MSF 7.0 PDB."""
    data = Path(pdb_path).read_bytes()
    if len(data) < 64 or data[:24] != b"Microsoft C/C++ MSF 7.00":
        return {}

    blk_sz, _, _, dir_bytes, _, dir_map_blk = struct.unpack_from("<IIIIII", data, 32)
    if blk_sz == 0:
        return {}

    def read_blocks(blks: Tuple[int, ...], length: int) -> bytes:
        out = bytearray()
        for b in blks:
            start = b * blk_sz
            out.extend(data[start : start + blk_sz])
        return bytes(out[:length])

    n_dir_blks = (dir_bytes + blk_sz - 1) // blk_sz
    dir_blks = struct.unpack_from(f"<{n_dir_blks}I", data, dir_map_blk * blk_sz)
    sdir = read_blocks(dir_blks, dir_bytes)

    n_streams = struct.unpack_from("<I", sdir, 0)[0]
    sizes = struct.unpack_from(f"<{n_streams}I", sdir, 4)
    off = 4 + 4 * n_streams
    stream_blks: List[Tuple[int, Tuple[int, ...]]] = []
    for sz in sizes:
        nb = 0 if sz in (0, 0xFFFFFFFF) else (sz + blk_sz - 1) // blk_sz
        blks = struct.unpack_from(f"<{nb}I", sdir, off) if nb else ()
        off += 4 * nb
        stream_blks.append((sz, blks))

    if len(stream_blks) <= 3:
        return {}
    dbi_sz, dbi_blks = stream_blks[3]
    dbi = read_blocks(dbi_blks, dbi_sz)
    if len(dbi) < 22:
        return {}
    sym_idx = struct.unpack_from("<H", dbi, 20)[0]
    if sym_idx >= len(stream_blks):
        return {}
    sym_sz, sym_blks = stream_blks[sym_idx]
    syms = read_blocks(sym_blks, sym_sz)

    res: Dict[str, int] = {}
    pos = 0
    while pos + 4 <= len(syms):
        rec_len, rec_typ = struct.unpack_from("<HH", syms, pos)
        if rec_len < 2:
            break
        if rec_typ == 0x110E and pos + 14 <= len(syms):  # S_PUB32
            _, seg_off, seg = struct.unpack_from("<IIH", syms, pos + 4)
            end = syms.find(b"\x00", pos + 14, pos + 2 + rec_len)
            name = syms[pos + 14 : (end if end != -1 else pos + 2 + rec_len)].decode(
                "utf-8", "ignore"
            )
            if 1 <= seg <= len(pe.sections):
                res[name] = pe.sections[seg - 1].rva + seg_off
        pos += 2 + rec_len
    return res


def match_selected_functions(
    selected_names: List[str], pdb_publics: Dict[str, int]
) -> Dict[str, int]:
    """Match human-readable C/C++ names from `VMProtect/README.txt` to PDB RVAs."""
    matched: Dict[str, int] = {}
    for fn in selected_names:
        if fn in pdb_publics:
            matched[fn] = pdb_publics[fn]
            continue
        # Handle C++ mangled names (e.g. `Circle::area` -> `?area@Circle@@...`, `guard::~guard` -> `??1guard@@...`)
        parts = fn.split("::")
        if len(parts) == 2 and parts[1].startswith("~"):
            cls_name = parts[0]
            cands = [v for k, v in pdb_publics.items() if f"??1{cls_name}@" in k]
            if cands:
                matched[fn] = cands[0]
                continue
        if len(parts) == 2 and parts[0] == parts[1]:
            cls_name = parts[0]
            cands = [v for k, v in pdb_publics.items() if f"??0{cls_name}@" in k]
            if cands:
                matched[fn] = cands[0]
                continue
        tokens = [p.split("<")[0] for p in parts]
        cands = [v for k, v in pdb_publics.items() if all(t in k for t in tokens)]
        if cands:
            matched[fn] = cands[0]
    return matched


def parse_vmp_readme_selected(readme_path: str | Path) -> Dict[str, List[str]]:
    """Parse the `Selected functions` section of `samples/VMProtect/README.txt`."""
    readme = Path(readme_path).read_text(encoding="utf-8")
    sel_map: Dict[str, List[str]] = {}
    in_sel = False
    cur_prog = None
    for ln in readme.splitlines():
        if ln.strip() == "Selected functions":
            in_sel = True
            continue
        if ln.startswith("Excluded from full"):
            break
        if not in_sel or ln.startswith("---") or not ln.strip():
            continue
        if not ln.startswith(" "):
            cur_prog = ln.strip()
            sel_map[cur_prog] = []
        elif cur_prog and not ln.strip().startswith("("):
            for tok in ln.strip().split(","):
                t = tok.strip()
                if t:
                    sel_map[cur_prog].append(t)
    return sel_map
