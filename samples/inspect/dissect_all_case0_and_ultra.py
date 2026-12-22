#!/usr/bin/env python3
"""
dissect_all_case0_and_ultra.py:
  1. Trace all 5 Case 0 functions in case0_virt.exe (guard -> pass bridge -> core virtual CFG!)
     and specifically decode:
       - fn_branch_loop (conditional branch synthesis + loop back-edge)
       - fn_call_chain (VM -> native fn_helper @ 0x1400017c0 bridge!)
       - fn_switch (virtualized 8-case switch)
       - fn_mem_struct (virtualized struct/array memory ops)
  2. Inspect case0_ultra.exe VM_ENTRY (0x4ac72), VIP decryption formula, and fn_arith_mba
     core bytecode vs case0_virt.exe (measuring exact Ultra vOp & byte bloat!).
  3. Inspect .vmp2 VM dispatcher in case0_virt.exe (0xf6846) and case0_virt_packed.exe!
  4. Inspect exact side-by-side instruction diff of fn_arith_mba & fn_switch in case0_mut.exe!
"""
import json
import struct
from collections import Counter
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

VIRT_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ULTRA_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_ultra.exe"
ORIG_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_orig.exe"
MUT_PE = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_mut.exe"

VIRT_ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
ULTRA_ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\ultra_isa_z3.json"))["isa"].items()}


def decode_vblock(pe, isa, start_rva, max_ops=800):
    pc = start_rva
    ops = []
    ib = pe.OPTIONAL_HEADER.ImageBase
    vmp0 = next(s for s in pe.sections if s.Name.startswith(b".vmp0"))
    v0_lo = ib + vmp0.VirtualAddress
    v0_hi = v0_lo + vmp0.Misc_VirtualSize
    targets = []
    for idx in range(max_ops):
        op = pe.get_data(pc, 1)[0]
        info = isa[op]
        opsz = info["op_bytes"]
        ob = pe.get_data(pc + 1, opsz) if opsz else b""
        oval = None
        if opsz == 1: oval = ob[0]
        elif opsz == 2: oval = struct.unpack("<H", ob)[0]
        elif opsz == 4: oval = struct.unpack("<I", ob)[0]
        elif opsz == 8:
            oval = struct.unpack("<Q", ob)[0]
            # Detect pushed VIP targets in .vmp0 (excluding 0x140043900 runtime global)
            if v0_lo <= oval < v0_hi and (oval - ib) != 0x43900:
                targets.append(oval - ib)
        ops.append({"idx": idx, "rva": pc, "raw": bytes([op]) + ob, "op": op, "cat": info["cat"], "oval": oval})
        pc += 1 + opsz
        if info["cat"] in ("VM_EXIT", "vJmp"):
            break
    return ops, pc, targets


def explore_vcfg(pe, isa, start_rva, max_blocks=40):
    """Explore virtual CFG starting from start_rva by following pushed .vmp0 VIP targets."""
    work = [start_rva]
    blocks = {}
    while work and len(blocks) < max_blocks:
        r = work.pop(0)
        if r in blocks:
            continue
        ops, end_pc, tgts = decode_vblock(pe, isa, r)
        # Filter targets: if a block ends in vJmp, last 1 or 2 targets pushed before vJmp are branch/jump targets
        blocks[r] = {
            "start": r, "end": end_pc, "nops": len(ops), "nbytes": end_pc - r,
            "term": ops[-1]["cat"] if ops else "NONE",
            "targets": tgts, "ops": ops,
        }
        if ops and ops[-1]["cat"] == "vJmp":
            for t in tgts[-3:]:
                if t not in blocks and t not in work:
                    work.append(t)
    return blocks


# =========================================================================
# 1. ALL 5 FUNCTIONS IN case0_virt.exe
# =========================================================================
pe_v = pefile.PE(VIRT_PE, fast_load=False)
ib_v = pe_v.OPTIONAL_HEADER.ImageBase

virt_entries = [
    ("fn_arith_mba",   0xe3301),
    ("fn_branch_loop", 0x6d67a),
    ("fn_switch",      0x602f3),
    ("fn_mem_struct",  0x6be3e),
    ("fn_call_chain",  0xa1414),
]

print("=" * 88)
print("1. VIRTUAL CFG SUMMARY FOR ALL 5 FUNCTIONS IN case0_virt.exe")
for name, vip in virt_entries:
    blocks = explore_vcfg(pe_v, VIRT_ISA, vip, max_blocks=35)
    # Identify guard block (has vCpuid), bridge block (leads to core), and core blocks
    print(f"\n--- {name} (entry VIP={hex(vip)}): {len(blocks)} reachable vBlocks ---")
    for brva, b in blocks.items():
        has_cpuid = any(o["cat"] == "vCpuid" for o in b["ops"])
        has_crc = any(o["cat"].startswith("vBranch_je") for o in b["ops"])
        has_ncall = any(o["cat"].startswith("vBranch_jbe") for o in b["ops"])
        has_div = any("Div" in o["cat"] for o in b["ops"])
        has_helper = any(o["oval"] == 0x1400017c0 for o in b["ops"])
        has_orig_va = [hex(o["oval"]) for o in b["ops"] if o["oval"] is not None and 0x140001400 <= o["oval"] <= 0x140002000]
        tags = []
        if has_cpuid: tags.append("GUARD_CPUID")
        if has_crc: tags.append("vCrc32")
        if has_ncall: tags.append("vNativeCall")
        if has_div: tags.append("vDiv")
        if has_helper: tags.append("REF_fn_helper")
        if has_orig_va: tags.append(f"ORIG_VA={has_orig_va}")
        tgts_s = [hex(t) for t in b["targets"]]
        print(f"  vBB {hex(brva):>8s}..{hex(b['end']):>8s} ({b['nops']:3d} vOps, {b['nbytes']:4d}B) term={b['term']:7s} tgts={tgts_s} {tags}")

# Specifically inspect fn_call_chain's core blocks (how does it call fn_helper @ 0x1400017c0?!)
print("\n=== DETAILED fn_call_chain CORE BLOCKS ===")
cc_blocks = explore_vcfg(pe_v, VIRT_ISA, 0xa1414, max_blocks=25)
for brva, b in cc_blocks.items():
    if any(o["oval"] == 0x1400017c0 for o in b["ops"]) or any(o["oval"] == 0x140001800 for o in b["ops"]):
        print(f"\n--- fn_call_chain vBB {hex(brva)} ({b['nops']} vOps, term={b['term']}) ---")
        for o in b["ops"]:
            ostr = f"0x{o['oval']:x}" if o["oval"] is not None else ""
            print(f"  [{o['idx']:3d}] {hex(o['rva']):>8s}: {o['cat']:20s} {ostr}")

# Also inspect fn_branch_loop's first core block after the guard bridge (show conditional branch synthesis!)
print("\n=== DETAILED fn_branch_loop CORE vBBs (branch synthesis) ===")
bl_blocks = explore_vcfg(pe_v, VIRT_ISA, 0x6d67a, max_blocks=30)
for brva, b in bl_blocks.items():
    if any(o["oval"] == 0x140001520 for o in b["ops"]):
        print(f"--- fn_branch_loop entry core vBB {hex(brva)} ({b['nops']} vOps, tgts={[hex(t) for t in b['targets']]}) ---")
        for o in b["ops"][-45:]:
            ostr = f"0x{o['oval']:x}" if o["oval"] is not None else ""
            print(f"  [{o['idx']:3d}] {hex(o['rva']):>8s}: {o['cat']:20s} {ostr}")

# =========================================================================
# 2. case0_ultra.exe VM_ENTRY & fn_arith_mba COMPARISON
# =========================================================================
print("\n" + "=" * 88)
print("2. case0_ultra.exe VM_ENTRY (0x4ac72) & fn_arith_mba CORE COMPARISON")
pe_u = pefile.PE(ULTRA_PE, fast_load=False)
insp_u = StaticVmpInspector(ULTRA_PE)
tr_u, _ = insp_u.trace_linear_block(0x4ac72, max_insns=130)
print("--- case0_ultra.exe VM_ENTRY (0x4ac72) de-junked ---")
print(format_trace(insp_u.filter_trivial_junk(tr_u)[:70], show_bytes=True))

# Verify VIP decrypt in case0_ultra.exe from emu_ultra_arith.json:
du = json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\emu_ultra_arith.json"))
u_entry_step = du["handler_steps"][1]
print("Ultra fn_arith_mba VM_ENTRY actual initial VIP (from Unicorn):", u_entry_step["regs_after"]["rsi"],
      "RVA =", hex(int(u_entry_step["regs_after"]["rsi"], 16) - pe_u.OPTIONAL_HEADER.ImageBase))
# Explore fn_arith_mba in case0_ultra.exe starting from its initial VIP (0xbc34b)!
u_blocks = explore_vcfg(pe_u, ULTRA_ISA, 0xbc34b, max_blocks=30)
print(f"--- case0_ultra.exe fn_arith_mba (entry VIP=0xbc34b): {len(u_blocks)} reachable vBlocks ---")
for brva, b in u_blocks.items():
    has_cpuid = any(o["cat"] == "vCpuid" for o in b["ops"])
    has_orig = [hex(o["oval"]) for o in b["ops"] if o["oval"] is not None and 0x140001400 <= o["oval"] <= 0x140001600]
    has_k1 = any(o["oval"] == 0x9E3779B97F4A7C15 for o in b["ops"])
    print(f"  vBB {hex(brva):>8s}..{hex(b['end']):>8s} ({b['nops']:3d} vOps, {b['nbytes']:4d}B) term={b['term']:7s} tgts={[hex(t) for t in b['targets']]} cpuid={has_cpuid} orig={has_orig} k1={has_k1}")

# =========================================================================
# 3. .vmp2 VM ENTRY & DISPATCHER IN case0_virt.exe (0xf6846)
# =========================================================================
print("\n" + "=" * 88)
print("3. case0_virt.exe .vmp2 VM_ENTRY (0xf6846) TAIL / DISPATCHER")
insp_v = StaticVmpInspector(VIRT_PE)
tr_v2, _ = insp_v.trace_linear_block(0xf6846, max_insns=130)
print(format_trace(insp_v.filter_trivial_junk(tr_v2)[-20:], show_bytes=True))

# =========================================================================
# 4. EXACT SIDE-BY-SIDE INSTRUCTION DIFF: fn_arith_mba orig vs mut
# =========================================================================
print("\n" + "=" * 88)
print("4. SIDE-BY-SIDE DISASM: fn_arith_mba case0_orig.exe (0x1490) vs case0_mut.exe (0x4e63a)")
insp_o = StaticVmpInspector(ORIG_PE)
insp_m = StaticVmpInspector(MUT_PE)
tr_o, _ = insp_o.trace_linear_block(0x1490, max_insns=100)
tr_m, _ = insp_m.trace_linear_block(0x4e63a, max_insns=150)
print(f"--- ORIG fn_arith_mba ({len(tr_o)} insns) ---")
print(format_trace(tr_o, show_bytes=True))
print(f"\n--- MUT fn_arith_mba ({len(tr_m)} raw insns) ---")
print(format_trace(tr_m, show_bytes=True))
