#!/usr/bin/env python3
"""
classify_all_256_handlers.py - Statically trace and classify ALL 256 handlers
in VMP 3.12.0's handler table (`case0_virt.exe` @ 0x4bafc, `case0_ultra.exe` @ 0x4be40).
"""
import argparse
import json
import struct
from collections import Counter, defaultdict

import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG


def trace_handler_static(pe, ib, start_rva, disp_rva, max_insns=160):
    """Follow a handler's primary execution path from start_rva until central dispatcher or ret/exit."""
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    va = ib + start_rva
    visited = set()
    insns = []
    reached_disp = False
    has_check_vsp = False
    is_vm_exit = False
    branches = []

    for _ in range(max_insns):
        rva = va - ib
        if rva == disp_rva:
            reached_disp = True
            break
        if va in visited:
            break
        visited.add(va)
        buf = pe.get_data(rva, 15)
        dec = list(md.disasm(buf, va))
        if not dec:
            break
        ins = dec[0]
        m = ins.mnemonic
        op = ins.op_str
        insns.append({
            "rva": hex(rva),
            "bytes": ins.bytes.hex(),
            "mnemonic": m,
            "op_str": op,
            "text": f"{m} {op}".strip(),
        })

        if m == "jmp":
            if len(ins.operands) == 1 and ins.operands[0].type == X86_OP_IMM:
                va = ins.operands[0].imm
                continue
            else:
                break
        if m == "ret":
            is_vm_exit = True
            break
        if m.startswith("j") and m != "jmp":
            if len(ins.operands) == 1 and ins.operands[0].type == X86_OP_IMM:
                tgt = ins.operands[0].imm
                ft = ins.address + ins.size
                # Check for VMP CheckVSP guard: `ja disp_rva` (fast path to dispatcher!)
                if tgt - ib == disp_rva:
                    has_check_vsp = True
                    reached_disp = True
                    break
                # Check if target jumps right to disp_rva (1-hop trampoline)
                tbuf = pe.get_data(tgt - ib, 15)
                tdec = list(md.disasm(tbuf, tgt))
                if tdec and tdec[0].mnemonic == "jmp" and len(tdec[0].operands) == 1 and tdec[0].operands[0].type == X86_OP_IMM:
                    if tdec[0].operands[0].imm - ib == disp_rva:
                        has_check_vsp = True
                        reached_disp = True
                        break
                branches.append((m, hex(tgt - ib), hex(ft - ib)))
                # If it's a check-vsp style `jbe alloc_stub`, take fallthrough or stop
                if m in ("jbe", "jna", "jb", "jc", "jae", "ja") and any("0x180" in x["op_str"] or "0x100" in x["op_str"] or "0x200" in x["op_str"] for x in insns[-5:]):
                    has_check_vsp = True
                    va = ft
                    continue
                break
        va = ins.address + ins.size

    return {
        "start_rva": hex(start_rva),
        "insn_count": len(insns),
        "reached_disp": reached_disp,
        "has_check_vsp": has_check_vsp,
        "is_vm_exit": is_vm_exit,
        "branches": branches,
        "insns": insns,
    }


def classify_handler(h):
    """Classify a handler statically from its instruction sequence (strictly evidence-based)."""
    insns = h["insns"]
    texts = [i["text"] for i in insns]
    mnems = [i["mnemonic"] for i in insns]
    joined = "\n".join(texts)

    # Check operand bytes fetched from [rsi]
    rsi_reads = []
    rsi_adds = 0
    rsi_written = False
    for i in insns:
        m, op = i["mnemonic"], i["op_str"]
        if "[rsi]" in op or "[rsi +" in op:
            if "byte ptr" in op:
                rsi_reads.append(1)
            elif "word ptr" in op:
                rsi_reads.append(2)
            elif "dword ptr" in op:
                rsi_reads.append(4)
            elif "qword ptr" in op:
                rsi_reads.append(8)
            else:
                rsi_reads.append(-1)
        if m == "add" and op.startswith("rsi, "):
            try:
                rsi_adds += int(op.split(",")[1].strip(), 0)
            except Exception:
                pass
        if m == "sub" and op.startswith("rsi, "):
            try:
                rsi_adds -= int(op.split(",")[1].strip(), 0)
            except Exception:
                pass
        if m == "mov" and op.startswith("rsi, "):
            rsi_written = True
        if m == "lea" and op.startswith("rsi, "):
            rsi_written = True

    # Check rbp (vSP) adjustments
    rbp_delta = 0
    rbp_written = False
    for i in insns:
        m, op = i["mnemonic"], i["op_str"]
        if m == "add" and op.startswith("rbp, "):
            try:
                rbp_delta += int(op.split(",")[1].strip(), 0)
            except Exception:
                pass
        elif m == "sub" and op.startswith("rbp, "):
            try:
                rbp_delta -= int(op.split(",")[1].strip(), 0)
            except Exception:
                pass
        elif m in ("mov", "lea") and op.startswith("rbp, "):
            rbp_written = True

    # Identify core semantic signatures
    if "popfq" in mnems and h["is_vm_exit"]:
        return ("VM_EXIT", 0, rbp_delta)
    if rsi_written:
        return ("vJmp", 0, rbp_delta)
    if "cpuid" in mnems:
        return ("vCpuid", 0, rbp_delta)
    if "rdtsc" in mnems:
        return ("vRdtsc", 0, rbp_delta)
    if "lock" in joined or "cmpxchg" in mnems or "xadd" in mnems:
        if any("cmpxchg" in t for t in texts):
            return ("vLockCmpxchg", sum(rsi_reads), rbp_delta)
    if "div" in mnems:
        # Check operand width
        for i in insns:
            if i["mnemonic"] == "div":
                return (f"vDiv({i['op_str']})", sum(rsi_reads), rbp_delta)
    if "idiv" in mnems:
        for i in insns:
            if i["mnemonic"] == "idiv":
                return (f"vIdiv({i['op_str']})", sum(rsi_reads), rbp_delta)
    if "mul" in mnems:
        for i in insns:
            if i["mnemonic"] == "mul":
                return (f"vMul({i['op_str']})", sum(rsi_reads), rbp_delta)
    if "imul" in mnems:
        for i in insns:
            if i["mnemonic"] == "imul":
                return (f"vImul({i['op_str']})", sum(rsi_reads), rbp_delta)

    # Check vCtx ([rsp + reg]) read or write
    writes_vctx = [i for i in insns if i["mnemonic"] == "mov" and i["op_str"].startswith(("byte ptr [rsp +", "word ptr [rsp +", "dword ptr [rsp +", "qword ptr [rsp +"))]
    reads_vctx = [i for i in insns if i["mnemonic"] == "mov" and ", " in i["op_str"] and "[rsp +" in i["op_str"].split(",")[1]]

    if writes_vctx and rsi_reads == [1]:
        op = writes_vctx[0]["op_str"]
        sz = 8 if "qword" in op else 4 if "dword" in op else 2 if "word" in op else 1
        return (f"vPopVReg{sz*8}", 1, rbp_delta)
    if reads_vctx and rsi_reads == [1]:
        op = reads_vctx[0]["op_str"]
        sz = 8 if "qword" in op else 4 if "dword" in op else 2 if "word" in op else 1
        return (f"vPushVReg{sz*8}", 1, rbp_delta)

    # PushImm: reads 1/2/4/8 bytes from [rsi] and stores to [rbp + riz]
    if rsi_reads and not writes_vctx and not reads_vctx and rbp_delta < 0:
        sz = rsi_reads[0]
        if any(i["mnemonic"] == "movsx" or i["mnemonic"] == "movsxd" for i in insns):
            # Could be sign-extended push imm
            return (f"vPushImm{sz*8}_sext_to_{-rbp_delta*8}", sz, rbp_delta)
        return (f"vPushImm{sz*8}", sz, rbp_delta)

    # PushVSP / PopVSP
    if any(i["mnemonic"] == "mov" and i["op_str"].endswith(", rbp") for i in insns) and rbp_delta < 0:
        return (f"vPushVSP{-rbp_delta*8}", 0, rbp_delta)
    if rbp_written and any("[rbp" in i["op_str"] for i in insns):
        return ("vPopVSP", 0, rbp_delta)

    # PopFlags
    if "popfq" in mnems and not h["is_vm_exit"]:
        return ("vPopFlags", 0, rbp_delta)

    # Segmented memory reads/writes (gs: / fs: / ss: / ds:)
    seg_access = [i for i in insns if ("gs:[" in i["op_str"] or "fs:[" in i["op_str"])]
    if seg_access:
        t = seg_access[0]["op_str"]
        seg = "GS" if "gs:[" in t else "FS"
        sz = 8 if "qword" in t else 4 if "dword" in t else 2 if "word" in t else 1
        is_wr = t.startswith(("byte ptr " + seg.lower(), "word ptr " + seg.lower(), "dword ptr " + seg.lower(), "qword ptr " + seg.lower()))
        return (f"v{'Write' if is_wr else 'Read'}Mem_{seg}_{sz*8}", sum(rsi_reads), rbp_delta)

    # ALU with pushfq (vAdd, vNor, vNand, vShl, vShr, vShld, vShrd, vSar, etc.)
    if "pushfq" in mnems:
        # Look at instructions right before pushfq
        pf_idx = mnems.index("pushfq")
        window = insns[max(0, pf_idx - 8):pf_idx]
        wmnems = [x["mnemonic"] for x in window]
        # Determine operand width from [rbp + ...] load
        bp_loads = [x["op_str"] for x in insns[:pf_idx] if "[rbp" in x["op_str"]]
        wbits = 64 if any("qword" in s for s in bp_loads) else 32 if any("dword" in s for s in bp_loads) else 16 if any("word" in s for s in bp_loads) else 8
        if "shld" in wmnems:
            return (f"vShld{wbits}", sum(rsi_reads), rbp_delta)
        if "shrd" in wmnems:
            return (f"vShrd{wbits}", sum(rsi_reads), rbp_delta)
        if "shl" in wmnems:
            return (f"vShl{wbits}", sum(rsi_reads), rbp_delta)
        if "shr" in wmnems:
            return (f"vShr{wbits}", sum(rsi_reads), rbp_delta)
        if "sar" in wmnems:
            return (f"vSar{wbits}", sum(rsi_reads), rbp_delta)
        if "not" in wmnems and "and" in wmnems:
            return (f"vNor{wbits}", sum(rsi_reads), rbp_delta)
        if "not" in wmnems and "or" in wmnems:
            return (f"vNand{wbits}", sum(rsi_reads), rbp_delta)
        if "add" in wmnems:
            # Verify it's not `add rbp, ...`
            real_adds = [x for x in window if x["mnemonic"] == "add" and not x["op_str"].startswith(("rbp,", "rsi,", "rsp,"))]
            if real_adds:
                return (f"vAdd{wbits}", sum(rsi_reads), rbp_delta)
        if "and" in wmnems:
            return (f"vAnd{wbits}", sum(rsi_reads), rbp_delta)
        if "or" in wmnems:
            return (f"vOr{wbits}", sum(rsi_reads), rbp_delta)
        if "xor" in wmnems:
            return (f"vXor{wbits}", sum(rsi_reads), rbp_delta)
        return (f"vAluFlags{wbits}({','.join(wmnems[-3:])})", sum(rsi_reads), rbp_delta)

    # Plain memory ReadMem / WriteMem (no pushfq, no vCtx, no rsi operand)
    if rsi_reads == []:
        non_stk_mem = [
            i for i in insns
            if i["mnemonic"] in ("mov", "movzx", "movsx")
            and "[" in i["op_str"]
            and "[rbp" not in i["op_str"]
            and "[rsp" not in i["op_str"]
            and "[rsi" not in i["op_str"]
            and "[r11" not in i["op_str"]
        ]
        if non_stk_mem:
            t = non_stk_mem[0]["op_str"]
            sz = 8 if "qword" in t else 4 if "dword" in t else 2 if "word" in t else 1
            lhs = t.split(",")[0]
            if "[" in lhs:
                return (f"vWriteMem{sz*8}", 0, rbp_delta)
            else:
                return (f"vReadMem{sz*8}", 0, rbp_delta)

    return ("OTHER", sum(rsi_reads), rbp_delta)


def analyze_binary(pe_path, table_rva, disp_rva, out_json):
    pe = pefile.PE(pe_path, fast_load=False)
    ib = pe.OPTIONAL_HEADER.ImageBase
    entries = struct.unpack("<256i", pe.get_data(table_rva, 256 * 4))

    cats = Counter()
    by_cat = defaultdict(list)
    table_map = {}
    not_reaching_disp = []
    rsi_encrypt_suspects = []

    for opcode in range(256):
        hrva = table_rva + entries[opcode]
        h = trace_handler_static(pe, ib, hrva, disp_rva)
        cat, op_bytes, rbp_d = classify_handler(h)
        cats[cat] += 1
        by_cat[cat].append((hex(opcode), hex(hrva), h["insn_count"], op_bytes, rbp_d))
        table_map[opcode] = {
            "opcode": hex(opcode),
            "rva": hex(hrva),
            "category": cat,
            "operand_bytes": op_bytes,
            "rbp_delta": rbp_d,
            "insn_count": h["insn_count"],
            "reached_disp": h["reached_disp"],
            "has_check_vsp": h["has_check_vsp"],
            "is_vm_exit": h["is_vm_exit"],
            "branches": h["branches"],
            "insns_text": [i["text"] for i in h["insns"]],
        }
        if not h["reached_disp"] and not h["is_vm_exit"]:
            not_reaching_disp.append((hex(opcode), hex(hrva), cat, h["branches"], h["insns"][-1]["text"] if h["insns"] else ""))

    print("=" * 88)
    print(f"BINARY: {pe_path} | table={hex(table_rva)} | disp={hex(disp_rva)}")
    print(f"Categories ({len(cats)} distinct classes across 256 opcodes):")
    for cat, cnt in cats.most_common():
        sample = [(x[0], x[1]) for x in by_cat[cat][:4]]
        print(f"  {cat:30s}: {cnt:3d}  e.g. {sample}")
    print(f"\nHandlers NOT reaching disp & not VM_EXIT ({len(not_reaching_disp)}):")
    for x in not_reaching_disp[:25]:
        print(" ", x)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "pe": pe_path,
            "table_rva": hex(table_rva),
            "disp_rva": hex(disp_rva),
            "category_counts": dict(cats),
            "handlers": table_map,
        }, f, indent=2)
    print(f"[+] Saved {out_json}")


if __name__ == "__main__":
    analyze_binary(
        r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe",
        0x4bafc, 0x4cce7,
        r"F:\0-工具集\vmp研究\samples\inspect\virt_256_handlers.json",
    )
    analyze_binary(
        r"F:\0-工具集\vmp研究\samples\case0_micro\case0_ultra.exe",
        0x4be40, 0x4b9a8,
        r"F:\0-工具集\vmp研究\samples\inspect\ultra_256_handlers.json",
    )
