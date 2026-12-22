#!/usr/bin/env python3
"""
decode_virt_bytecode.py - Complete static 256-opcode classifier & linear bytecode decoder
for case0_virt.exe (VMP 3.12.0 build 2903).
Also inspects the branching/special handlers and traces fn_arith_mba bytecode from 0xe3301
and around 0xb6654.
"""
import json
import struct
import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM

PE_PATH = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
TABLE_RVA = 0x4bafc
DISP_RVA = 0x4cce7

pe = pefile.PE(PE_PATH, fast_load=False)
ib = pe.OPTIONAL_HEADER.ImageBase
md = Cs(CS_ARCH_X86, CS_MODE_64)
md.detail = True


def trace_handler_full(start_rva, max_insns=160):
    """Trace handler primary path + collect secondary branch target if any."""
    va = ib + start_rva
    visited = set()
    insns = []
    branches = []
    reached_disp = False
    is_exit = False
    for _ in range(max_insns):
        rva = va - ib
        if rva == DISP_RVA:
            reached_disp = True
            break
        if va in visited:
            break
        visited.add(va)
        dec = list(md.disasm(pe.get_data(rva, 15), va))
        if not dec:
            break
        ins = dec[0]
        m, op = ins.mnemonic, ins.op_str
        insns.append({"rva": hex(rva), "bytes": ins.bytes.hex(), "m": m, "op": op, "t": f"{m} {op}".strip()})
        if m == "jmp":
            if len(ins.operands) == 1 and ins.operands[0].type == X86_OP_IMM:
                va = ins.operands[0].imm
                continue
            break
        if m == "ret":
            is_exit = True
            break
        if m.startswith("j") and m != "jmp":
            if len(ins.operands) == 1 and ins.operands[0].type == X86_OP_IMM:
                tgt = ins.operands[0].imm
                ft = ins.address + ins.size
                if tgt - ib == DISP_RVA:
                    reached_disp = True
                    break
                # Check 1-hop jump to disp
                tdec = list(md.disasm(pe.get_data(tgt - ib, 15), tgt))
                if tdec and tdec[0].mnemonic == "jmp" and len(tdec[0].operands) == 1 and tdec[0].operands[0].type == X86_OP_IMM and tdec[0].operands[0].imm - ib == DISP_RVA:
                    reached_disp = True
                    break
                branches.append((m, hex(tgt - ib), hex(ft - ib)))
                break
        va = ins.address + ins.size
    return insns, reached_disp, is_exit, branches


def classify_exact(opcode, hrva):
    insns, reached_disp, is_exit, branches = trace_handler_full(hrva)
    mnems = [i["m"] for i in insns]
    texts = [i["t"] for i in insns]
    joined = "\n".join(texts)

    # Operand bytes read from [rsi]
    op_size = 0
    for i in insns:
        if i["m"] == "add" and i["op"].startswith("rsi, "):
            try:
                op_size += int(i["op"].split(",")[1].strip(), 0)
            except Exception:
                pass
    # Check if rsi is overwritten (vJmp)
    rsi_set = any(i["m"] in ("mov", "lea") and i["op"].startswith("rsi, ") for i in insns)

    # Check rbp delta
    rbp_d = 0
    for i in insns:
        if i["m"] == "add" and i["op"].startswith("rbp, "):
            try: rbp_d += int(i["op"].split(",")[1].strip(), 0)
            except Exception: pass
        elif i["m"] == "sub" and i["op"].startswith("rbp, "):
            try: rbp_d -= int(i["op"].split(",")[1].strip(), 0)
            except Exception: pass

    if is_exit and "popfq" in mnems:
        return ("VM_EXIT", 0, 0, insns, branches)
    if rsi_set:
        return ("vJmp", 0, rbp_d, insns, branches)
    if "cpuid" in mnems:
        return ("vCpuid", 0, rbp_d, insns, branches)
    if "rdtsc" in mnems:
        return ("vRdtsc", 0, rbp_d, insns, branches)
    if "div" in mnems:
        w = next(i["op"] for i in insns if i["m"] == "div")
        return (f"vDiv({w})", op_size, rbp_d, insns, branches)
    if "idiv" in mnems:
        w = next(i["op"] for i in insns if i["m"] == "idiv")
        return (f"vIdiv({w})", op_size, rbp_d, insns, branches)
    if "mul" in mnems:
        w = next(i["op"] for i in insns if i["m"] == "mul")
        return (f"vMul({w})", op_size, rbp_d, insns, branches)
    if "imul" in mnems:
        w = next(i["op"] for i in insns if i["m"] == "imul")
        return (f"vImul({w})", op_size, rbp_d, insns, branches)
    if "popfq" in mnems:
        return ("vPopFlags", op_size, rbp_d, insns, branches)

    # vCtx read/write (supports both 1-byte and 2-byte vReg offset!)
    wr_ctx = [i for i in insns if i["m"] == "mov" and i["op"].startswith(("byte ptr [rsp +", "word ptr [rsp +", "dword ptr [rsp +", "qword ptr [rsp +"))]
    rd_ctx = [i for i in insns if i["m"] == "mov" and ", " in i["op"] and "[rsp +" in i["op"].split(",")[1]]
    if wr_ctx and op_size in (1, 2):
        o = wr_ctx[0]["op"]
        bits = 64 if "qword" in o else 32 if "dword" in o else 16 if "word" in o else 8
        suf = "_u16idx" if op_size == 2 else ""
        return (f"vPopVReg{bits}{suf}", op_size, rbp_d, insns, branches)
    if rd_ctx and op_size in (1, 2):
        o = rd_ctx[0]["op"]
        bits = 64 if "qword" in o else 32 if "dword" in o else 16 if "word" in o else 8
        suf = "_u16idx" if op_size == 2 else ""
        return (f"vPushVReg{bits}{suf}", op_size, rbp_d, insns, branches)

    # vPushImm (reads 1/2/4/8 from [rsi], stores to [rbp])
    rsi_loads = [i for i in insns if "[rsi]" in i["op"]]
    if rsi_loads and op_size in (1, 2, 4, 8) and rbp_d < 0:
        return (f"vPushImm{op_size*8}_to_{-rbp_d*8}", op_size, rbp_d, insns, branches)

    # vPushVSP / vPopVSP
    if any(i["m"] == "mov" and i["op"].endswith(", rbp") for i in insns) and rbp_d < 0:
        return (f"vPushVSP{-rbp_d*8}", 0, rbp_d, insns, branches)
    if any(i["m"] == "mov" and i["op"].startswith(("rbp, ", "ebp, ", "bp, ")) for i in insns):
        w = 64 if any(i["op"].startswith("rbp, ") for i in insns) else 32 if any(i["op"].startswith("ebp, ") for i in insns) else 16
        return (f"vPopVSP{w}", 0, rbp_d, insns, branches)

    # Segmented mem
    seg = [i for i in insns if "gs:[" in i["op"] or "fs:[" in i["op"]]
    if seg:
        o = seg[0]["op"]
        s = "GS" if "gs:[" in o else "FS"
        bits = 64 if "qword" in o else 32 if "dword" in o else 16 if "word" in o else 8
        is_w = "[" in o.split(",")[0]
        return (f"v{'Write' if is_w else 'Read'}Mem_{s}_{bits}", op_size, rbp_d, insns, branches)

    # ALU with pushfq
    if "pushfq" in mnems:
        pf = mnems.index("pushfq")
        win = insns[max(0, pf - 10):pf]
        wm = [x["m"] for x in win]
        bpl = [x["op"] for x in insns[:pf] if "[rbp" in x["op"]]
        wb = 64 if any("qword" in s for s in bpl) else 32 if any("dword" in s for s in bpl) else 16 if any("word" in s for s in bpl) else 8
        for k, nm in [("shld","vShld"),("shrd","vShrd"),("shl","vShl"),("shr","vShr"),("sar","vSar")]:
            if k in wm:
                return (f"{nm}{wb}", op_size, rbp_d, insns, branches)
        if "not" in wm and "and" in wm:
            return (f"vNor{wb}", op_size, rbp_d, insns, branches)
        if "not" in wm and "or" in wm:
            return (f"vNand{wb}", op_size, rbp_d, insns, branches)
        if any(x["m"] == "add" and not x["op"].startswith(("rbp,","rsi,","rsp,")) for x in win):
            return (f"vAdd{wb}", op_size, rbp_d, insns, branches)
        return (f"vAlu{wb}({','.join(wm[-3:])})", op_size, rbp_d, insns, branches)

    # Plain mem
    non_stk = [i for i in insns if i["m"] in ("mov","movzx","movsx") and "[" in i["op"] and not any(k in i["op"] for k in ("[rbp","[rsp","[rsi","[r11"))]
    if non_stk and op_size == 0:
        o = non_stk[0]["op"]
        bits = 64 if "qword" in o else 32 if "dword" in o else 16 if "word" in o else 8
        is_w = "[" in o.split(",")[0]
        return (f"v{'Write' if is_w else 'Read'}Mem{bits}", 0, rbp_d, insns, branches)

    # Remaining special handlers
    if branches:
        return (f"vSpecialBranch({branches[0][0]})", op_size, rbp_d, insns, branches)
    return ("vUnknown", op_size, rbp_d, insns, branches)


entries = struct.unpack("<256i", pe.get_data(TABLE_RVA, 256 * 4))
ISA = {}
specials = []
for op in range(256):
    hrva = TABLE_RVA + entries[op]
    cat, opsz, rbpd, insns, branches = classify_exact(op, hrva)
    ISA[op] = {"opcode": op, "rva": hrva, "cat": cat, "op_size": opsz, "rbp_d": rbpd, "branches": branches, "insns": insns}
    if cat.startswith(("vSpecial", "vUnknown", "vAlu")):
        specials.append((op, hrva, cat, opsz, branches, [i["t"] for i in insns]))

print(f"=== SPECIAL / BRANCH / UNKNOWN HANDLERS ({len(specials)}) ===")
for op, hrva, cat, opsz, br, txts in specials:
    print(f"  op=0x{op:02x} @ {hex(hrva)} [{cat}] opB={opsz} br={br}")
    print("    " + " ; ".join(txts[:14]))


def decode_stream(start_rva, max_ops=260):
    print(f"\n=== STATIC BYTECODE DECODE FROM {hex(start_rva)} ===")
    pc = start_rva
    for idx in range(max_ops):
        op = pe.get_data(pc, 1)[0]
        info = ISA[op]
        opsz = info["op_size"]
        operand_bytes = pe.get_data(pc + 1, opsz) if opsz > 0 else b""
        if opsz == 1:
            op_val = f"0x{operand_bytes[0]:02x}"
        elif opsz == 2:
            op_val = f"0x{struct.unpack('<H', operand_bytes)[0]:04x}"
        elif opsz == 4:
            op_val = f"0x{struct.unpack('<I', operand_bytes)[0]:08x}"
        elif opsz == 8:
            op_val = f"0x{struct.unpack('<Q', operand_bytes)[0]:016x}"
        else:
            op_val = ""
        raw_hex = (bytes([op]) + operand_bytes).hex()
        print(f"  [{idx:3d}] {hex(pc):>8s}: {raw_hex:20s} op=0x{op:02x} {info['cat']:22s} {op_val}")
        pc += 1 + opsz
        if info["cat"] in ("VM_EXIT", "vJmp"):
            print(f"  --- STOP ({info['cat']}) at {hex(pc)} ---")
            break

# 1) Decode fn_arith_mba starting right at 0xe344d (just before step 149) through vJmp/VM_EXIT!
decode_stream(0xe344d, max_ops=120)

# 2) Scan backwards slightly from 0xb6654 (where 0x9E3779B97F4A7C15 lives!) to find fn_arith_mba's core block!
print("\n=== BYTES AROUND 0xb6654 (fn_arith_mba 0x9E3779B97F4A7C15) ===")
for off in range(-48, 0):
    b = pe.get_data(0xb6654 + off, 1)[0]
    if ISA[b]["cat"].startswith("vPushImm64"):
        print(f"  Candidate vPushImm64 at {hex(0xb6654 + off)} (off={off}): op=0x{b:02x} {ISA[b]['cat']}")
# Byte immediately before 0xb6654 is 0xb6653! Check it!
b_prev = pe.get_data(0xb6653, 1)[0]
print(f"  Byte @ 0xb6653 = 0x{b_prev:02x} -> {ISA[b_prev]['cat']} (op_size={ISA[b_prev]['op_size']})")
decode_stream(0xb6653, max_ops=120)
