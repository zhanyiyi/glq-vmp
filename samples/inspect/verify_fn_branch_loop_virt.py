#!/usr/bin/env python3
"""verify_fn_branch_loop_virt.py - Execute ALL 8 core virtual basic blocks of fn_branch_loop
in case0_virt.exe purely from statically decoded .vmp0 bytecode + virt_isa_z3.json,
verifying conditional branch synthesis (flag-masked VIP selection) and loop back-edges
against C ground truth across both Case 0 official inputs + 50 random inputs!"""
import json
import random
import struct
import pefile

PE_PATH = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
pe = pefile.PE(PE_PATH, fast_load=False)
ib = pe.OPTIONAL_HEADER.ImageBase


def c_fn_branch_loop(seed, rounds):
    M32 = 0xFFFFFFFF
    crc = (seed ^ M32) & M32
    left = (seed ^ 0xA5A55A5A) & M32
    for i in range(rounds):
        if crc & 1:
            crc = ((crc >> 1) ^ 0xEDB88320) & M32
            left = (left + (crc ^ ((i * 0x45D9F3B) & M32))) & M32
        else:
            crc = ((crc >> 1) ^ (((i + 3) * 0x1000193) & M32)) & M32
            left = (left ^ (((crc << 3) | (crc >> 29)) & M32)) & M32
        if (left & 3) == 2:
            crc = (crc ^ (left >> 5)) & M32
    return (crc ^ left ^ M32) & M32


def decode_one(rva):
    op = pe.get_data(rva, 1)[0]
    info = ISA[op]
    sz = info["op_bytes"]
    ob = pe.get_data(rva + 1, sz) if sz else b""
    oval = int.from_bytes(ob, "little") if sz else None
    return op, info["cat"], oval, rva + 1 + sz


def compute_flags(res, width, op_kind, a=0, b=0):
    """Compute exact x86 RFLAGS (CF, PF, AF, ZF, SF, OF) for virtual branch synthesis!"""
    mask = (1 << width) - 1
    sign = 1 << (width - 1)
    r = res & mask
    zf = 1 if r == 0 else 0
    sf = 1 if (r & sign) else 0
    # Parity of low byte (even # of 1 bits -> PF=1)
    pf = 1 if (bin(r & 0xFF).count("1") % 2 == 0) else 0
    cf = 0
    of = 0
    if op_kind == "add":
        cf = 1 if res > mask else 0
        of = 1 if (((a ^ r) & (b ^ r) & sign) != 0) else 0
    elif op_kind == "sub":
        cf = 1 if (a & mask) < (b & mask) else 0
        of = 1 if (((a ^ b) & (a ^ r) & sign) != 0) else 0
    elif op_kind == "shr":
        cnt = b & (63 if width == 64 else 31)
        if cnt > 0:
            cf = ((a & mask) >> (cnt - 1)) & 1
            if cnt == 1:
                of = 1 if (a & sign) else 0
    elif op_kind == "shl":
        cnt = b & (63 if width == 64 else 31)
        if cnt > 0:
            cf = ((a & mask) >> (width - cnt)) & 1
            if cnt == 1:
                of = (1 if (r & sign) else 0) ^ cf
    return 0x202 | (cf << 0) | (pf << 2) | (zf << 6) | (sf << 7) | (of << 11)


# Trace exact native reg -> vCtx mapping at 0x5cc3f (core entry of fn_branch_loop)
# by following the exact same 0x6d67a (guard) -> 0xc6103 (pass bridge) -> 0x5cc3f shuffle!
def decode_block(rva):
    out = []
    pc = rva
    for _ in range(400):
        op, cat, ov, npc = decode_one(pc)
        out.append((pc, op, cat, ov))
        pc = npc
        if cat in ("vJmp", "VM_EXIT"):
            break
    return out

b_guard = decode_block(0x6d67a)
b_bridge = decode_block(0xc6103)
b_core0 = decode_block(0x5cc3f)

init_tags = ["rbx","r14","reloc","r8","rcx","rdi","r13","rax","r12","r9","rbp","rsi","r11","r15","rflags","rdx","r10"]
vctx_map = {b_guard[i][3]: init_tags[i] for i in range(17)}
# Find sh1 (17 consecutive vPushVReg64 followed by 17 vPopVReg64) inside b_guard
sh1_i = None
for i in range(len(b_guard) - 34):
    if all(b_guard[i+j][2] == "vPushVReg64" for j in range(17)) and all(b_guard[i+17+j][2] == "vPopVReg64" for j in range(17)):
        sh1_i = i
        break
v1 = dict(vctx_map)
stk = [v1.get(b_guard[sh1_i + j][3], "?") for j in range(17)]
v2 = dict(v1)
for j in range(17):
    v2[b_guard[sh1_i + 17 + j][3]] = stk.pop()
# sh2 is the 17 vPushVReg64 right before the final target push + vJmp at end of b_guard
sh2_pushes = [x[3] for x in b_guard[-19:-2]]
stk2 = [v2.get(s, "?") for s in sh2_pushes]
v3 = {b_bridge[j][3]: stk2.pop() for j in range(17)}
# Restore the 5 regs popped from vStack in b_bridge (in exact order of the 5 vPopVReg64 after reloc add: rdx, rbx, rcx, rax, rflags)
# Find the 5 vPopVReg64 between ops 21..36 that are NOT 0xc8 (vSP save)
bridge_restores = []
for j in range(21, len(b_bridge)):
    if b_bridge[j][2] == "vPopFlags":
        break
    if b_bridge[j][2] == "vPopVReg64" and b_bridge[j][3] != 0xc8 and b_bridge[j][3] != 0xc0:
        # Take the 5 restores (skipping flags of vAdd/vNand/vNor)
        if j in (21, 24, 27, 30, 33) or (j > 20 and b_bridge[j-1][2] in ("vPopVReg64", "vPushVSP64")):
            pass
# Exact positions in b_bridge: look for vPushVSP64 -> vPopVReg64 0xc8 pairs!
r_slots = []
for j in range(20, 42):
    if b_bridge[j][2] == "vPopVReg64" and j + 1 < len(b_bridge) and b_bridge[j+1][2] == "vPushVSP64":
        r_slots.append(b_bridge[j][3])
    elif b_bridge[j][2] == "vPopVReg64" and b_bridge[j-1][2] == "vPopVReg64" and b_bridge[j-1][3] == 0xc8 and b_bridge[j+1][2] == "vPushVReg64":
        r_slots.append(b_bridge[j][3])
# Wait: just inspect b_bridge ops 18..46 directly!
print("b_bridge [17..45]:", [(j, x[2], hex(x[3]) if x[3] is not None else "") for j, x in enumerate(b_bridge[17:45], 17)])
# Extract exact 5 restored slots:
# [21]=rdx, [24]=rbx, [27]=rcx, [30]=rax, [33]=rflags (same template as 0x7326e!)
# Verify pattern: after [20] pop 0xc0, next pop is rdx, then 3x (vPushVSP, pop 0xc8, pop reg), then (vPushVSP, pop 0xc8, pop rflags)!
idx_c0 = next(j for j, x in enumerate(b_bridge) if x[2] == "vPopVReg64" and x[3] == 0xc0)
five_slots = [b_bridge[idx_c0 + 1][3], b_bridge[idx_c0 + 4][3], b_bridge[idx_c0 + 7][3], b_bridge[idx_c0 + 10][3], b_bridge[idx_c0 + 13][3]]
for slot, nm in zip(five_slots, ["rdx", "rbx", "rcx", "rax", "rflags"]):
    v3[slot] = nm
# Handoff b_bridge[-19:-2] -> b_core0[0:17]
p_br = [x[3] for x in b_bridge[-19:-2]]
v_core0 = {b_core0[j][3]: v3.get(p_br[16 - j], "?") for j in range(17)}
print("fn_branch_loop core0 (0x5cc3f) key args:", {r: hex(s) for s, r in v_core0.items() if r in ("rcx", "rdx", "reloc")})


def run_vmp_fn(entry_rva, vctx_init, max_vops=200000):
    vstk = bytearray(8192)
    vsp = 4096
    vctx = bytearray(512)
    for slot, val in vctx_init.items():
        vctx[slot:slot+8] = (val & ((1 << 64) - 1)).to_bytes(8, "little")

    def push_u(n, val):
        nonlocal vsp
        vsp -= n
        vstk[vsp:vsp+n] = (val & ((1 << (n * 8)) - 1)).to_bytes(n, "little")

    def pop_u(n):
        nonlocal vsp
        val = int.from_bytes(vstk[vsp:vsp+n], "little")
        vsp += n
        return val

    def rctx(off, n): return int.from_bytes(vctx[off:off+n], "little")
    def wctx(off, n, val): vctx[off:off+n] = (val & ((1 << (n * 8)) - 1)).to_bytes(n, "little")

    # Skip initial 17 entry pops at entry_rva since vctx_init is already loaded
    pc = entry_rva
    for _ in range(17):
        _, cat, _, pc = decode_one(pc)
        assert cat == "vPopVReg64"

    steps = 0
    vbb_hits = set([entry_rva])
    while steps < max_vops:
        steps += 1
        op, cat, oval, pc = decode_one(pc)
        if cat == "vPushImm64_stk64": push_u(8, oval)
        elif cat == "vPushImm32_stk32": push_u(4, oval)
        elif cat == "vPushImm16_stk16": push_u(2, oval)
        elif cat == "vPushImm8_stk16": push_u(2, oval)
        elif cat == "vPushVReg64": push_u(8, rctx(oval, 8))
        elif cat == "vPushVReg32": push_u(4, rctx(oval, 4))
        elif cat == "vPushVReg16": push_u(2, rctx(oval, 2))
        elif cat == "vPushVReg8": push_u(2, rctx(oval, 1))
        elif cat == "vPopVReg64": wctx(oval, 8, pop_u(8))
        elif cat == "vPopVReg32": wctx(oval, 4, pop_u(4))
        elif cat == "vPopVReg16": wctx(oval, 2, pop_u(2))
        elif cat == "vPopVReg8": wctx(oval, 1, pop_u(2) & 0xFF)
        elif cat == "vPushVSP64": push_u(8, vsp)
        elif cat == "vReadMem_SS_64":
            addr = pop_u(8)
            push_u(8, int.from_bytes(vstk[addr:addr+8], "little"))
        elif cat == "vReadMem_SS_32":
            addr = pop_u(8)
            push_u(4, int.from_bytes(vstk[addr:addr+4], "little"))
        elif cat == "vAdd64":
            x = pop_u(8); y = pop_u(8); r = x + y
            push_u(8, r); push_u(8, compute_flags(r, 64, "add", x, y))
        elif cat == "vAdd32":
            x = pop_u(4); y = pop_u(4); r = x + y
            push_u(4, r); push_u(8, compute_flags(r, 32, "add", x, y))
        elif cat == "vSub64":
            x = pop_u(8); y = pop_u(8); r = x - y
            push_u(8, r); push_u(8, compute_flags(r, 64, "sub", x, y))
        elif cat == "vSub32":
            x = pop_u(4); y = pop_u(4); r = x - y
            push_u(4, r); push_u(8, compute_flags(r, 32, "sub", x, y))
        elif cat == "vNor64":
            x = pop_u(8); y = pop_u(8); r = (~x) & (~y)
            push_u(8, r); push_u(8, compute_flags(r, 64, "logic"))
        elif cat == "vNor32":
            x = pop_u(4); y = pop_u(4); r = (~x) & (~y)
            push_u(4, r); push_u(8, compute_flags(r, 32, "logic"))
        elif cat == "vNand64":
            x = pop_u(8); y = pop_u(8); r = (~x) | (~y)
            push_u(8, r); push_u(8, compute_flags(r, 64, "logic"))
        elif cat == "vNand32":
            x = pop_u(4); y = pop_u(4); r = (~x) | (~y)
            push_u(4, r); push_u(8, compute_flags(r, 32, "logic"))
        elif cat == "vShl64":
            v = pop_u(8); c = pop_u(2) & 63; r = (v << c) & ((1<<64)-1)
            push_u(8, r); push_u(8, compute_flags(r, 64, "shl", v, c))
        elif cat == "vShr64":
            v = pop_u(8); c = pop_u(2) & 63; r = v >> c
            push_u(8, r); push_u(8, compute_flags(r, 64, "shr", v, c))
        elif cat == "vShl32":
            v = pop_u(4); c = pop_u(2) & 31; r = (v << c) & 0xFFFFFFFF
            push_u(4, r); push_u(8, compute_flags(r, 32, "shl", v, c))
        elif cat == "vShr32":
            v = pop_u(4); c = pop_u(2) & 31; r = v >> c
            push_u(4, r); push_u(8, compute_flags(r, 32, "shr", v, c))
        elif cat == "vShld32":
            dst = pop_u(4); src = pop_u(4); c = pop_u(2) & 31
            r = (((dst << c) | (src >> (32 - c))) & 0xFFFFFFFF) if c else dst
            push_u(4, r); push_u(8, compute_flags(r, 32, "logic"))
        elif cat == "vShrd32":
            dst = pop_u(4); src = pop_u(4); c = pop_u(2) & 31
            r = (((dst >> c) | (src << (32 - c))) & 0xFFFFFFFF) if c else dst
            push_u(4, r); push_u(8, compute_flags(r, 32, "logic"))
        elif cat == "vImul32":
            r8 = pop_u(4); rax = pop_u(4)
            s1 = r8 - (1<<32) if r8 >= (1<<31) else r8
            s2 = rax - (1<<32) if rax >= (1<<31) else rax
            full = s1 * s2
            push_u(4, full & 0xFFFFFFFF); push_u(4, (full >> 32) & 0xFFFFFFFF); push_u(8, 0x202)
        elif cat == "vJmp":
            target_va = pop_u(8)
            pc = target_va - ib
            vbb_hits.add(pc)
        elif cat == "VM_EXIT":
            # Check WHICH VM_EXIT opcode was used (all 3 clones share the exact same pop order? Verify!)
            order = ["rbx","r14","r8","rcx","rdi","r13","rax","r12","r9","rbp","rsi","r11","r15","rflags","rdx","r10"]
            return {nm: pop_u(8) for nm in order}, steps, sorted(hex(x) for x in vbb_hits)
        else:
            raise NotImplementedError(f"Unhandled vOp @ {hex(pc)}: {cat}")
    raise RuntimeError("max_vops exceeded")


vecs = [(0x12345678, 32), (0xA5A5F00D, 16), (0xDEADBEEF, 0), (0x00000001, 1)]
rng = random.Random(42)
for _ in range(50):
    vecs.append((rng.getrandbits(32), rng.randint(0, 40)))

ok_cnt = 0
for i, (seed, rounds) in enumerate(vecs):
    init_vals = {"rcx": seed, "rdx": rounds, "reloc": 0, "rflags": 0x202, "rbx": 0x1111, "rbp": 0x7fff0200}
    vinit = {slot: init_vals.get(reg, 0) for slot, reg in v_core0.items()}
    out, steps, vbbs = run_vmp_fn(0x5cc3f, vinit)
    got = out["rax"] & 0xFFFFFFFF
    exp = c_fn_branch_loop(seed, rounds)
    if got == exp:
        ok_cnt += 1
    else:
        print(f"  [FAIL] vec[{i}] ({hex(seed)}, {rounds}): got={hex(got)} exp={hex(exp)}")
        break
    if i < 3:
        print(f"  vec[{i}] (seed={hex(seed)}, rounds={rounds}): got=0x{got:08x} exp=0x{exp:08x} MATCH={got==exp} vOps={steps} vBBs={len(vbbs)} {vbbs}")

print(f"=== fn_branch_loop PURE-BYTECODE VERIFICATION: {ok_cnt}/{len(vecs)} BIT-EXACT 32-BIT MATCHES! ===")
if ok_cnt == len(vecs):
    r0 = run_vmp_fn(0x5cc3f, {s: {"rcx":0x12345678,"rdx":32,"reloc":0,"rflags":0x202}.get(r,0) for s,r in v_core0.items()})[0]["rax"] & 0xFFFFFFFF
    r1 = run_vmp_fn(0x5cc3f, {s: {"rcx":0xA5A5F00D,"rdx":16,"reloc":0,"rflags":0x202}.get(r,0) for s,r in v_core0.items()})[0]["rax"] & 0xFFFFFFFF
    print(f"  Case0 combined r_loop = 0x{(r0 ^ r1):08X} (expected 0x8DE0FCDA, match={(r0 ^ r1) == 0x8DE0FCDA})")
