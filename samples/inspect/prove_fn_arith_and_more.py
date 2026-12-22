#!/usr/bin/env python3
"""
prove_fn_arith_and_more.py:
  1. Programmatically trace the exact 17-register vCtx slot mapping across:
     VM_ENTRY (0x4aaca) -> 0xe3301 (guard) -> 0x7326e (pass bridge) -> 0xb65c7 (fn_arith_mba core) -> VM_EXIT (0x4ae8d).
  2. Execute our pure-Python VMP 3.12 bytecode interpreter on 0xb65c7..0xb683a (307 vOps, 628 bytes)
     using ONLY virt_isa_z3.json + case0_virt.exe bytes, and verify BIT-EXACT 64-bit RAX matches
     against C ground truth across both Case 0 official test vectors + 200 random inputs!
  3. Also locate & decode the core blocks of fn_branch_loop and fn_call_chain (checking conditional
     branch synthesis and VM->native call to fn_helper @ 0x1400017c0), plus case0_ultra.exe's fn_arith_mba!
"""
import json
import random
import struct
import pefile

PE_PATH = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
pe = pefile.PE(PE_PATH, fast_load=False)
ib = pe.OPTIONAL_HEADER.ImageBase


def decode_block(pe_obj, isa, start_rva, max_ops=500):
    pc = start_rva
    ops = []
    for idx in range(max_ops):
        op = pe_obj.get_data(pc, 1)[0]
        info = isa[op]
        opsz = info["op_bytes"]
        ob = pe_obj.get_data(pc + 1, opsz) if opsz else b""
        oval = None
        if opsz == 1: oval = ob[0]
        elif opsz == 2: oval = struct.unpack("<H", ob)[0]
        elif opsz == 4: oval = struct.unpack("<I", ob)[0]
        elif opsz == 8: oval = struct.unpack("<Q", ob)[0]
        ops.append({"idx": idx, "rva": pc, "raw": bytes([op]) + ob, "op": op, "cat": info["cat"], "oval": oval})
        pc += 1 + opsz
        if info["cat"] in ("VM_EXIT", "vJmp"):
            break
    return ops, pc


def c_fn_arith_mba(a, b, k):
    M64 = (1 << 64) - 1
    M32 = (1 << 32) - 1
    a &= M64; b &= M64; k &= M32
    mix = ((a ^ b) + 2 * (a & b)) & M64
    r = (k & 31) + 7
    x = mix ^ 0x9E3779B97F4A7C15
    rot = ((x << r) | (x >> (64 - r))) & M64
    prod = ((rot * 0xBF58476D1CE4E5B9) & M64) ^ (b >> ((k & 7) + 1))
    div = ((b | 1) + ((k & 15) << 3)) & M64
    q = prod // div
    rem = prod % div
    return ((q ^ ((rem << 13) & M64)) + ((~a & M64) & b) - (a | (~b & M64))) & M64


# Step 1: Trace exact symbolic register flow from 0xe3301 (after VM_ENTRY) -> 0x7326e -> 0xb65c7!
# At entry of 0xe3301 (from our Unicorn dump + VM_ENTRY disassembly):
# Stack top-to-bottom (17 qwords popped by 0xe3301..0xe3322):
#   top[0]=rbx, [1]=r14, [2]=reloc(0), [3]=r8, [4]=rcx, [5]=rdi, [6]=r13, [7]=rax,
#   [8]=r12, [9]=r9, [10]=rbp, [11]=rsi, [12]=r11, [13]=r15, [14]=rflags, [15]=rdx, [16]=r10
# Let's track the symbolic register tags through 0xe3301's prologue saves, 0xe3493's shuffle,
# 0x7326e's restore + final pushes, and 0xb65c7's initial 17 pops!
b_e3, _ = decode_block(pe, ISA, 0xe3301, 300)
b_73, _ = decode_block(pe, ISA, 0x7326e, 100)
b_arith, e_arith = decode_block(pe, ISA, 0xb65c7, 400)

# Let's check exact mapping by tracking tags cleanly through 0xe3301 (first 48 ops before CPUID),
# 0xe357c..0xe35a0 (17 pushes before vJmp to 0x7326e), 0x7326e (17 pops + 5 restores + 17 pushes),
# and 0xb65c7 (17 pops)!
init_stack_tags = [
    "rbx", "r14", "reloc", "r8", "rcx", "rdi", "r13", "rax",
    "r12", "r9", "rbp", "rsi", "r11", "r15", "rflags", "rdx", "r10"
]
# 0xe3301 first 17 pops:
vctx = {}
for i in range(17):
    assert b_e3[i]["cat"] == "vPopVReg64"
    vctx[b_e3[i]["oval"]] = init_stack_tags[i]
print("=== vCtx AT 0xe3323 (RIGHT AFTER VM_ENTRY POPS) ===")
for k in sorted(vctx):
    print(f"  vCtx[0x{k:02x}] = {vctx[k]}")

# Check ops 17..47 of 0xe3301 (before CPUID at step 55):
# Earlier trace showed:
#   [26..33]: vCtx[0xd0]=rbp, vCtx[0xd8]=rsi, vCtx[0xe0]=rdi, vCtx[0xe8]=rbx
#   [34..47]: pushes onto vStack: rflags, rax, rcx, rbx, rdx (saved across CPUID/guard!)
# Wait: let's verify by checking the exact 0x7326e pops & pushes!
# At 0xe357c..0xe359f (before vJmp to 0x7326e), 17 vPushVReg64s push vCtx slots -> then 0x7326e pops 17!
# Wait: the last 18 ops of 0xe3301..0xe35a0 are 17 pushes + target push + vJmp!
pushes_e3_end = [r["oval"] for r in b_e3[-19:-2]]
# Check what b_e3[-19:] is!
print("\n=== END OF 0xe3301 BLOCK (last 20 ops) ===")
for r in b_e3[-20:]:
    print(f"  {hex(r['rva'])}: {r['cat']} {hex(r['oval']) if r['oval'] is not None else ''}")

# Trace exact tag mapping across 0x7326e!
# In 0xe3301, right after 0xe3493..0xe34d6 there was a 17-reg shuffle! Let's inspect 0xe3490..0xe34e0!
# Better yet, let's check what 0x7326e pushes at [51..68] (just before vJmp to 0xb65c7)!
# Look at 0x7326e [22..45]:
#   [22] pop 0x70  <- rdx (last pushed before CPUID!)
#   [25] pop 0x58  <- rbx
#   [28] pop 0x40  <- rcx (arg1 = a!)
#   [31] pop 0x90  <- rax
#   [34] pop 0x30  <- rflags
#   [43] vPopFlags
# Wait: then [51..67] pushes 17 vCtx slots (bottom to top), and [68] pushes 0x78 (= 0x1400b65c7 + reloc), [69] vJmp!
pushes_73 = [r["oval"] for r in b_73[51:68]]
pops_arith = [r["oval"] for r in b_arith[0:17]]
print("\n=== REGISTER HANDOFF 0x7326e -> 0xb65c7 ===")
# Top of stack pushed LAST in 0x7326e is popped FIRST in 0xb65c7!
handoff = list(zip(reversed(pushes_73), pops_arith))
for src73, dst_ar in handoff:
    print(f"  0x7326e vCtx[0x{src73:02x}]  -->  0xb65c7 vCtx[0x{dst_ar:02x}]")

# Also trace 0xe3493..0xe34d6 (first shuffle) -> 0xe357c..0xe359f (second shuffle) -> 0x7326e [0..16] pops
# to get the EXACT native register name for every slot of 0xb65c7!
# Let's simulate the register shuffles symbolically from 0xe3301!
idx_sh1 = next(i for i, r in enumerate(b_e3) if r["rva"] == 0xe3493)
sh1_pushes = [r["oval"] for r in b_e3[idx_sh1:idx_sh1+17]]
sh1_pops = [r["oval"] for r in b_e3[idx_sh1+17:idx_sh1+34]]
# Wait: between 0xe3323 and 0xe3493, which regs were untouched?
# r14(0xa8), reloc(0xa0), r8(0x38), rdi(0x40), r13(0x60), r12(0x28), r9(0x50), rbp(0x00), rsi(0xb8), r11(0x58), r15(0x30), r10(0x20)!
# While rcx, rdx, rbx, rax, rflags were saved on vStack and restored in 0x7326e!
v1 = dict(vctx)
# Overwrite clobbered-during-guard slots with '?' so we see only preserved regs clearly
for clob in (0x68, 0x80, 0x70, 0x10, 0x08, 0x48, 0x90, 0x98, 0xb0, 0x78, 0x88):
    v1[clob] = f"tmp_0x{clob:02x}"
# Wait: 0xa0 is reloc(0), 0x38 is r8(k), 0x40 is rdi, 0x60 is r13, 0x28 is r12, 0x50 is r9, 0x00 is rbp, 0xb8 is rsi, 0x58 is r11, 0x30 is r15, 0x20 is r10!
# Apply sh1:
stk_sh1 = [v1.get(s, f"?{hex(s)}") for s in sh1_pushes]
v2 = dict(v1)
for dst in sh1_pops:
    v2[dst] = stk_sh1.pop()
# Apply sh2 (0xe357c..0xe359f -> 0x7326e[0..16]):
idx_sh2 = next(i for i, r in enumerate(b_e3) if r["rva"] == 0xe357c)
sh2_pushes = [r["oval"] for r in b_e3[idx_sh2:idx_sh2+17]]
stk_sh2 = [v2.get(s, f"?{hex(s)}") for s in sh2_pushes]
v3 = {}
for i in range(17):
    v3[b_73[i]["oval"]] = stk_sh2.pop()
# Now 0x7326e restores the 5 saved native regs from vStack:
v3[0x70] = "rdx"    # arg2 (b)
v3[0x58] = "rbx"
v3[0x40] = "rcx"    # arg1 (a)
v3[0x90] = "rax"
v3[0x30] = "rflags"
# Apply handoff 0x7326e -> 0xb65c7:
v_arith = {}
for src73, dst_ar in handoff:
    v_arith[dst_ar] = v3.get(src73, f"?{hex(src73)}")

print("\n=== EXACT NATIVE REGISTER -> vCtx SLOT MAP AT 0xb65c7 (fn_arith_mba ENTRY) ===")
for slot in sorted(v_arith):
    print(f"  vCtx[0x{slot:02x}] = {v_arith[slot]}")

# Verify which slots hold rcx (a), rdx (b), r8 (k), reloc (0)!
inv_map = {reg: slot for slot, reg in v_arith.items()}
print("Key args at 0xb65c7:", {k: hex(inv_map[k]) for k in ("rcx", "rdx", "r8", "reloc") if k in inv_map})


# Step 2: Execute b_arith (0xb65c7..0xb683a) purely from decoded VMP 3.12 bytecode!
def exec_fn_arith_bytecode(a, b, k):
    vstk = bytearray(8192)
    vsp = 4096
    vctx = bytearray(512)

    def push_u(n, val):
        nonlocal vsp
        vsp -= n
        vstk[vsp:vsp+n] = (val & ((1 << (n * 8)) - 1)).to_bytes(n, "little")

    def pop_u(n):
        nonlocal vsp
        val = int.from_bytes(vstk[vsp:vsp+n], "little")
        vsp += n
        return val

    def rctx(off, n):
        return int.from_bytes(vctx[off:off+n], "little")

    def wctx(off, n, val):
        vctx[off:off+n] = (val & ((1 << (n * 8)) - 1)).to_bytes(n, "little")

    # Initialize all native regs at entry of 0xb65c7 (right after the 17 entry pops)
    init_vals = {
        "rcx": a, "rdx": b, "r8": k, "r9": 0, "rax": 0, "rbx": 0x1111, "rbp": 0x7fff0200,
        "rsi": 0x2222, "rdi": 0x3333, "r10": 0, "r11": 0, "r12": 0x4444, "r13": 0x5555,
        "r14": 0x6666, "r15": 0x7777, "rflags": 0x202, "reloc": 0,
    }
    for slot, reg in v_arith.items():
        wctx(slot, 8, init_vals.get(reg, 0))

    # Execute from op[17] (right after the 17 entry pops) to VM_EXIT!
    for r in b_arith[17:]:
        cat, oval = r["cat"], r["oval"]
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
        elif cat == "vAdd64":
            x = pop_u(8); y = pop_u(8)
            push_u(8, x + y); push_u(8, 0x202)
        elif cat == "vAdd32":
            x = pop_u(4); y = pop_u(4)
            push_u(4, x + y); push_u(8, 0x202)
        elif cat == "vSub64":
            x = pop_u(8); y = pop_u(8)
            push_u(8, x - y); push_u(8, 0x202)
        elif cat == "vNor64":
            x = pop_u(8); y = pop_u(8)
            push_u(8, (~x) & (~y)); push_u(8, 0x202)
        elif cat == "vNor32":
            x = pop_u(4); y = pop_u(4)
            push_u(4, (~x) & (~y)); push_u(8, 0x202)
        elif cat == "vNand64":
            x = pop_u(8); y = pop_u(8)
            push_u(8, (~x) | (~y)); push_u(8, 0x202)
        elif cat == "vNand32":
            x = pop_u(4); y = pop_u(4)
            push_u(4, (~x) | (~y)); push_u(8, 0x202)
        elif cat == "vShl64":
            val = pop_u(8); cnt = pop_u(2) & 63
            push_u(8, val << cnt); push_u(8, 0x202)
        elif cat == "vShr64":
            val = pop_u(8); cnt = pop_u(2) & 63
            push_u(8, val >> cnt); push_u(8, 0x202)
        elif cat == "vShl32":
            val = pop_u(4); cnt = pop_u(2) & 31
            push_u(4, val << cnt); push_u(8, 0x202)
        elif cat == "vShr32":
            val = pop_u(4); cnt = pop_u(2) & 31
            push_u(4, val >> cnt); push_u(8, 0x202)
        elif cat == "vShld64":
            dst = pop_u(8); src = pop_u(8); cnt = pop_u(2) & 63
            res = (((dst << cnt) | (src >> (64 - cnt))) & ((1 << 64) - 1)) if cnt else dst
            push_u(8, res); push_u(8, 0x202)
        elif cat == "vImul64":
            r8 = pop_u(8); rax = pop_u(8)
            sr8 = r8 - (1 << 64) if r8 >= (1 << 63) else r8
            srax = rax - (1 << 64) if rax >= (1 << 63) else rax
            full = sr8 * srax
            lo = full & ((1 << 64) - 1)
            hi = (full >> 64) & ((1 << 64) - 1)
            push_u(8, lo); push_u(8, hi); push_u(8, 0x202)
        elif cat == "vDiv64":
            rdx = pop_u(8); rax = pop_u(8); rdi = pop_u(8)
            num = (rdx << 64) | rax
            q = (num // rdi) & ((1 << 64) - 1)
            rem = (num % rdi) & ((1 << 64) - 1)
            push_u(8, q); push_u(8, rem)
        elif cat == "VM_EXIT":
            # Exact pop order of VM_EXIT @ 0x4ae8d:
            # rbx, r14, r8, rcx, rdi, r13, rax, r12, r9, rbp, rsi, r11, r15, rflags, rdx, r10
            order = ["rbx","r14","r8","rcx","rdi","r13","rax","r12","r9","rbp","rsi","r11","r15","rflags","rdx","r10"]
            out = {name: pop_u(8) for name in order}
            return out
        else:
            raise NotImplementedError(f"Unhandled vOp: {r}")

print("\n=== VERIFYING PURE-BYTECODE INTERPRETER ON fn_arith_mba (0xb65c7..0xb683a) ===")
test_vecs = [
    (0x1122334455667788, 0x0FEDCBA987654321, 19),
    (0xCAFEBABE00001337, 0x00000000DEADBEEF, 5),
]
rng = random.Random(20261217)
for _ in range(200):
    test_vecs.append((rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(32)))

passed = 0
for i, (a, b, k) in enumerate(test_vecs):
    out = exec_fn_arith_bytecode(a, b, k)
    exp = c_fn_arith_mba(a, b, k)
    ok = (out["rax"] == exp)
    if i < 2:
        print(f"  Case0 vec[{i}]: got=0x{out['rax']:016x}  exp=0x{exp:016x}  MATCH={ok}")
        print(f"    preserved callee-saved: rbx={hex(out['rbx'])} rbp={hex(out['rbp'])} rsi={hex(out['rsi'])} rdi={hex(out['rdi'])} r12={hex(out['r12'])} r15={hex(out['r15'])}")
    if ok:
        passed += 1
    else:
        print(f"  [FAIL] vec[{i}] ({hex(a)}, {hex(b)}, {k}): got={hex(out['rax'])} exp={hex(exp)}")
        break
print(f"  TOTAL VERIFIED: {passed}/{len(test_vecs)} BIT-EXACT 64-BIT MATCHES!")
if passed == len(test_vecs):
    xor_case0 = exec_fn_arith_bytecode(*test_vecs[0])["rax"] ^ exec_fn_arith_bytecode(*test_vecs[1])["rax"]
    print(f"  Case0 combined r_arith = 0x{xor_case0:016X} (expected 0x8F70F4A8EC2F1E0D, match={xor_case0 == 0x8F70F4A8EC2F1E0D})")
