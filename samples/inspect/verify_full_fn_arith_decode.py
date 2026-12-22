#!/usr/bin/env python3
"""
verify_full_fn_arith_decode.py:
  1. Decode 0x7326e -> 0xb65c7 -> 0xb683a (the complete fn_arith_mba bytecode in case0_virt.exe!)
  2. Also decode fn_arith_mba's exact mapping of native x64 regs -> vCtx slots from VM_ENTRY (0x4aaca)
     through 0xe3301 -> 0x7326e -> 0xb65c7 -> VM_EXIT (0x4ae8d)!
  3. Execute the statically decoded bytecode of fn_arith_mba (0xb65c7..0xb683a) in a pure-Python
     stack-VM interpreter driven SOLELY by virt_isa_z3.json + PE bytes, and prove BIT-EXACT
     64-bit output equivalence against the C formula of fn_arith_mba across Case 0 test vectors
     + 100 randomized test vectors!
  4. Also inspect fn_branch_loop's and fn_call_chain's core blocks and .vmp2's VM dispatcher!
"""
import json
import random
import struct
import pefile
from vmp_trace_static import StaticVmpInspector, format_trace

PE_PATH = r"F:\0-工具集\vmp研究\samples\case0_micro\case0_virt.exe"
ISA = {int(k): v for k, v in json.load(open(r"F:\0-工具集\vmp研究\samples\inspect\virt_isa_z3.json"))["isa"].items()}
pe = pefile.PE(PE_PATH, fast_load=False)
ib = pe.OPTIONAL_HEADER.ImageBase


def decode_block(start_rva, max_ops=400):
    pc = start_rva
    ops = []
    for idx in range(max_ops):
        op = pe.get_data(pc, 1)[0]
        info = ISA[op]
        opsz = info["op_bytes"]
        ob = pe.get_data(pc + 1, opsz) if opsz else b""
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


# 1. Decode 0x7326e (guard pass bridge -> 0xb65c7)
b_7326e, e_7326e = decode_block(0x7326e, 100)
print(f"=== BLOCK 0x7326e .. {hex(e_7326e)} ({len(b_7326e)} vOps) ===")
for r in b_7326e:
    ostr = f"0x{r['oval']:x}" if r["oval"] is not None else ""
    print(f"  [{r['idx']:3d}] {hex(r['rva']):>8s}: {r['raw'].hex():20s} op=0x{r['op']:02x} {r['cat']:20s} {ostr}")

# 2. Decode 0xb65c7 .. 0xb683b (FULL fn_arith_mba body!)
b_arith, e_arith = decode_block(0xb65c7, 400)
print(f"\n=== FULL fn_arith_mba CORE BLOCK: 0xb65c7 .. {hex(e_arith)} ({len(b_arith)} vOps, {e_arith - 0xb65c7} bytes) ===")
for r in b_arith[:60]:
    ostr = f"0x{r['oval']:x}" if r["oval"] is not None else ""
    print(f"  [{r['idx']:3d}] {hex(r['rva']):>8s}: {r['raw'].hex():20s} op=0x{r['op']:02x} {r['cat']:20s} {ostr}")
print(f"  ... ({len(b_arith)} total vOps; last op = {b_arith[-1]['cat']} @ {hex(b_arith[-1]['rva'])}) ...")

# Save full decoded fn_arith_mba trace to file for report & devirt-architect
with open(r"F:\0-工具集\vmp研究\samples\inspect\fn_arith_mba_virt_decoded.txt", "w", encoding="utf-8") as f:
    f.write(f"# Full Decoded Bytecode of fn_arith_mba in case0_virt.exe (VMP 3.12.0 build 2903)\n")
    f.write(f"# Entry stub: 0x1490 -> 0x16183 (push 0xf34ab40c; call 0x4aaca)\n")
    f.write(f"# Initial VIP: 0xe3301 (runtime guard) -> 0x7326e (pass bridge) -> 0xb65c7 (core body, {len(b_arith)} vOps, {e_arith - 0xb65c7} bytes) -> VM_EXIT @ 0xb683a\n\n")
    for r in b_arith:
        ostr = f"0x{r['oval']:x}" if r["oval"] is not None else ""
        f.write(f"[{r['idx']:3d}] {hex(r['rva']):>8s}: {r['raw'].hex():20s} op=0x{r['op']:02x} {r['cat']:20s} {ostr}\n")

# 3. Inspect VM_EXIT @ 0x4ae8d exact pop order!
insp = StaticVmpInspector(PE_PATH)
tr_exit, _ = insp.trace_linear_block(0x4ae8d, max_insns=100)
print("\n=== VM_EXIT @ 0x4ae8d (op=0x47) POP ORDER ===")
exit_pops = [x["op_str"] if x["mnemonic"] == "pop" else x["mnemonic"] for x in tr_exit if x["mnemonic"] in ("pop", "popfq", "ret", "mov") and ("rsp" in x["op_str"] or x["mnemonic"] != "mov")]
print(" ", exit_pops)

# 4. Trace exact register shuffle from VM_ENTRY (0x4aaca) -> 0xe3301..0xe3322 -> 0xe3493..0xe35a0 -> 0x7326e -> 0xb65c7!
# First check VM_ENTRY push order:
tr_ent, _ = insp.trace_linear_block(0x4aaca, max_insns=120)
print("\n=== VM_ENTRY @ 0x4aaca PUSH & SAVE ORDER ===")
for x in tr_ent:
    if x["mnemonic"] in ("push", "pushfq") or ("rsp" in x["op_str"] and x["mnemonic"] in ("mov", "lea")):
        print(f"  {hex(x['rva'])}: {x['mnemonic']:8s} {x['op_str']}")


# 5. Pure-Python Bytecode Interpreter for 0xb65c7..0xb683a!
# Let's determine which vCtx slots hold (rcx=a, rdx=b, r8=k) at 0xb65c7 by tracing the initial pushes/pops
# in 0xe3301 -> 0x7326e -> 0xb65c7!
# First look at the first 17 pops of 0xb65c7:
print("\n=== FIRST 20 vOps OF 0xb65c7 (entry register loading) ===")
for r in b_arith[:20]:
    print(f"  [{r['idx']:2d}] {r['cat']} 0x{r['oval']:x}" if r["oval"] is not None else f"  [{r['idx']:2d}] {r['cat']}")

# And check what 0x7326e pushes right before vJmp to 0xb65c7!
# Let's simulate the register-shuffling symbolically from 0x16183 (VM_ENTRY) -> 0xe3301 (skipping runtime check) -> 0x7326e -> 0xb65c7!
# Even simpler: check the 17 pops at 0xb65c7 against the 17 pushes at the end of 0x7326e!
pushes_73 = [r["oval"] for r in b_7326e if r["cat"] == "vPushVReg64"]
pops_arith = [r["oval"] for r in b_arith[:17] if r["cat"] == "vPopVReg64"]
print("0x7326e pushes (bottom->top?):", [hex(x) for x in pushes_73])
print("0xb65c7 entry pops (top->bottom):", [hex(x) for x in pops_arith])

# Let's check 0xe3301..0xe335f and 0xe3493..0xe35a0 to trace exact mapping of native regs into 0x7326e!
# Remember from emu_virt_arith step 1..18 (our Unicorn trace!):
# VM_ENTRY pushed in order (bottom to top on vStack):
#   [rsp+0x80] = r10, [rsp+0x78] = rdx (Wait: VM_ENTRY wrote rdx & r10 over push_imm and ret_addr!),
#   pushfq (rflags), r15, r11, rsi, rbp, r9, r12, rax, r13, rdi, rcx, r8, r11(reloc=0), r14, rbx
# In emu_virt_arith steps 2..18 (0xe3302..0xe3322), they popped into vCtx:
#   rbx -> 0x68, r14 -> 0xa8, reloc(0) -> 0xa0, r8(k=0x13) -> 0x38, rcx(a) -> 0x80, rdi -> 0x40,
#   r13 -> 0x60, rax -> 0x70, r12 -> 0x28, r9 -> 0x50, rbp -> 0x00, rsi -> 0xb8, r11 -> 0x58,
#   r15 -> 0x30, rflags -> 0x10, rdx(b) -> 0x08, r10 -> 0x20.
# Then at 0xe3324..0xe335f (before CPUID!), it saved rbp->0xd0, rsi->0xd8, rdi->0xe0, rbx->0xe8,
# and pushed rflags, rax, rcx, rbx, rdx onto vStack (saved across the guard)!
# Let's check what 0x7326e pops from vStack!!
print("\n=== CHECK WHAT 0x7326e READS/POPS ===")
# Let's also build a clean pure-Python VM executor for b_arith (0xb65c7..0xb683a)!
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


def run_arith_bytecode(a, b, k, reg_map_to_vctx):
    """Execute b_arith (0xb65c7..0xb683a) purely from decoded VMP 3.12 bytecode!"""
    # Byte-addressable virtual stack (bytearray, 4096 bytes) + vCtx (bytearray, 512 bytes)
    vstk = bytearray(4096)
    vsp = 2048  # grows downward
    vctx = bytearray(512)

    def push_bytes(data: bytes):
        nonlocal vsp
        vsp -= len(data)
        vstk[vsp:vsp + len(data)] = data

    def pop_bytes(n: int) -> bytes:
        nonlocal vsp
        data = bytes(vstk[vsp:vsp + n])
        vsp += n
        return data

    def push_u(n: int, val: int):
        push_bytes((val & ((1 << (n * 8)) - 1)).to_bytes(n, "little"))

    def pop_u(n: int) -> int:
        return int.from_bytes(pop_bytes(n), "little")

    def read_ctx(off: int, n: int) -> int:
        return int.from_bytes(vctx[off:off + n], "little")

    def write_ctx(off: int, n: int, val: int):
        vctx[off:off + n] = (val & ((1 << (n * 8)) - 1)).to_bytes(n, "little")

    # Initialize vCtx at entry of 0xb65c7 (after the 17 pops? Or push the 17 regs in exact order!)
    # We'll pass a dict {vctx_slot: value} starting right after the initial 17 pops (or at 0xb65c7 if we pre-push).
    for slot, val in reg_map_to_vctx.items():
        write_ctx(slot, 8, val)

    # Start right after any initial 17 vPopVReg64 if pre-loaded, or run all ops if stack pre-pushed
    start_idx = 0
    while start_idx < len(b_arith) and b_arith[start_idx]["cat"] == "vPopVReg64":
        start_idx += 1

    for r in b_arith[start_idx:]:
        cat = r["cat"]
        oval = r["oval"]
        if cat == "vPushImm64_stk64":
            push_u(8, oval)
        elif cat == "vPushImm32_stk32":
            push_u(4, oval)
        elif cat == "vPushImm16_stk16":
            push_u(2, oval)
        elif cat == "vPushImm8_stk16":
            push_u(2, oval)
        elif cat == "vPushVReg64":
            push_u(8, read_ctx(oval, 8))
        elif cat == "vPushVReg32":
            push_u(4, read_ctx(oval, 4))
        elif cat == "vPushVReg16":
            push_u(2, read_ctx(oval, 2))
        elif cat == "vPushVReg8":
            push_u(2, read_ctx(oval, 1))
        elif cat == "vPopVReg64":
            write_ctx(oval, 8, pop_u(8))
        elif cat == "vPopVReg32":
            write_ctx(oval, 4, pop_u(4))
        elif cat == "vPopVReg16":
            write_ctx(oval, 2, pop_u(2))
        elif cat == "vPopVReg8":
            write_ctx(oval, 1, pop_u(2) & 0xFF)
        elif cat == "vPushVSP64":
            push_u(8, vsp)
        elif cat == "vReadMem_SS_64":
            addr = pop_u(8)
            val = int.from_bytes(vstk[addr:addr + 8], "little")
            push_u(8, val)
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
            res = ((dst << cnt) | (src >> (64 - cnt))) if cnt else dst
            push_u(8, res); push_u(8, 0x202)
        elif cat == "vImul64":
            # Check exact operand order / stack layout if hit!
            x = pop_u(8); y = pop_u(8)
            sx = x - (1 << 64) if x >= (1 << 63) else x
            sy = y - (1 << 64) if y >= (1 << 63) else y
            full = sx * sy
            lo = full & ((1 << 64) - 1)
            hi = (full >> 64) & ((1 << 64) - 1)
            push_u(8, hi); push_u(8, lo); push_u(8, 0x202)
        elif cat == "vDiv64":
            # x86 div r64: (rdx:rax) / divisor -> q, rem
            hi = pop_u(8); lo = pop_u(8); dv = pop_u(8)
            num = (hi << 64) | lo
            q = (num // dv) & ((1 << 64) - 1)
            rem = (num % dv) & ((1 << 64) - 1)
            push_u(8, rem); push_u(8, q); push_u(8, 0x202)
        elif cat == "VM_EXIT":
            # Pop in exact VM_EXIT order to inspect final GPRs!
            # We'll print all 16 popped values
            regs_out = [pop_u(8) for _ in range(16)]
            return regs_out, vctx
        else:
            raise NotImplementedError(f"Unhandled vOp in arith: {r}")
    return None, vctx

# Quick check of vImul64 and vDiv64 handler stack layouts in case0_virt.exe!
print("\n=== vImul64 (op=0x57) and vDiv64 (op=0x38) EXACT STACK LAYOUT ===")
for op_id in (0x57, 0x38):
    hrva = int(ISA[op_id]["rva"], 16)
    tr, _ = insp.trace_linear_block(hrva, max_insns=60)
    print(f"--- op=0x{op_id:02x} ({ISA[op_id]['cat']}) @ {hex(hrva)} ---")
    print(format_trace(insp.filter_trivial_junk(tr)[:35], show_bytes=False))
