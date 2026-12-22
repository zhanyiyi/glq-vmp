"""Automated Semantic Equivalence Verification (Unicorn Differential + Z3 SMT).

Provides two independent verification tiers:
1. Concrete Differential Verification (`run_unicorn_fn`): executes actual machine
   code bytes from `case0_orig.exe`, `case0_mut.exe`, or `case0_virt.exe` inside
   Unicorn x86-64 under Windows x64 ABI (`rcx, rdx, r8, r9 -> rax`) and compares
   outputs against devirtualized IR/Python semantics across edge cases & random vectors.
2. Formal Symbolic SMT Verification (`prove_binary_ir_equivalence`): proves
   `forall args. orig_ir(args) == devirt_ir(args)` via Z3 QF_BV (`UNSAT`),
   emitting a genuine `EpistemicTier::ProvedWithinModel` certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unicorn import Uc, UC_ARCH_X86, UC_MODE_64
from unicorn.x86_const import (
    UC_X86_REG_RAX,
    UC_X86_REG_RCX,
    UC_X86_REG_RDX,
    UC_X86_REG_R8,
    UC_X86_REG_R9,
    UC_X86_REG_RSP,
    UC_X86_REG_RBP,
    UC_X86_REG_RBX,
    UC_X86_REG_RSI,
    UC_X86_REG_RDI,
    UC_X86_REG_R12,
    UC_X86_REG_R13,
    UC_X86_REG_R14,
    UC_X86_REG_R15,
)

from .epistemic import EpistemicTier, FrontierReason, ProofVerdict
from .expr_ir import Expr, mask_bits
from .pe_loader import PeImage
from .simplify import ProofResult, verify_equivalence_z3


WIN64_ARG_REGS = (UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_R8, UC_X86_REG_R9)
CALLEE_SAVED_REGS = (
    UC_X86_REG_RBX, UC_X86_REG_RBP, UC_X86_REG_RSI, UC_X86_REG_RDI,
    UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15,
)
SENTINEL_RET = 0x7FFF_0000_0000_DEAD
STACK_BASE = 0x0000_0000_1000_0000
STACK_SIZE = 0x0020_0000  # 2 MiB


@dataclass
class DifferentialReport:
    function_name: str
    vectors_tested: int
    passed: int
    failed: int
    first_mismatch: Optional[Dict[str, int]]
    abi_callee_saved_preserved: bool
    epistemic: EpistemicTier


class UnicornPeRunner:
    """Sandboxed Unicorn x86-64 executor for self-compiled PE64 functions."""

    def __init__(self, pe: PeImage) -> None:
        self.pe = pe
        self.uc = Uc(UC_ARCH_X86, UC_MODE_64)
        # Align mapped image size to 4 KiB
        img_sz = (pe.size_of_image + 0xFFF) & ~0xFFF
        self.uc.mem_map(pe.image_base, img_sz)
        self.uc.mem_write(pe.image_base, bytes(pe.mapped))
        # Map 2 MiB stack + sentinel page
        self.uc.mem_map(STACK_BASE, STACK_SIZE)
        self.init_rsp = STACK_BASE + STACK_SIZE - 0x2000

    def call_win64(
        self,
        fn_rva: int,
        args: Sequence[int],
        ret_width: int = 32,
        max_insns: int = 500_000,
    ) -> Tuple[int, bool]:
        """Execute `fn_rva(args...)` under Windows x64 ABI. Returns `(ret_val, callee_saved_ok)`."""
        # Reset stack pointer & write sentinel return address
        rsp = self.init_rsp
        self.uc.mem_write(rsp, SENTINEL_RET.to_bytes(8, "little"))
        self.uc.reg_write(UC_X86_REG_RSP, rsp)
        self.uc.reg_write(UC_X86_REG_RAX, 0)

        # Initialize callee-saved registers with canary markers
        canaries = {r: 0xC000_0000_0000_0000 | idx for idx, r in enumerate(CALLEE_SAVED_REGS, 1)}
        for r, val in canaries.items():
            self.uc.reg_write(r, val)

        for idx, val in enumerate(args[:4]):
            self.uc.reg_write(WIN64_ARG_REGS[idx], val & mask_bits(64))
        # Stack args (5th+ at rsp+0x28, rsp+0x30, ...)
        for idx, val in enumerate(args[4:]):
            self.uc.mem_write(rsp + 0x28 + idx * 8, (val & mask_bits(64)).to_bytes(8, "little"))

        entry_va = self.pe.rva_to_va(fn_rva)
        self.uc.emu_start(entry_va, SENTINEL_RET, count=max_insns)

        ret = self.uc.reg_read(UC_X86_REG_RAX) & mask_bits(ret_width)
        preserved = all(self.uc.reg_read(r) == val for r, val in canaries.items())
        return ret, preserved


def generate_test_vectors(arity: int, width: int = 32, random_count: int = 64, seed: int = 2026) -> List[Tuple[int, ...]]:
    """Generate deterministic edge-case + randomized test vectors."""
    m = mask_bits(width)
    edge_vals = [0, 1, 2, 7, 15, 0xFF, 0x7FFF, 0x8000, (1 << (width - 1)) - 1, 1 << (width - 1), m - 1, m]
    vectors: List[Tuple[int, ...]] = []
    # Diagonal and pairwise edge combinations
    for v in edge_vals:
        vectors.append(tuple([v & m] * arity))
    if arity >= 2:
        for i in range(min(len(edge_vals), 8)):
            vec = tuple(edge_vals[(i + k) % len(edge_vals)] & m for k in range(arity))
            vectors.append(vec)
    rng = random.Random(seed)
    for _ in range(random_count):
        vectors.append(tuple(rng.getrandbits(width) for _ in range(arity)))
    return vectors


def differential_verify_against_pe(
    fn_name: str,
    orig_pe: PeImage,
    orig_rva: int,
    candidate_fn: Callable[[Tuple[int, ...]], Optional[int]],
    arity: int,
    arg_width: int = 32,
    ret_width: int = 32,
    random_count: int = 128,
    extra_pe: Optional[Tuple[PeImage, int]] = None,
) -> DifferentialReport:
    """Compare candidate devirtualized semantics against real PE binary execution via Unicorn."""
    orig_runner = UnicornPeRunner(orig_pe)
    extra_runner = UnicornPeRunner(extra_pe[0]) if extra_pe else None
    vectors = generate_test_vectors(arity, width=arg_width, random_count=random_count)

    passed = 0
    failed = 0
    first_mismatch = None
    all_preserved = True

    for vec in vectors:
        expected, pres = orig_runner.call_win64(orig_rva, vec, ret_width=ret_width)
        all_preserved = all_preserved and pres
        if extra_runner is not None and extra_pe is not None:
            prot_val, prot_pres = extra_runner.call_win64(extra_pe[1], vec, ret_width=ret_width)
            all_preserved = all_preserved and prot_pres
            if prot_val != expected:
                failed += 1
                if first_mismatch is None:
                    first_mismatch = {"args": list(vec), "orig": expected, "protected": prot_val}
                continue
        got = candidate_fn(vec)
        if got is not None and (got & mask_bits(ret_width)) == expected:
            passed += 1
        else:
            failed += 1
            if first_mismatch is None:
                first_mismatch = {"args": list(vec), "expected": expected, "got": got}

    if failed == 0:
        tier = EpistemicTier.conditional(
            f"differential_test_passed({passed}/{len(vectors)})",
            f"{passed} vectors matched exact binary execution (bounded observational evidence, not universal proof)",
        )
    else:
        tier = EpistemicTier.frontier(
            FrontierReason.OPAQUE_HANDLER,
            f"differential mismatch on {failed}/{len(vectors)} vectors: {first_mismatch}",
        )
    return DifferentialReport(
        function_name=fn_name,
        vectors_tested=len(vectors),
        passed=passed,
        failed=failed,
        first_mismatch=first_mismatch,
        abi_callee_saved_preserved=all_preserved,
        epistemic=tier,
    )


def prove_binary_ir_equivalence(
    orig_expr: Expr,
    devirt_expr: Expr,
    fn_name: str,
    timeout_ms: int = 5000,
) -> ProofResult:
    """Formally prove `forall inputs. orig_expr(inputs) == devirt_expr(inputs)` via Z3."""
    return verify_equivalence_z3(
        orig_expr, devirt_expr, timeout_ms=timeout_ms, tag=f"devirt_equiv_{fn_name}"
    )
