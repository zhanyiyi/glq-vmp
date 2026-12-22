"""GLQ-inspired VMP mutation evaluation and devirtualization PoC package."""

from .epistemic import EpistemicTier, FrontierReason, ProofVerdict
from .expr_ir import Expr, BinOp, UnOp, mask_bits, sign_extend

__all__ = [
    "EpistemicTier",
    "FrontierReason",
    "ProofVerdict",
    "Expr",
    "BinOp",
    "UnOp",
    "mask_bits",
    "sign_extend",
]
